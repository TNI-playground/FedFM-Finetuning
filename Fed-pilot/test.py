import torch
from torch import nn
from torch.utils.data import DataLoader
import copy
from tqdm import tqdm
import evaluate
# from datasets import load_metric
from sklearn.metrics import f1_score
import numpy as np

from accelerate import Accelerator
from accelerate import DistributedDataParallelKwargs
from transformers.tokenization_utils_base import PreTrainedTokenizerBase, PaddingStrategy
from transformers import DataCollatorForSeq2Seq
from typing import Optional, Union
from dataclasses import dataclass
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont
import os, random


def collate_fn(examples):
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    if 'label' in examples[0]:
        labels = torch.tensor([example["label"] for example in examples])
    else:
        labels = torch.tensor([example["fine_label"] for example in examples])
    return {"pixel_values": pixel_values, "labels": labels}

@dataclass
class DataCollatorForMultipleChoice:
    """
    Data collator that will dynamically pad the inputs for multiple choice received.
    """

    tokenizer: PreTrainedTokenizerBase
    padding: Union[bool, str, PaddingStrategy] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features):
        label_name = "correct_answer_num"
        labels = [torch.tensor(int(feature[label_name])-1) for feature in features]
        batch_size = len(features)
        num_choices = len(features[0]["input_ids"])

        flattened_features = [
            [{k: v[i] for k, v in feature.items() if k in ['input_ids', 'token_type_ids', 'attention_mask']} for i in range(num_choices)] for feature in features
        ]
        flattened_features = sum(flattened_features, [])

        batch = self.tokenizer.pad(
            flattened_features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )

        batch = {k: v.view(batch_size, num_choices, -1) for k, v in batch.items()}
        batch["labels"] = torch.tensor(labels, dtype=torch.int64)
        return batch

def test_vit(model, dataset, args, t):
    # Eval for each round
    metric = evaluate.load("accuracy")
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])

    model.eval()
    eval_dataloader = DataLoader(dataset, collate_fn=collate_fn, batch_size=args.batch_size)
    eval_dataloader, model = accelerator.prepare(eval_dataloader, model)

    for step, batch in tqdm(enumerate(eval_dataloader), desc='Evaulating Round: '+str(t), total=len(eval_dataloader), disable=(not accelerator.is_local_main_process)):
        with torch.no_grad():
            outputs = model(**batch)
        predictions = outputs.logits.argmax(dim=-1)
        predictions, references = accelerator.gather_for_metrics((predictions, batch["labels"]))
        metric.add_batch(
            predictions=predictions,
            references=references,
        )

    eval_metric = metric.compute()
    cur_acc = eval_metric['accuracy']
    model = accelerator.unwrap_model(model)
    args.logger.info(eval_metric, main_process_only=True)

    return cur_acc, None

def save_random_sceneparse_vis(model, args, raw_dataset, image_processor, id2label,
                               k=5, seed=0,
                               alpha=0.5, topk_labels=8):

    os.makedirs(os.path.join(args.log_path, "vis"), exist_ok=True)
    rng = random.Random(seed)
    idxs = rng.sample(range(len(raw_dataset)), k)

    rng_np = np.random.RandomState(1234)
    palette = rng_np.randint(0, 256, size=(151, 3), dtype=np.uint8)
    palette[0] = np.array([0, 0, 0], dtype=np.uint8)  # ignore 类用黑色/更暗

    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except:
        font = ImageFont.load_default()

    model.eval()
    with torch.no_grad():
        for i in idxs:
            ex = raw_dataset[i]
            img_pil: Image.Image = ex["image"]             # 原始 RGB
            W, H = img_pil.size

            # 前向
            inputs = image_processor(images=img_pil, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(next(model.parameters()).device)
            logits = model(pixel_values=pixel_values).logits          # [1,C,h,w]
            logits_up = nn.functional.interpolate(logits, size=(H, W),
                                                  mode="bilinear", align_corners=False)
            pred = logits_up.argmax(dim=1)[0].cpu().numpy().astype(np.int32)  # [H,W]

            # 着色与叠加
            color_mask = palette[np.clip(pred, 0, 150)]               # [H,W,3]
            color_img = Image.fromarray(color_mask)
            overlay = Image.blend(img_pil.convert("RGBA"),
                                  color_img.convert("RGBA"), alpha=alpha)

            # 写类名（按面积从大到小，最多 topk_labels 个，跳过 0）
            draw = ImageDraw.Draw(overlay)
            uniq, counts = np.unique(pred, return_counts=True)
            order = np.argsort(-counts)
            drawn = 0
            for u in uniq[order]:
                if u == 0:  # ignore
                    continue
                ys, xs = np.where(pred == u)
                if xs.size == 0:
                    continue
                # 质心
                cx, cy = int(xs.mean()), int(ys.mean())
                name = id2label.get(int(u), str(int(u))).split("/")[0]  # 同义词只取第一个
                # 字幕背景框，增强可读性
                tw, th = draw.textbbox((0, 0), name, font=font)[2:]
                pad = 2
                draw.rectangle([cx, cy, cx+tw+2*pad, cy+th+2*pad], fill=(0, 0, 0, 120))
                draw.text((cx+pad, cy+pad), name, fill=(255, 255, 255, 255), font=font)
                drawn += 1
                if drawn >= topk_labels:
                    break

            # 保存
            base = f"idx{i}"
            img_pil.save(os.path.join(out_dir, f"{base}_orig.png"))
            Image.fromarray(pred.astype(np.uint8)).save(os.path.join(out_dir, f"{base}_pred_ids.png"))
            overlay.save(os.path.join(out_dir, f"{base}_overlay.png"))

    print(f"Saved {k} visualizations to: {out_dir}")

def test_scene_parse_150(model, dataset, args, t):
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])

    metric = evaluate.load("mean_iou")

    model.eval()
    eval_dataloader = DataLoader(
        dataset,
        # collate_fn=collate_fn,
        batch_size=args.batch_size,
        shuffle=False,
    )

    # 准备分布式
    eval_dataloader, model = accelerator.prepare(eval_dataloader, model)

    # 累积所有进程上的预测与标签，最后一次性计算
    preds_all = []
    labels_all = []

    total = len(eval_dataloader)
    pbar = tqdm(
        enumerate(eval_dataloader),
        desc=f"Evaluating Round: {t}",
        total=total,
        disable=(not accelerator.is_local_main_process)
    )

    with torch.no_grad():
        for _, batch in pbar:
            outputs = model(**batch)  # 需要 batch 内含 pixel_values, labels
            logits = outputs.logits                  # [B, num_labels, h, w]
            labels = batch["labels"]                 # [B, H, W] (Long)

            # 上采样到 GT 分辨率并取 argmax
            logits_up = nn.functional.interpolate(
                logits,
                size=labels.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            pred = logits_up.argmax(dim=1)           # [B, H, W]

            pred_g, lab_g = accelerator.gather_for_metrics((pred, labels))

            preds_all.append(pred_g.detach().cpu().numpy())
            labels_all.append(lab_g.detach().cpu().numpy())

    preds_all = np.concatenate(preds_all, axis=0)
    labels_all = np.concatenate(labels_all, axis=0)

    metrics = metric._compute(
        predictions=preds_all,
        references=labels_all,
        num_labels=len(args.id2label),
        ignore_index=255,
        reduce_labels=False,
    )

    # 展开 per-class 指标，键名与您示例保持一致
    per_acc = metrics.pop("per_category_accuracy").tolist()
    per_iou = metrics.pop("per_category_iou").tolist()
    for i, v in enumerate(per_acc, start=0):
        metrics[f"accuracy_{args.id2label[i]}"] = v
    for i, v in enumerate(per_iou, start=0):
        metrics[f"iou_{args.id2label[i]}"] = v

    cur_miou = metrics.get("mean_iou", None) # The average Intersection-over-Union (IoU) across all classes.
    mean_accuracy = metrics.get("mean_accuracy", None) # The average accuracy per class (compute accuracy for each class, then take the mean, so rare classes count equally).
    overall_accuracy = metrics.get("overall_accuracy", None) # The percentage of all pixels predicted correctly (pixel-level accuracy across the whole dataset, weighted by class size).

    if accelerator.is_local_main_process:
        args.logger.info(metrics)
    
    # === 新增：可视化部分 ===
    if accelerator.is_local_main_process:  # 只在主进程做可视化
        test_scene_parse_150_path = os.path.join(args.log_path, "vis_test")
        os.makedirs(test_scene_parse_150_path, exist_ok=True)

        vis_ids = [1, 10, 15, 20, 25, 30, 35, 40, 45, 50]
        ignore_idx = 255
        mean = getattr(args.image_processor, "image_mean", [0.485, 0.456, 0.406])
        std  = getattr(args.image_processor, "image_std",  [0.229, 0.224, 0.225])
        round_id = getattr(args, "round_id", t)

        device = next(model.parameters()).device  # 自动获取模型所在设备

        # === VOC-style 0-based id2label (18=train) ===
        id2label = {
            0: "aeroplane",
            1: "bicycle",
            2: "bird",
            3: "boat",
            4: "bottle",
            5: "bus",
            6: "car",
            7: "cat",
            8: "chair",
            9: "cow",
            10: "diningtable",
            11: "dog",
            12: "horse",
            13: "motorbike",
            14: "person",
            15: "pottedplant",
            16: "sheep",
            17: "sofa",
            18: "train",       # 👈 修正
            19: "tvmonitor",
            20: "background"   # 如果没用可以去掉
        }

        def _denorm_to_uint8(pv, mean, std):
            x = pv.detach().float().cpu().permute(1, 2, 0).numpy()
            x = x * np.array(std)[None, None, :] + np.array(mean)[None, None, :]
            x = np.clip(x, 0.0, 1.0)
            return (x * 255.0).round().astype(np.uint8)

        def _colorize(mask, ignore_idx=255):
            H, W = mask.shape
            present = [int(c) for c in np.unique(mask) if c != ignore_idx]
            color = np.zeros((H, W, 3), dtype=np.uint8)
            for cid in present:
                r = (37 * cid + 3) % 256
                g = (17 * cid + 29) % 256
                b = (97 * cid + 71) % 256
                color[mask == cid] = (r, g, b)
            return color, present

        def _overlay(img, mask_color, alpha=0.5):
            return (img.astype(np.float32) * (1 - alpha) + mask_color.astype(np.float32) * alpha).astype(np.uint8)

        def _annotate_centroids(base_img, mask, present, id2label, ignore_idx=255):
            im = Image.fromarray(base_img)
            dr = ImageDraw.Draw(im)
            try:
                font = ImageFont.truetype("DejaVuSans.ttf", 16)
            except:
                font = ImageFont.load_default()
            for cid in present:
                if cid == ignore_idx:
                    continue
                ys, xs = np.where(mask == cid)
                if ys.size == 0: 
                    continue
                cy, cx = int(ys.mean()), int(xs.mean())
                name = str(id2label.get(cid, f"cls_{cid}"))
                txt = f"{cid}: {name}"
                for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                    dr.text((cx+dx, cy+dy), txt, fill=(0,0,0), font=font)
                dr.text((cx, cy), txt, fill=(255,255,255), font=font)
            return np.array(im)

        # 遍历需要可视化的索引
        for global_idx in vis_ids:
            sample = dataset[global_idx]

            pixel_values = sample["pixel_values"].unsqueeze(0).to(device)
            labels = sample["labels"].unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(pixel_values=pixel_values)
                logits = outputs.logits
                logits_up = nn.functional.interpolate(
                    logits, size=labels.shape[-2:], mode="bilinear", align_corners=False
                )
                pred = logits_up.argmax(dim=1)

            # 转 numpy
            lab_np = labels[0].cpu().numpy().astype(np.uint8)
            prd_np = pred[0].cpu().numpy().astype(np.uint8)
            img_np = _denorm_to_uint8(pixel_values[0].cpu(), mean, std)

            # resize 到 label 大小
            img_pil = Image.fromarray(img_np).resize((lab_np.shape[1], lab_np.shape[0]), Image.BILINEAR)
            img_np = np.array(img_pil)

            # 生成颜色图
            gt_color, gt_present = _colorize(lab_np, ignore_idx)
            pr_color, pr_present = _colorize(prd_np, ignore_idx)

            gt_overlay = _overlay(img_np, gt_color, alpha=0.5)
            pr_overlay = _overlay(img_np, pr_color, alpha=0.5)

            gt_anno = _annotate_centroids(gt_overlay, lab_np, gt_present, id2label, ignore_idx)
            pr_anno = _annotate_centroids(pr_overlay, prd_np, pr_present, id2label, ignore_idx)

            # 拼图
            H, W, _ = img_np.shape
            sep = 8
            canvas = Image.new("RGB", (W*3 + sep*2, H), (255,255,255))
            canvas.paste(Image.fromarray(img_np), (0, 0))
            canvas.paste(Image.fromarray(gt_anno), (W + sep, 0))
            canvas.paste(Image.fromarray(pr_anno), (W*2 + sep*2, 0))

            fname = os.path.join(test_scene_parse_150_path, f"Round{round_id}_test_{global_idx:06d}.png")
            canvas.save(fname)
            args.logger.info(f"Saved visualization: {fname}")

    return cur_miou, cur_miou, mean_accuracy, overall_accuracy, metrics

def test_sst2(model, dataset, args, t):
    # Eval for each round
    metric= evaluate.load("glue", "sst2")
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])

    model.eval()
    eval_dataloader = DataLoader(dataset, collate_fn=args.data_collator, batch_size=args.batch_size)

    eval_dataloader, model = accelerator.prepare(eval_dataloader, model)

    for step, batch in tqdm(enumerate(eval_dataloader), desc='Evaulating Round: '+str(t), total=len(eval_dataloader), disable=(not accelerator.is_local_main_process)):
        with torch.no_grad():
            outputs = model(**batch)
        predictions = outputs.logits.argmax(dim=-1)
        predictions, references = accelerator.gather_for_metrics((predictions, batch["labels"]))
        metric.add_batch(
            predictions=predictions,
            references=references,
        )

    eval_metric = metric.compute()
    cur_acc = eval_metric['accuracy']
    model = accelerator.unwrap_model(model)
    args.logger.info(eval_metric, main_process_only=True)
    return cur_acc, None

def test_qqp(model, dataset, args, t):
    # Eval for each round
    metric= evaluate.load("glue", "qqp")

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])

    model.eval()
    eval_dataloader = DataLoader(dataset, collate_fn=args.data_collator, batch_size=args.batch_size)

    eval_dataloader, model = accelerator.prepare(eval_dataloader, model)

    for step, batch in tqdm(enumerate(eval_dataloader), desc='Evaulating Round: '+str(t), total=len(eval_dataloader), disable=(not accelerator.is_local_main_process)):
        with torch.no_grad():
            outputs = model(**batch)
        predictions = outputs.logits.argmax(dim=-1)
        predictions, references = accelerator.gather_for_metrics((predictions, batch["labels"]))
        metric.add_batch(
            predictions=predictions,
            references=references,
        )

    eval_metric = metric.compute()
    cur_acc = eval_metric['accuracy']
    cur_f1 = eval_metric['f1']
    model = accelerator.unwrap_model(model)
    args.logger.info(eval_metric, main_process_only=True)

    return cur_f1, cur_acc, None

def test_qnli(model, dataset, args, t):
    # Eval for each round
    metric= evaluate.load("glue", "qnli")
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])

    model.eval()
    eval_dataloader = DataLoader(dataset, collate_fn=args.data_collator, batch_size=args.batch_size)

    eval_dataloader, model = accelerator.prepare(eval_dataloader, model)

    for step, batch in tqdm(enumerate(eval_dataloader), desc='Evaulating Round: '+str(t), total=len(eval_dataloader), disable=(not accelerator.is_local_main_process)):
        with torch.no_grad():
            outputs = model(**batch)
        predictions = outputs.logits.argmax(dim=-1)
        predictions, references = accelerator.gather_for_metrics((predictions, batch["labels"]))
        metric.add_batch(
            predictions=predictions,
            references=references,
        )

    eval_metric = metric.compute()
    cur_acc = eval_metric['accuracy']
    model = accelerator.unwrap_model(model)
    args.logger.info(eval_metric, main_process_only=True)

    return cur_acc, None

def test_ledgar(model, dataset, args, t):
    # Eval for each round
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])

    model.eval()
    eval_dataloader = DataLoader(dataset, collate_fn=args.data_collator, batch_size=args.batch_size)

    eval_dataloader, model = accelerator.prepare(eval_dataloader, model)

    predictions_list = []
    references_list = []
    for step, batch in tqdm(enumerate(eval_dataloader), desc='Evaulating Round: '+str(t), total=len(eval_dataloader), disable=(not accelerator.is_local_main_process)):
        with torch.no_grad():
            outputs = model(**batch)
        predictions = outputs.logits.argmax(dim=-1)
        predictions, references = accelerator.gather_for_metrics((predictions, batch["labels"]))
        predictions_list.append(predictions.cpu())
        references_list.append(references.cpu())

    cur_macro_f1 = f1_score(y_true=np.concatenate(references_list, axis=0), y_pred=np.concatenate(predictions_list, axis=0), average='macro', zero_division=0)
    cur_micro_f1 = f1_score(y_true=np.concatenate(references_list, axis=0), y_pred=np.concatenate(predictions_list, axis=0), average='micro', zero_division=0)
    model = accelerator.unwrap_model(model)
    args.logger.info({'macro_f1': cur_macro_f1, 'micro_f1': cur_micro_f1}, main_process_only=True)

    return cur_macro_f1, cur_micro_f1, None

def test_natural_instruction(model, dataset, args, t):
    # Eval for each round
    dataset = dataset.remove_columns(['category', 'instruction', 'input', 'output'])
    rouge = evaluate.load('./utils/evaluate/metrics/rouge/rouge.py')

    def compute_metrics(pred, label):
        labels_ids = label
        labels_ids[labels_ids == -100] = 1829
        # pred_ids = pred.predictions
        # all unnecessary tokens are removed
        pred_str = args.tokenizer.batch_decode(pred, skip_special_tokens=True)
        label_str = args.tokenizer.batch_decode(labels_ids, skip_special_tokens=True)
        rouge_output = rouge.compute(predictions=pred_str, references=label_str, use_aggregator=True)
        return {
            'rouge1': round(rouge_output["rouge1"], 4),
            'rouge2': round(rouge_output["rouge2"], 4),
            'rougeL': round(rouge_output["rougeL"], 4),
            'rougeLsum': round(rouge_output["rougeLsum"], 4)
        }
    
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])

    model.eval()
    eval_dataloader = DataLoader(dataset, 
                                collate_fn=DataCollatorForSeq2Seq(tokenizer=args.tokenizer, 
                                                                #   pad_to_multiple_of=8, return_tensors='pt', padding=True, 
                                                                  max_length=512
                                                                  ),
                                batch_size=args.test_batch_size)

    eval_dataloader, model = accelerator.prepare(eval_dataloader, model)

    # Initialize metrics
    metrics = defaultdict(list)

    for step, batch in tqdm(enumerate(eval_dataloader), desc='Evaulating Round: '+str(t), total=len(eval_dataloader), disable=(not accelerator.is_local_main_process)):
        with torch.no_grad():
            outputs = model(**batch)
        predictions = outputs.logits.argmax(dim=-1)
    #     predictions, references = accelerator.gather_for_metrics((predictions, batch["labels"]))
    #     predictions_list.append(predictions.cpu())
    #     references_list.append(references.cpu())

    # rougeL = compute_metrics(np.concatenate(predictions_list, axis=0), np.concatenate(references_list, axis=0))['rougeL']
    # model = accelerator.unwrap_model(model)
    # args.logger.info({'rougeL': rougeL}, main_process_only=True)
    
            # Synchronize across devices
        # predictions, references = accelerator.gather_for_metrics((predictions, batch["labels"]))

        # Compute metrics for the current batch
        batch_metrics = compute_metrics(predictions.cpu().numpy(), batch["labels"].cpu().numpy())

        # Aggregate the metrics incrementally
        for key, value in batch_metrics.items():
            metrics[key].append(value)

    # Compute average of metrics
    final_metrics = {key: np.mean(values) for key, values in metrics.items()}
    rougeL = final_metrics['rougeL']

    # Log the results
    model = accelerator.unwrap_model(model)
    args.logger.info({'rougeL': rougeL}, main_process_only=True)

    return rougeL, None

def test_dolly15k(model, dataset, args, t):
    # Eval for each round
    dataset = dataset.remove_columns(['id','category', 'instruction', 'context', 'response'])
    rouge = evaluate.load('./utils/evaluate/metrics/rouge/rouge.py')

    def compute_metrics(pred, label):
        labels_ids = label
        labels_ids[labels_ids == -100] = 1829
        # pred_ids = pred.predictions
        # all unnecessary tokens are removed
        pred_str = args.tokenizer.batch_decode(pred, skip_special_tokens=True)
        label_str = args.tokenizer.batch_decode(labels_ids, skip_special_tokens=True)
        rouge_output = rouge.compute(predictions=pred_str, references=label_str, use_aggregator=True)
        return {
            'rouge1': round(rouge_output["rouge1"], 4),
            'rouge2': round(rouge_output["rouge2"], 4),
            'rougeL': round(rouge_output["rougeL"], 4),
            'rougeLsum': round(rouge_output["rougeLsum"], 4)
        }
    
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])

    model.eval()
    eval_dataloader = DataLoader(dataset, 
                                collate_fn=DataCollatorForSeq2Seq(tokenizer=args.tokenizer, 
                                                                #   pad_to_multiple_of=8, return_tensors='pt', padding=True, 
                                                                  max_length=512
                                                                  ),
                                batch_size=args.test_batch_size)

    eval_dataloader, model = accelerator.prepare(eval_dataloader, model)

    # Initialize metrics
    metrics = defaultdict(list)

    for step, batch in tqdm(enumerate(eval_dataloader), desc='Evaulating Round: '+str(t), total=len(eval_dataloader), disable=(not accelerator.is_local_main_process)):
        with torch.no_grad():
            outputs = model(**batch)
        predictions = outputs.logits.argmax(dim=-1)
    #     predictions, references = accelerator.gather_for_metrics((predictions, batch["labels"]))
    #     predictions_list.append(predictions.cpu())
    #     references_list.append(references.cpu())

    # rougeL = compute_metrics(np.concatenate(predictions_list, axis=0), np.concatenate(references_list, axis=0))['rougeL']
    # model = accelerator.unwrap_model(model)
    # args.logger.info({'rougeL': rougeL}, main_process_only=True)
    
            # Synchronize across devices
        # predictions, references = accelerator.gather_for_metrics((predictions, batch["labels"]))

        # Compute metrics for the current batch
        batch_metrics = compute_metrics(predictions.cpu().numpy(), batch["labels"].cpu().numpy())

        # Aggregate the metrics incrementally
        for key, value in batch_metrics.items():
            metrics[key].append(value)

    # Compute average of metrics
    final_metrics = {key: np.mean(values) for key, values in metrics.items()}
    rougeL = final_metrics['rougeL']

    # Log the results
    model = accelerator.unwrap_model(model)
    args.logger.info({'rougeL': rougeL}, main_process_only=True)

    return rougeL, None

def test_belebele(model, dataset, args, t):
    # Eval for each round
    metric = evaluate.load("accuracy")
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])

    model.eval()
    eval_dataloader = DataLoader(dataset, collate_fn=DataCollatorForMultipleChoice(tokenizer=args.tokenizer), batch_size=args.batch_size)

    eval_dataloader, model = accelerator.prepare(eval_dataloader, model)

    for step, batch in tqdm(enumerate(eval_dataloader), desc='Evaulating Round: '+str(t), total=len(eval_dataloader), disable=(not accelerator.is_local_main_process)):
        with torch.no_grad():
            outputs = model(**batch)
        predictions = outputs.logits.argmax(dim=-1)
        predictions, references = accelerator.gather_for_metrics((predictions, batch["labels"]))
        metric.add_batch(
            predictions=predictions,
            references=references,
        )

    eval_metric = metric.compute()
    cur_acc = eval_metric['accuracy']
    model = accelerator.unwrap_model(model)
    args.logger.info(eval_metric, main_process_only=True)

    return cur_acc, None

def test(net_g, dataset, args):
    net_g = copy.deepcopy(net_g).to(args.device)
    loss_func = nn.CrossEntropyLoss()
    net_g.eval()
    # testing
    test_loss = 0
    correct = 0
    if args.dataset == 'femnist':
        data_loader = DataLoader(dataset, collate_fn=collate_fn, batch_size=args.batch_size)
    else:
        data_loader = DataLoader(dataset, batch_size=args.test_batch_size)

    # attack init
    attack_flag = False
    if hasattr(args, 'attack'):
        if args.attack != 'None':
            attack_flag = True
    if attack_flag:
        attack_ratio = args.num_attackers / args.num_selected_users
        poison_data_iteration = int(attack_ratio * len(data_loader))

    for index, batch in enumerate(data_loader):
        if args.dataset == 'femnist':
            data, target = batch['pixel_values'], batch['labels']
        else:
            data, target = batch
        ################## <<< Attack Point 3: trigger for all data during testing
        if attack_flag:
            if index < poison_data_iteration:
                if args.attack == 'dba':
                    trigger_cnt = index % args.trigger_num
                    data, target = dba_poison(data, target, args, trigger_cnt, evaluation=True)
                elif args.attack == 'edge':
                    data, target = edge_poison(data, target, args, evaluation=True)
                
        data, target = data.to(args.device), target.to(args.device)
        # print(data[0], target[0])
        
        log_probs = net_g(data)

        test_loss += loss_func(log_probs, target).item()
        # get the index of the max log-probability
        # print(log_probs[0])
        # print(torch.max(log_probs[0], -2))
        # exit()
        if args.dataset == 'shakespeare':
            _, predicted = torch.max(log_probs, -2)
            # correct += predicted[:,-1].eq(target[:,-1]).sum()
            correct += predicted.eq(target).sum()/target.shape[1]
            # print(predicted[:,-1].eq(target[:,-1]))
        else:
            _, predicted = torch.max(log_probs, -1)
            correct += predicted.eq(target).sum()

    test_loss /= len(dataset)
    # print(correct, len(datatest))
    accuracy = 100.00 * correct.item() / len(dataset)
    return accuracy, test_loss

def extract_results(tokenized_data, args):
    target = tokenized_data['labels'].clone()
    target[target==-100] = 0
    untokenized_target = args.tokenizer.batch_decode(target)
    target_list = []
    for item in untokenized_target:
        item = item.replace('<unk>', '').replace('<pad>', '')
        target_list.append(item)
    return target_list

    net_g.eval()
    binary = []

    correct = 0
    test_loss = 0
    for step, batch in enumerate(tqdm(dataset)):
        batch = {k: v.to(args.device) for k, v in batch.items()}
        batch['labels'] = batch['labels'].float()
        with torch.no_grad():
            outputs = net_g.base_model(batch['input_ids'])['logits'].view(-1, 90, 80)
            # test_loss += outputs.['loss']
            _, predicted = torch.max(outputs, -2)
            correct += predicted.eq(batch['labels']).sum()/batch['labels'].shape[1]
            # print(predicted.eq(batch['labels']).sum()/batch['labels'].shape[1]/batch['labels'].shape[0])

    # test_loss /= len(dataset)
    accuracy = 100.00 * correct.item() / len(dataset.dataset)
    return accuracy, None