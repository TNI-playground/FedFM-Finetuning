import os
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import Dict, List, Tuple, Optional

@torch.no_grad()
def visualize_yolos_batch(
    model,
    image_processor,
    batch: Dict[str, torch.Tensor],
    id2label: Dict[int, str],
    save_dir: str = "vis_yolos",
    file_prefix: str = "yolos",
    score_thresh: float = 0.5,
    font_path: Optional[str] = None,
    max_dets_per_image: Optional[int] = None,
):
    """
    - 需要 batch 至少包含: pixel_values(B,3,H,W)
    - 若 batch 含 labels(list[dict]，来自你的 annotations)，会一起可视化 GT(红)
    - 输出: vis_yolos/ 下若干 .jpg

    预测: 绿色框 + 类别/分数
    GT:   红色框 + 类别
    """
    os.makedirs(save_dir, exist_ok=True)
    model.eval()
    device = next(model.parameters()).device

    pixel_values = batch["pixel_values"].to(device)
    outputs = model(pixel_values=pixel_values)

    # 逆归一化获得原始分辨率（与进入模型相同的 HxW），并记录尺寸
    imgs_uint8, sizes_hw = _denorm_from_pixel_values(pixel_values, image_processor)

    # 映射检测结果回到图像尺寸
    results = image_processor.post_process_object_detection(
        outputs,
        threshold=score_thresh,
        target_sizes=[(h, w) for (h, w) in sizes_hw],
    )

    # 字体
    font = None
    if font_path:
        try:
            font = ImageFont.truetype(font_path, size=14)
        except Exception:
            font = None

    # 取 GT（若存在）
    gt_list = None
    if "labels" in batch and isinstance(batch["labels"], (list, tuple)):
        # HF image_processor把 annotations 处理成 list[dict]，其中包含 'boxes'(xyxy) 与 'class_labels'
        gt_list = batch["labels"]

    for i, (img_arr, pred) in enumerate(zip(imgs_uint8, results)):
        img = Image.fromarray(img_arr)
        draw = ImageDraw.Draw(img)

        # ---------- 绘制预测 ----------
        boxes = pred["boxes"].cpu().tolist()
        scores = pred["scores"].cpu().tolist()
        labels = pred["labels"].cpu().tolist()

        # 限制每图最多绘制数量（可选）
        order = list(range(len(scores)))
        if max_dets_per_image is not None and len(order) > max_dets_per_image:
            # 简单按分数排序取前 k
            order = sorted(order, key=lambda j: -scores[j])[:max_dets_per_image]

        for j in order:
            x0, y0, x1, y1 = boxes[j]
            cls_id = int(labels[j])
            score = float(scores[j])
            cls_name = id2label.get(cls_id, str(cls_id))

            # 预测框（绿）
            draw.rectangle([(x0, y0), (x1, y1)], outline=(0, 255, 0), width=3)
            text = f"{cls_name} {score:.2f}"
            _draw_filled_text(draw, x0, y0, text, fill_box=(0, 255, 0), fill_text=(0, 0, 0), font=font)

        # ---------- 绘制 GT ----------
        if gt_list is not None:
            gtd = gt_list[i]
            gt_boxes = gtd.get("boxes", None)
            gt_labels = gtd.get("class_labels", None)
            if gt_boxes is not None and gt_labels is not None:
                gt_boxes = gt_boxes.cpu().tolist() if torch.is_tensor(gt_boxes) else gt_boxes
                gt_labels = gt_labels.cpu().tolist() if torch.is_tensor(gt_labels) else gt_labels
                for (x0, y0, x1, y1), cls_id in zip(gt_boxes, gt_labels):
                    cls_name = id2label.get(int(cls_id), str(int(cls_id)))
                    draw.rectangle([(x0, y0), (x1, y1)], outline=(255, 0, 0), width=2)
                    _draw_filled_text(draw, x0, y0, f"GT:{cls_name}", fill_box=(255, 0, 0), fill_text=(255, 255, 255), font=font)

        out_path = os.path.join(save_dir, f"{file_prefix}_{i:05d}.jpg")
        img.save(out_path, quality=95)

def _denorm_from_pixel_values(pixel_values: torch.Tensor, image_processor) -> Tuple[List[np.ndarray], List[Tuple[int,int]]]:
    mean = getattr(image_processor, "image_mean", [0.485, 0.456, 0.406])
    std  = getattr(image_processor, "image_std",  [0.229, 0.224, 0.225])
    mean = torch.tensor(mean, device=pixel_values.device).view(1, 3, 1, 1)
    std  = torch.tensor(std,  device=pixel_values.device).view(1, 3, 1, 1)
    pv = (pixel_values * std + mean).clamp(0, 1)

    imgs_uint8, sizes_hw = [], []
    for i in range(pv.shape[0]):
        img = pv[i]  # (3,H,W)
        h, w = img.shape[1], img.shape[2]
        sizes_hw.append((h, w))
        img = (img.permute(1, 2, 0).detach().cpu().numpy() * 255).round().astype(np.uint8)
        imgs_uint8.append(img)
    return imgs_uint8, sizes_hw

def _draw_filled_text(draw: ImageDraw.ImageDraw, x: float, y: float, text: str,
                      fill_box=(0,0,0), fill_text=(255,255,255), font=None):
    # 绘制带背景的文字标签
    bbox = draw.textbbox((0,0), text, font=font)
    tw, th = bbox[2]-bbox[0], bbox[3]-bbox[1]
    bg = [x, max(y - th - 4, 0), x + tw + 6, max(y, th + 4)]
    draw.rectangle(bg, fill=fill_box)
    draw.text((x + 3, max(y - th - 3, 0)), text, fill=fill_text, font=font)