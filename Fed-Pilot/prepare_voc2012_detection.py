#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

from datasets import Dataset, DatasetDict, Features, Image, Sequence, Value, ClassLabel
from PIL import Image as PILImage

# -----------------------------
# VOC 20 类（id: 0..19）
# -----------------------------
VOC_DET_CLASSES = [
    "aeroplane","bicycle","bird","boat","bottle",
    "bus","car","cat","chair","cow",
    "diningtable","dog","horse","motorbike","person",
    "pottedplant","sheep","sofa","train","tvmonitor",
]
CAT2ID = {c: i for i, c in enumerate(VOC_DET_CLASSES)}

def parse_voc_xml(xml_path: Path, include_difficult: bool):
    """
    返回：
      img_info: dict(width,height,filename)
      objs: list of dicts [{bbox:[x,y,w,h], area:int, category:int}, ...]
    """
    root = ET.parse(str(xml_path)).getroot()
    size = root.find("size")
    width = int(size.findtext("width"))
    height = int(size.findtext("height"))
    filename = root.findtext("filename")

    objs, oid = [], 0
    for obj in root.findall("object"):
        diff = int(obj.findtext("difficult") or 0)
        if (not include_difficult) and diff == 1:
            continue

        name = (obj.findtext("name") or "").strip().lower()
        if name not in CAT2ID:
            continue
        cid = CAT2ID[name]

        bnd = obj.find("bndbox")
        xmin = float(bnd.findtext("xmin"))
        ymin = float(bnd.findtext("ymin"))
        xmax = float(bnd.findtext("xmax"))
        ymax = float(bnd.findtext("ymax"))

        # clip 到图像范围
        xmin = max(0.0, min(xmin, width - 1))
        ymin = max(0.0, min(ymin, height - 1))
        xmax = max(0.0, min(xmax, width - 1))
        ymax = max(0.0, min(ymax, height - 1))

        w = max(0.0, xmax - xmin)
        h = max(0.0, ymax - ymin)
        if w <= 0 or h <= 0:
            continue

        bbox = [xmin, ymin, w, h]  # COCO 风格：左上角 + 宽高
        area = int(round(w * h))
        objs.append({"id": oid, "bbox": bbox, "area": area, "category": cid})
        oid += 1

    img_info = {"width": width, "height": height, "filename": filename}
    return img_info, objs

def build_split(voc_root: Path, ids_txt: Path, include_difficult: bool):
    """
    构造 records：
      image_id:int, image:path, width:int, height:int,
      objects:{id:[], area:[], bbox:[[...],[...]], category:[]}
    """
    img_dir = voc_root / "JPEGImages"
    ann_dir = voc_root / "Annotations"

    image_ids = [ln.strip() for ln in open(ids_txt, "r") if ln.strip()]
    records = []

    for sid in image_ids:
        xml_path = ann_dir / f"{sid}.xml"
        img_path = img_dir / f"{sid}.jpg"
        if not xml_path.exists() or not img_path.exists():
            # 如需兼容 .JPEG/.png，可在此扩展
            continue

        img_info, objs = parse_voc_xml(xml_path, include_difficult)

        # 用 PIL 校验尺寸（个别标注可能与真实尺寸不同）
        try:
            with PILImage.open(img_path) as im:
                w0, h0 = im.size
        except Exception:
            w0, h0 = img_info["width"], img_info["height"]

        record = {
            "image_id": int(sid) if sid.isdigit() else len(records),
            "image": str(img_path),
            "width": int(w0),
            "height": int(h0),
            "objects": {
                "id": [o["id"] for o in objs],
                "area": [o["area"] for o in objs],
                "bbox": [o["bbox"] for o in objs],          # [[x,y,w,h], ...]
                "category": [o["category"] for o in objs],  # ints -> ClassLabel
            },
        }
        records.append(record)

    return records

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc-root", type=Path, default=Path("VOC2012"),
                    help="Path to VOC root (contains JPEGImages/, Annotations/, ImageSets/)")
    ap.add_argument("--train-split", type=str, default="train",
                    help="ImageSets/Main 下的训练 split（如 train 或 trainval）")
    ap.add_argument("--val-split", type=str, default="val",
                    help="ImageSets/Main 下的验证 split（如 val）")
    ap.add_argument("--include-difficult", action="store_true",
                    help="是否保留 difficult=1 目标（默认丢弃，更贴近 VOC 评测设定）")
    ap.add_argument("--repo-id", type=str, default="TNILab/pascal_voc2012_det_train_val",
                    help="Hugging Face dataset repo id")
    args = ap.parse_args()

    split_dir = args.voc_root / "ImageSets" / "Main"
    train_ids = split_dir / f"{args.train_split}.txt"
    val_ids   = split_dir / f"{args.val_split}.txt"
    if not train_ids.exists(): raise FileNotFoundError(train_ids)
    if not val_ids.exists():   raise FileNotFoundError(val_ids)

    # 和 cppe-5 一致的列设计；category 用 Sequence(ClassLabel)
    features = Features({
        "image_id": Value("int64"),
        "image": Image(),
        "width": Value("int32"),
        "height": Value("int32"),
        "objects": {
            "id": Sequence(Value("int64")),
            "area": Sequence(Value("int32")),
            "bbox": Sequence(Sequence(Value("float32"), length=4)),  # [x,y,w,h]
            "category": Sequence(ClassLabel(names=VOC_DET_CLASSES)),
        },
    })

    train_recs = build_split(args.voc_root, train_ids, args.include_difficult)
    val_recs   = build_split(args.voc_root, val_ids,   args.include_difficult)

    ds = DatasetDict({
        "train": Dataset.from_list(train_recs, features=features),
        "validation": Dataset.from_list(val_recs, features=features),
    })

    print(ds)
    ex = ds["train"][0]
    print("Example objects:", {k: (v[:2] if isinstance(v, list) else v) for k, v in ex["objects"].items()})

    ds.push_to_hub(args.repo_id)
    print(f"Pushed to hub: {args.repo_id}")

if __name__ == "__main__":
    main()