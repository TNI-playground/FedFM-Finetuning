#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare Pascal VOC2012 Semantic Segmentation as a Hugging Face dataset
Columns:
  - image: datasets.Image (original image)
  - annotation: datasets.Image (indexed PNG mask)
  - scene_category: ClassLabel (0..20, includes 'background')
"""

import argparse
from pathlib import Path
import numpy as np
from datasets import Dataset, DatasetDict, Image, Features, ClassLabel, Value

# ----------------------------
# VOC classes (21, including background)
# ----------------------------
VOC_CLASSES = [
    "background",
    "aeroplane","bicycle","bird","boat","bottle",
    "bus","car","cat","chair","cow",
    "diningtable","dog","horse","motorbike","person",
    "pottedplant","sheep","sofa","train","tvmonitor",
]
SCENE_LABEL = ClassLabel(names=VOC_CLASSES)  # ids: 0..20

# ----------------------------
# Helpers
# ----------------------------
def read_ids(txt_path: Path):
    with open(txt_path, "r") as f:
        return [ln.strip() for ln in f if ln.strip()]

def build_records(ids, img_dir: Path, mask_dir: Path):
    return [
        {"image": str(img_dir / f"{sid}.jpg"),
         "annotation": str(mask_dir / f"{sid}.png")}
        for sid in ids
    ]

def dominant_class_from_mask(mask_pil):
    """
    Return a VOC class id in [0..20].
    Ignores void(255) and background(0) when choosing the dominant object class.
    Falls back to background (0) if no object pixels exist.
    """
    arr = np.array(mask_pil, dtype=np.uint8)
    # remove void and background
    arr = arr[(arr != 255) & (arr != 0)]
    if arr.size == 0:
        return 0  # fallback: background
    counts = np.bincount(arr, minlength=256)  # counts[1..20] used
    return int(counts.argmax())  # 1..20

def add_scene_category(example):
    cid = dominant_class_from_mask(example["annotation"])  # 0..20
    example["scene_category"] = cid  # store integer id for ClassLabel
    return example

# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--voc-root", type=Path, default=Path("VOC2012"),
        help="Path to VOC2012 root (contains JPEGImages/, SegmentationClass/, ImageSets/Segmentation/)",
    )
    ap.add_argument(
        "--repo-id", type=str, default="TNILab/pascal_voc_seg_train_val",
        help="Hub repo id, e.g. yourname/pascal-voc2012-segmentation",
    )
    ap.add_argument(
        "--num-proc", type=int, default=None,
        help="Optional multiprocessing workers for map()",
    )
    args = ap.parse_args()

    voc = args.voc_root
    img_dir  = voc / "JPEGImages"
    mask_dir = voc / "SegmentationClass"
    split_dir = voc / "ImageSets" / "Segmentation"

    splits = {
        "train": split_dir / "train.txt",
        "validation": split_dir / "val.txt",
    }
    for name, p in splits.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing split file: {p}")

    # Base features: two image columns
    base_features = Features({
        "image": Image(),
        "annotation": Image(),
    })

    # Build DatasetDict
    ddict = {}
    for split, txt in splits.items():
        ids = read_ids(txt)
        recs = build_records(ids, img_dir, mask_dir)
        ddict[split] = Dataset.from_list(recs, features=base_features)

    ds = DatasetDict(ddict)

    # Add scene_category (ClassLabel, 21 classes including background)
    new_features = ds["train"].features.copy()
    new_features["scene_category"] = SCENE_LABEL

    ds = ds.map(add_scene_category, features=new_features, num_proc=args.num_proc)

    # Quick sanity check
    print(ds)
    ex = ds["train"][0]["scene_category"]
    print("Example scene_category id:", ex, "| name:", SCENE_LABEL.int2str(ex))

    ds.push_to_hub(args.repo_id)
    print(f"Pushed to hub: {args.repo_id}")

if __name__ == "__main__":
    main()