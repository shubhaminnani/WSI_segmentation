from __future__ import annotations

import os
import shutil
from typing import List
from random import shuffle

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

Image.MAX_IMAGE_PIXELS = None


def filter_mask(img_names: List[str]) -> List[str]:
    """Return filenames that do NOT include 'mask' in the name."""
    return [name for name in img_names if "mask" not in name]


def check_blank(patch: Image.Image, threshold_low: int = 200, threshold_high: int = 255) -> bool:
    """
    Return True if patch is NOT blank (i.e., mean pixel value < threshold_low).
    The original behavior returned False for blank images (mean between 200 and 255).
    """
    arr = np.array(patch.convert("RGB"))
    m = arr.mean()
    return not (threshold_low <= m <= threshold_high)


def filter_names_by_size(mask_root: str, img_names: List[str], max_width: int = 8000, max_height: int = 8000) -> List[str]:
    """
    Keep only images whose corresponding mask (or image) dimensions are below the given limits.
    Note: this inspects the file at mask_root/<img_name>.
    """
    filtered: List[str] = []
    for img_name in img_names:
        path = os.path.join(mask_root, img_name)
        try:
            with Image.open(path) as im:
                w, h = im.size
            if w < max_width and h < max_height:
                filtered.append(img_name)
        except Exception as e:
            print(f"Warning: failed to open {path}: {e}")
    return filtered


def ensure_clean_dirs(target_root: str) -> None:
    """
    Ensure target_root contains fresh 'images/' and 'labels/' directories.
    This will remove only those two directories if they exist (safer than removing the whole target).
    """
    images_dir = os.path.join(target_root, "images")
    labels_dir = os.path.join(target_root, "labels")

    for d in (images_dir, labels_dir):
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)


def move_file(source_root: str, target_root: str, source_names: List[str], dry_run: bool = False) -> None:
    """
    Copy images and their masks from source_root to target_root/images and target_root/labels.
    Expects mask filename = <name_without_ext>_mask.png
    """
    ensure_clean_dirs(target_root)
    target_image_root = os.path.join(target_root, "images")
    target_label_root = os.path.join(target_root, "labels")

    for name in tqdm(source_names, desc=f"Copying to {target_root}"):
        source_image = os.path.join(source_root, name)
        source_label = os.path.join(source_root, f"{os.path.splitext(name)[0]}_mask.png")

        if not os.path.exists(source_image):
            print(f"Missing image (skipping): {source_image}")
            continue
        if not os.path.exists(source_label):
            print(f"Missing label (skipping): {source_label}")
            continue

        dst_image = os.path.join(target_image_root, name)
        dst_label = os.path.join(target_label_root, f"{os.path.splitext(name)[0]}_mask.png")

        if dry_run:
            # only print what would be done
            print(f"[dry-run] copy {source_image} -> {dst_image}")
            print(f"[dry-run] copy {source_label} -> {dst_label}")
        else:
            shutil.copy2(source_image, dst_image)
            shutil.copy2(source_label, dst_label)


if __name__ == "__main__":
    np.random.seed(66)

    # source root where original images and masks live
    all_root = "tissue-train-pos-v1/tissue-train-pos-v1/"

    # read and filter names
    all_names = os.listdir(all_root)
    all_names = filter_mask(all_names)
    # optionally filter by size; commented out because it opens each image
    # all_names = filter_names_by_size(all_root, all_names)

    print("Total candidate files:", len(all_names))

    # load train/val/test cohorts from CSVs (these should list image names without extension in your current CSVs)
    train_names = pd.read_csv("tiling_data_csv/train_cohort.csv")["Image"].to_list()
    train_names = [f"{n}.jpg" for n in train_names]

    val_names = pd.read_csv("tiling_data_csv/val_cohort.csv")["Image"].to_list()
    val_names = [f"{n}.jpg" for n in val_names]

    test_names = pd.read_csv("tiling_data_csv/test_cohort.csv")["Image"].to_list()
    test_names = [f"{n}.jpg" for n in test_names]

    # Optionally shuffle a local subset (keeps deterministic seed above)
    # shuffle(all_names)

    # quick sanity prints
    print(f"train: {len(train_names)}, val: {len(val_names)}, test: {len(test_names)}")

    dry_run = False  # set True to preview operations without copying

    move_file(all_root, "datasets/digestpath2019/tissue-train/", train_names, dry_run=dry_run)
    move_file(all_root, "datasets/digestpath2019/tissue-val/", val_names, dry_run=dry_run)
    move_file(all_root, "datasets/digestpath2019/tissue-test/", test_names, dry_run=dry_run)