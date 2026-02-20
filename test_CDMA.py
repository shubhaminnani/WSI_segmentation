import argparse
import logging
import os
import random
from typing import List, Dict

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from dataloaders.dataset import get_val_WSI_loader
from monai.inferers import sliding_window_inference
from utils.Metrics import DiceMetric
from utils.losses import DiceLoss
from core.networks import MTNet
from calculate_dice import calculate_dice

# allow very large images if needed
Image.MAX_IMAGE_PIXELS = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CDMA Pytorch WSI test (DigestPath 2019)")
    parser.add_argument("--dataset_root", type=str, default="", help="dataset root")
    parser.add_argument("--batch_size", type=int, default=4, help="batch size")
    parser.add_argument("--labeled_bs", type=int, default=4)
    parser.add_argument("--num_class", type=int, default=2, help="number of classes")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--gpu", nargs="+", type=int, default=[0], help="GPU ids")
    parser.add_argument("--save_folder", default="model")
    parser.add_argument("--num_workers", default=8, type=int)
    parser.add_argument("--max_epoch", default=500, type=int)
    parser.add_argument("--consistency", type=float, default=0.1, help="consistency weight")
    parser.add_argument("--input_size", default=256, type=int)
    parser.add_argument("--overlap", default=0.0, type=float)
    return parser.parse_args()


def get_files(data_root: str) -> List[Dict[str, str]]:
    """
    Expect subfolders:
      data_root/images/
      data_root/labels/
    Returns list of {'img': ..., 'label': ...}
    """
    files: List[Dict[str, str]] = []
    images_dir = os.path.join(data_root, "images")
    labels_dir = os.path.join(data_root, "labels")

    if not os.path.isdir(images_dir):
        return files

    for fname in os.listdir(images_dir):
        img_path = os.path.join(images_dir, fname)
        label_name = f"{os.path.splitext(fname)[0]}_mask.png"
        label_path = os.path.join(labels_dir, label_name)
        files.append({"img": img_path, "label": label_path})

    return files


def validate_WSI(
    args: argparse.Namespace,
    model: torch.nn.Module,
    val_loader,
    overlap: float = 0.25,
    save_folder: str = None,
    save_csv: str = None,
):
    """
    Run sliding-window inference over WSI-like inputs and optionally save
    predictions as pngs. Returns computed dice values dict.
    """
    model.eval()
    device = next(model.parameters()).device
    dice_metric = DiceMetric(num_class=args.num_class)

    with torch.no_grad():
        for val_data in tqdm(val_loader, desc="WSI Inference"):
            val_images = val_data["img"].to(device)
            val_labels = val_data["label"].to(device)

            # sliding window inference returns tensor shape [B, C, H, W]
            val_outputs = sliding_window_inference(
                val_images,
                [args.input_size, args.input_size],
                args.batch_size,
                model,
                overlap=overlap,
                mode="gaussian",
            )

            preds = val_outputs  # [B, C, H, W]
            # Add to dice metric using head prediction (argmax over channel axis)
            dice_metric.add_batch(preds, val_labels[:, 0, :, :])

            # Save first sample from batch as PNG (keep old behavior)
            batch_names = val_data["img_meta_dict"]["filename_or_obj"]
            sample_name = os.path.basename(batch_names[0])
            # convert predictions to numpy and compute per-pixel class (H,W)
            val_numpy = preds[0].cpu().numpy()  # (C, H, W)
            val_pred = val_numpy.argmax(axis=0)  # (H, W), int class ids
            val_pred_img = np.array(val_pred * 255, dtype=np.uint8)

            if save_folder:
                os.makedirs(save_folder, exist_ok=True)
                out_path = os.path.join(save_folder, f"{os.path.splitext(sample_name)[0]}.png")
                Image.fromarray(val_pred_img).save(out_path)

    dice_value = dice_metric.compute_dice(verbose=True)
    print("Computed WSI dice:", dice_value)
    return dice_value


def setup_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def main():
    logging.basicConfig(level=logging.INFO)
    args = parse_args()

    portion = 100
    setup_seed(1)

    dice_loss = DiceLoss(n_classes=args.num_class)

    # ensure GPU is configured if available
    if torch.cuda.is_available() and args.gpu:
        try:
            torch.cuda.set_device(args.gpu[0])
        except Exception as e:
            logging.warning(f"Couldn't set CUDA device {args.gpu[0]}: {e}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # test / output folders
    save_folder = os.path.join("test_results_latest", f"{portion}_cdma_{args.batch_size}_test")
    os.makedirs(save_folder, exist_ok=True)

    gt_path = "datasets/digestpath2019/tissue-test/labels"
    test_WSI_data_root = "datasets/digestpath2019/tissue-test/"
    test_WSI_files = get_files(test_WSI_data_root)

    if len(test_WSI_files) == 0:
        logging.error(f"No test files found under {test_WSI_data_root}")
        return

    test_WSI_loader = get_val_WSI_loader(test_WSI_files, args)

    # build model and load checkpoint
    test_model = MTNet("resnet50", num_classes=args.num_class, use_group_norm=True, train=False).to(device)
    test_model.eval()
    ckpt_path = os.path.join("model", f"cdma_{portion}_best.pth")
    if not os.path.exists(ckpt_path):
        logging.error(f"Checkpoint not found: {ckpt_path}")
        return

    try:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        test_model.load_state_dict(ckpt, strict=True)
        logging.info(f"Loaded checkpoint: {ckpt_path}")
    except Exception as e:
        logging.exception(f"Failed to load checkpoint {ckpt_path}: {e}")
        return

    save_csv = os.path.join("results_csv", f"cdma_portion_{portion}.csv")
    os.makedirs(os.path.dirname(save_csv), exist_ok=True)

    test_dice_WSI = validate_WSI(
        args, test_model, test_WSI_loader, overlap=args.overlap, save_folder=save_folder, save_csv=save_csv
    )

    dice_score = calculate_dice(gt_path, save_folder)
    print("calculate_dice (external):", dice_score)

    logging.info("test dice (WSI mean): %.4f", test_dice_WSI.get("class_dice").mean() if "class_dice" in test_dice_WSI else 0.0)


if __name__ == "__main__":
    main()