import argparse
import logging
import os
import random
import time
from typing import List, Dict

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from tensorboardX import SummaryWriter
from tqdm import tqdm

from dataloaders.dataset import get_train_loader, get_val_loader, get_val_WSI_loader
from monai.inferers import sliding_window_inference
from utils.Metrics import DiceMetric
from utils.losses import DiceLoss, KDLoss, entropy_loss
from core.networks import MTNet
from calculate_dice import calculate_dice

# Allow very large images if needed
Image.MAX_IMAGE_PIXELS = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CDMA Pytorch implementation on Digest Path 2019"
    )
    parser.add_argument("--dataset_root", type=str, default="", help="training images")
    parser.add_argument("--batch_size", type=int, default=8, help="Train batch size")
    parser.add_argument("--labeled_bs", type=int, default=32)
    parser.add_argument("--num_class", type=int, default=2, help="Train class num")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--gpu", nargs="+", type=int, default=[0])
    parser.add_argument("--save_folder", default="model")
    parser.add_argument("--num_workers", default=32, type=int)
    parser.add_argument("--max_epoch", default=500, type=int)
    parser.add_argument("--consistency", type=float, default=0.1, help="consistency")
    parser.add_argument("--input_size", default=512, type=int)
    parser.add_argument("--overlap", default=0.5, type=float)
    return parser.parse_args()


def get_files(data_root: str) -> List[Dict[str, str]]:
    """
    Construct a list of dicts {'img': path_to_image, 'label': path_to_label}
    Expects `data_root/images/` and `data_root/labels/` directories.
    """
    files = []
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


def get_deeplab(args: argparse.Namespace, ema: bool = False):
    """Create model, wrap with DataParallel, and build optimizer."""
    model = MTNet("resnet50", num_classes=args.num_class, use_group_norm=True)
    model = torch.nn.DataParallel(model, device_ids=args.gpu).cuda()
    param_groups = model.module.get_parameter_groups(None)

    optimizer = optim.SGD(
        [
            {"params": param_groups[0], "lr": args.lr},
            {"params": param_groups[1], "lr": 2 * args.lr},
            {"params": param_groups[2], "lr": 10 * args.lr},
            {"params": param_groups[3], "lr": 20 * args.lr},
        ],
        momentum=0.9,
        weight_decay=args.weight_decay,
        nesterov=True,
    )

    if ema:
        for param in model.module.parameters():
            param.detach_()

    return model, optimizer


def setup_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def train(
    args: argparse.Namespace,
    model: torch.nn.Module,
    train_loader,
    optimizer: optim.Optimizer,
    iter_num: int,
    epoch: int,
    writer: SummaryWriter,
    dice_loss: DiceLoss,
):
    """Single epoch training. Returns average supervised loss and last lr."""
    model.train()
    device = next(model.parameters()).device
    kd_loss = KDLoss(T=10)
    epoch_loss_sup = 0.0
    epoch_loss_en = 0.0
    epoch_loss_cross = 0.0

    dice_metric = DiceMetric(num_class=args.num_class)

    for batch_data in tqdm(train_loader, desc=f"Train Epoch {epoch}"):
        batch_names = batch_data["img_meta_dict"]["filename_or_obj"]
        inputs = batch_data["img"].float().to(device)
        labels = batch_data["label"].to(device)

        outputs1, outputs2, outputs3 = model(inputs)

        outputs1_soft = torch.softmax(outputs1, dim=1)
        outputs2_soft = torch.softmax(outputs2, dim=1)
        outputs3_soft = torch.softmax(outputs3, dim=1)

        # supervised loss (combined Dice + CE per head)
        loss_sup = (
            0.5 * dice_loss(outputs1_soft, labels)
            + 0.5 * F.cross_entropy(outputs1, labels[:, 0, :, :].long())
            + 0.5 * dice_loss(outputs2_soft, labels)
            + 0.5 * F.cross_entropy(outputs2, labels[:, 0, :, :].long())
            + 0.5 * dice_loss(outputs3_soft, labels)
            + 0.5 * F.cross_entropy(outputs3, labels[:, 0, :, :].long())
        ) / 3.0

        # entropy loss on average prediction
        outputs_avg_soft = (outputs1_soft + outputs2_soft + outputs3_soft) / 3.0
        en_loss = entropy_loss(outputs_avg_soft, C=args.num_class)

        # pairwise KD cross losses
        def _reshape_for_kd(x):
            # shape (N*H*W, C)
            return x.permute(0, 2, 3, 1).reshape(-1, args.num_class)

        cross_loss1 = kd_loss(_reshape_for_kd(outputs1), _reshape_for_kd(outputs2).detach()) + kd_loss(
            _reshape_for_kd(outputs1), _reshape_for_kd(outputs3).detach()
        )
        cross_loss2 = kd_loss(_reshape_for_kd(outputs2), _reshape_for_kd(outputs1).detach()) + kd_loss(
            _reshape_for_kd(outputs2), _reshape_for_kd(outputs3).detach()
        )
        cross_loss3 = kd_loss(_reshape_for_kd(outputs3), _reshape_for_kd(outputs1).detach()) + kd_loss(
            _reshape_for_kd(outputs3), _reshape_for_kd(outputs2).detach()
        )

        cross_consist = (cross_loss1 + cross_loss2 + cross_loss3) / 3.0

        en_weight = args.consistency
        cross_weight = args.consistency
        en_loss_scaled = en_weight * en_loss
        cross_loss_scaled = cross_weight * cross_consist

        if epoch < 15:
            consistency_loss = torch.tensor(0.0, device=device)
        else:
            consistency_loss = en_loss_scaled + cross_loss_scaled

        loss = loss_sup + consistency_loss

        iter_num += 1
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # for logging last lr
        lr_ = optimizer.param_groups[0]["lr"]

        epoch_loss_sup += loss_sup.item()
        epoch_loss_en += en_loss_scaled.item()
        epoch_loss_cross += cross_loss_scaled.item()

        # compute dice metric from head1 predictions
        preds = outputs1.detach().cpu()
        lbls = labels.cpu()
        dice_metric.add_batch(preds, lbls[:, 0, :, :])

    dice_value = dice_metric.compute_dice()

    n_batches = max(1, len(train_loader))
    writer.add_scalar("Train/sup_loss", epoch_loss_sup / n_batches, epoch)
    writer.add_scalar("Train/en_loss", epoch_loss_en / n_batches, epoch)
    writer.add_scalar("Train/cdma_cross_loss", epoch_loss_cross / n_batches, epoch)
    writer.add_scalar("Train/avg_dice", dice_value["avg_dice"], epoch)
    writer.add_scalar("Train/std_dice", dice_value["std_dice"], epoch)
    writer.add_scalar("Train/dice_value_class_0", dice_value["class_dice"][0], epoch)
    writer.add_scalar("Train/dice_value_class_1", dice_value["class_dice"][1], epoch)

    print(
        f"[Train epoch {epoch}] sup_loss: {epoch_loss_sup / n_batches:.4f} "
        f"en_loss: {epoch_loss_en / n_batches:.4f} cdma_cross_loss: {epoch_loss_cross / n_batches:.4f} "
        f"avg_dice: {dice_value['avg_dice']:.4f} class1: {dice_value['class_dice'][1]:.4f} std: {dice_value['std_dice']:.4f}"
    )

    return epoch_loss_sup / n_batches, lr_


def validate(
    args: argparse.Namespace,
    model: torch.nn.Module,
    val_loader,
    writer: SummaryWriter,
    epoch: int,
    dice_loss: DiceLoss,
):
    """Validation epoch. Returns supervised validation loss (avg)."""
    model.eval()
    device = next(model.parameters()).device
    dice_metric = DiceMetric(num_class=args.num_class)
    kd_loss = KDLoss(T=10)

    val_epoch_loss_sup = 0.0
    val_epoch_loss_en = 0.0
    val_epoch_loss_cross = 0.0

    with torch.no_grad():
        for val_data in tqdm(val_loader, desc=f"Validate Epoch {epoch}"):
            val_images = val_data["img"].to(device)
            val_labels = val_data["label"].to(device)

            val_outputs1, val_outputs2, val_outputs3 = model(val_images)

            val_outputs1_soft = torch.softmax(val_outputs1, dim=1)
            val_outputs2_soft = torch.softmax(val_outputs2, dim=1)
            val_outputs3_soft = torch.softmax(val_outputs3, dim=1)

            val_loss_sup = (
                0.5 * dice_loss(val_outputs1_soft, val_labels)
                + 0.5 * F.cross_entropy(val_outputs1, val_labels[:, 0, :, :].long())
                + 0.5 * dice_loss(val_outputs2_soft, val_labels)
                + 0.5 * F.cross_entropy(val_outputs2, val_labels[:, 0, :, :].long())
                + 0.5 * dice_loss(val_outputs3_soft, val_labels)
                + 0.5 * F.cross_entropy(val_outputs3, val_labels[:, 0, :, :].long())
            ) / 3.0

            val_outputs_avg_soft = (val_outputs1_soft + val_outputs2_soft + val_outputs3_soft) / 3.0
            en_loss = entropy_loss(val_outputs_avg_soft, C=args.num_class)

            def _reshape_for_kd(x):
                return x.permute(0, 2, 3, 1).reshape(-1, args.num_class)

            val_cross_loss1 = kd_loss(_reshape_for_kd(val_outputs1), _reshape_for_kd(val_outputs2).detach()) + kd_loss(
                _reshape_for_kd(val_outputs1), _reshape_for_kd(val_outputs3).detach()
            )
            val_cross_loss2 = kd_loss(_reshape_for_kd(val_outputs2), _reshape_for_kd(val_outputs1).detach()) + kd_loss(
                _reshape_for_kd(val_outputs2), _reshape_for_kd(val_outputs3).detach()
            )
            val_cross_loss3 = kd_loss(_reshape_for_kd(val_outputs3), _reshape_for_kd(val_outputs1).detach()) + kd_loss(
                _reshape_for_kd(val_outputs3), _reshape_for_kd(val_outputs2).detach()
            )
            cross_consist = (val_cross_loss1 + val_cross_loss2 + val_cross_loss3) / 3.0

            val_en_loss = args.consistency * en_loss
            val_cross_loss = args.consistency * cross_consist

            if epoch < 15:
                val_consistency_loss = torch.tensor(0.0, device=device)
            else:
                val_consistency_loss = val_en_loss + val_cross_loss

            loss = val_loss_sup + val_consistency_loss

            val_epoch_loss_sup += val_loss_sup.item()
            val_epoch_loss_en += val_en_loss.item()
            val_epoch_loss_cross += val_cross_loss.item()

            preds = val_outputs1.detach().cpu()
            lbls = val_labels.cpu()
            dice_metric.add_batch(preds, lbls[:, 0, :, :])

    n_batches = max(1, len(val_loader))
    val_dice_value = dice_metric.compute_dice()

    writer.add_scalar("Val/sup_loss", val_epoch_loss_sup / n_batches, epoch)
    writer.add_scalar("Val/en_loss", val_epoch_loss_en / n_batches, epoch)
    writer.add_scalar("Val/cdma_cross_loss", val_epoch_loss_cross / n_batches, epoch)
    writer.add_scalar("Val/avg_dice", val_dice_value["class_dice"].mean(), epoch)
    writer.add_scalar("Val/std_dice", val_dice_value["std_dice"], epoch)
    writer.add_scalar("Val/dice_value_class_0", val_dice_value["class_dice"][0], epoch)
    writer.add_scalar("Val/dice_value_class_1", val_dice_value["class_dice"][1], epoch)

    print(
        f"[Val epoch {epoch}] sup_loss: {val_epoch_loss_sup / n_batches:.4f} "
        f"en_loss: {val_epoch_loss_en / n_batches:.4f} cdma_cross_loss: {val_epoch_loss_cross / n_batches:.4f} "
        f"avg_dice: {val_dice_value['class_dice'].mean():.4f} class1: {val_dice_value['class_dice'][1]:.4f} std: {val_dice_value['std_dice']:.4f}"
    )

    return val_epoch_loss_sup / n_batches


def validate_WSI(
    args: argparse.Namespace,
    model: torch.nn.Module,
    val_loader,
    overlap: float = 0.25,
    save_folder: str = None,
):
    """WSI-style validation using sliding_window_inference and optional saving."""
    model.eval()
    dice_metric = DiceMetric(num_class=args.num_class)

    with torch.no_grad():
        for val_data in tqdm(val_loader, desc="Validate WSI"):
            val_images = val_data["img"].cuda()
            val_labels = val_data["label"].cuda()

            val_outputs = sliding_window_inference(
                val_images, [args.input_size, args.input_size], args.batch_size, model, overlap=overlap, progress=True, mode="gaussian"
            )

            preds = val_outputs
            dice_metric.add_batch(preds, val_labels[:, 0, :, :])

            batch_names = val_data["img_meta_dict"]["filename_or_obj"]
            sample_name = os.path.basename(batch_names[0])
            val_numpy = preds[0].permute(0, 2, 1).cpu().numpy()
            val_pred = val_numpy.argmax(0)
            val_pred = np.array(val_pred * 255, dtype=np.uint8)

            if save_folder:
                os.makedirs(save_folder, exist_ok=True)
                out_path = os.path.join(save_folder, f"{os.path.splitext(sample_name)[0]}.png")
                Image.fromarray(val_pred).save(out_path)

    test_dice_value = dice_metric.compute_dice()
    print("WSI test dice:", test_dice_value)
    return test_dice_value


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args = parse_args()
    portion = 100

    writer = SummaryWriter(f"test/{portion}_portion")
    os.makedirs("test_results", exist_ok=True)
    logging.basicConfig(level=logging.INFO, filename=f"log/test_results_{portion}.txt")

    print("Training portion:", portion)
    setup_seed(1)

    all_data_root = f"datasets/digestpath2019/tissue-train-{portion}-patch/"
    val_data_root = f"datasets/digestpath2019/tissue-val-{portion}-patch/"

    all_data_files = get_files(all_data_root)
    np.random.shuffle(all_data_files)

    all_data_num = len(all_data_files)
    val_files = get_files(val_data_root)

    logging.info(f"training files:{all_data_num}, valid files:{len(val_files)}")
    print(f"training files:{all_data_num}, valid files:{len(val_files)}")

    train_loader = get_train_loader(args, all_data_files)
    val_loader = get_val_loader(args, val_files)

    dice_loss = DiceLoss(n_classes=args.num_class)

    max_epoch = args.max_epoch
    iter_num = 0
    print(f"max_epoch:{max_epoch}")
    logging.info(f"max_epoch:{max_epoch}")

    # training bookkeeping
    max_val_dice = 0.0
    no_improvement_count = 0
    best_epoch = 0
    early_stopping_patience = 20
    min_val_loss = float("inf")

    # set GPU
    torch.cuda.set_device(args.gpu[0])

    # model & optimizer
    model, optimizer = get_deeplab(args)
    model.to(device)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[max_epoch // 4, max_epoch // 2, max_epoch * 3 // 4]
    )

    for epoch in tqdm(range(max_epoch), desc="Epochs"):
        t0 = time.time()
        train_loss, cur_lr = train(args, model, train_loader, optimizer, iter_num, epoch, writer, dice_loss)
        t1 = time.time()

        val_loss = validate(args, model, val_loader, writer, epoch, dice_loss)
        t2 = time.time()

        scheduler.step()
        iter_num = (epoch + 1) * len(train_loader)

        print("training/validation time: {0:.2f}s/{1:.2f}s".format(t1 - t0, t2 - t1))

        if val_loss < min_val_loss:
            min_val_loss = val_loss
            best_epoch = epoch + 1
            no_improvement_count = 0
            print(f"cur_best val_loss: {min_val_loss:.6f}")
            os.makedirs("test_results", exist_ok=True)
            torch.save(model.module.state_dict(), f"test_results/cdma_{portion}_best.pth")
        else:
            no_improvement_count += 1
            if no_improvement_count >= early_stopping_patience:
                print(f"No improvement for {early_stopping_patience} epochs. Early stopping...")
                break

    writer.close()

    # -------- TEST on WSI ----------
    print("------------test-------------")
    save_folder = f"test_results_again/{portion}_cdma/"
    os.makedirs(save_folder, exist_ok=True)

    gt_path = "datasets/digestpath2019/tissue-test/labels"
    test_WSI_data_root = "datasets/digestpath2019/tissue-test/"
    test_WSI_files = get_files(test_WSI_data_root)
    val_wsi_loader = get_val_WSI_loader(test_WSI_files, args)

    model_wsi = MTNet("resnet50", num_classes=args.num_class, use_group_norm=True, train=False).cuda()
    model_wsi.eval()
    ckpt = torch.load(f"test_results/cdma_{portion}_best.pth", map_location="cpu")
    model_wsi.load_state_dict(ckpt, strict=True)

    test_dice_WSI = validate_WSI(args, model_wsi, val_wsi_loader, overlap=0.5, save_folder=save_folder)
    dice_score_my_code = calculate_dice(gt_path, save_folder)

    writer = SummaryWriter(f"test/{portion}_portion")  # reopen briefly for test scalars
    epoch = 0
    writer.add_scalar("Test/avg_dice", test_dice_WSI["class_dice"].mean(), epoch)
    writer.add_scalar("Test/std_dice", test_dice_WSI["std_dice"], epoch)
    writer.add_scalar("Test/dice_value_class_0", test_dice_WSI["class_dice"][0], epoch)
    writer.add_scalar("Test/dice_value_class_1", test_dice_WSI["class_dice"][1], epoch)
    writer.add_scalar("Test/dice_value_my_code", dice_score_my_code, epoch)
    writer.close()

    logging.info("test dice {0:.4f}".format(test_dice_WSI["class_dice"].mean()))
    print("Done.")


if __name__ == "__main__":
    main()