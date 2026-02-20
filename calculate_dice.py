import os
import numpy as np
from PIL import Image
from tqdm import tqdm

def dice_score(gt, pred):
    intersection = np.sum(np.logical_and(gt, pred))
    union = np.sum(np.logical_or(gt, pred))
    dice = (2.0 * intersection) / (union + intersection)
    return dice

def read_images(image_paths):
    images = []
    for path in image_paths:
        with Image.open(path) as img:
            img_arr = np.array(img)
            #print(img_arr.shape)
            # Convert to binary mask (0 and 1 values)
            img_binary = np.where(img_arr > 0, 1, 0)
            images.append(img_binary)
    return images

def average_dice_score(gt_paths, pred_paths):
    gt_images = read_images(gt_paths)
    pred_images = read_images(pred_paths)

    total_dice_score = 0.0
    num_pairs = len(gt_images)

    for gt, pred in tqdm(zip(gt_images, pred_images)):
        dice = dice_score(gt, pred)
        total_dice_score += dice

    average_dice = total_dice_score / num_pairs
    return average_dice

def calculate_dice(gt_directory, pred_directory):
    # Get list of file names in each directory
    gt_files = sorted(os.listdir(gt_directory))
    pred_files = sorted(os.listdir(pred_directory))
    gt_paths = sorted([os.path.join(gt_directory, filename) for filename in gt_files])
    pred_paths = sorted([os.path.join(pred_directory, filename) for filename in pred_files])
    average_dice = average_dice_score(gt_paths, pred_paths)
    return average_dice

