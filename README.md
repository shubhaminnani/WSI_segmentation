# Whole Slide Image Segmentation

Implementation of Whole Slide Image Segmentation at patch level as well as slide level. 
---

## Overall Framework

Our framework consists of:

- Three parallel branches, each based on a different attention mechanism  
- Two complementary loss functions for optimization  


## Data Acquisition

The DigestPath 2019 dataset can be downloaded from:

https://digestpath2019.grand-challenge.org/

---

## Usage

### 1. Dataset Preparation

First, split the dataset into train, validation, and test sets.  
Then crop the WSIs (Whole Slide Images) into patches for computational feasibility.

```bash
python utils/move_file.py
python slide_window.py
```

### 2. Training

After dataset preparation, simply run:

```bash
sh run.sh
```

---

## Expected Dataset Structure

After splitting and cropping, the dataset directory should look like this:

```
datasets/digestpath2019/
├── tissue-train/
├── tissue-train-100-patch/
├── tissue-val/
├── tissue-val-100-patch/
└── tissue-test/
```

Data lists can be found in:

```
data/digestpath/
```

---

## Acknowledgement

We sincerely thank the authors of the following open-source project:

https://github.com/HiLab-git/CDMA