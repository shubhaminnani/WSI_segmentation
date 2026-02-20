#!/bin/bash
python train_CDMA_tb.py --gpu 0 --input_size 256 --overlap 0.25 --batch_size 128 --labeled_bs 128

python test_CDMA.py --gpu 0 --input_size 256 --overlap 0.25 --batch_size 128 --labeled_bs 128