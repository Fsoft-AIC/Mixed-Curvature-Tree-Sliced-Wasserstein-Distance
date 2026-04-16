# Code for Mixed-Curvature Tree-Sliced Wasserstein Distance (ICLR 2026)

[![CC BY-NC-SA 4.0](https://img.shields.io/badge/license-CC--BY--NC--SA--4.0-lightgrey)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
[![Conference](https://img.shields.io/badge/ICLR-2026-blue)](https://iclr.cc/Conferences/2026)
[![Paper](https://img.shields.io/badge/Paper-OpenReview-red)](https://openreview.net/pdf?id=e439wJl5sT)

General requirements:
- python 3.10
- pytorch 2.8.0 with cuda 12.6
- matplotlib
- numpy
- scikit-learn
- tqdm
- POT

## Gradient Flow task

Run:
```
python main_mcs.py --device cuda --loss_type MCSTSW --ncomp 3 --dcomp 2 --K "0,1,-1" --npoints 2400 --sigma 0.01 --steps 10000 --lr 5e1 --ntrees 360 --nlines 5 --delta 2.0 --p 1 --out_dir ./out --seed 1 --snapshot_every 200 --eval
```

## Variational Auto Encoder task
Run:
```
python main.py --loss2 mcstsw
```

## Citation
If you find this code useful in your research, please cite us as:

```
@inproceedings{pham2026mctsw,
    title={Mixed-Curvature Tree-Sliced Wasserstein Distance},
    author={Duy-Tung Pham and Viet-Hoang Tran and Thieu Vo and Tan Minh Nguyen},
    booktitle={The Fourteenth International Conference on Learning Representations (ICLR)},
    year={2026},
}
```
