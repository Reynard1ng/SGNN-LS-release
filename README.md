## Large-Scale Spectral Graph Neural Networks via Laplacian Sparsification

This repository contains the demo implementation of SGNN-LS.

[Technical report](SGNN-LS%20Technical%20Report.pdf) with revised analysis and updated small- and medium-graph results.

## Original release environment
- pytorch 1.12.1
- torch-geometric 2.1.0
- ogb 1.3.5

## Cora demo

We include only the Cora data in `data/cora/` and the original splits in `data_saved/Cora.pt`.
Run these commands from the repository root to try GPR-LS and APPNP-LS with the corrected implementation.

```bash
python training.py --dataset Cora --net LSGPR   --device 0 --lr 0.05 --prop_lr 0.05 --weight_decay 0.0005 --prop_wd 0.0005 --dropout 0.8 --alpha 0.9 --hidden 64 --K 10 --ec 1

python training.py --dataset Cora --net LSAPPNP --device 0 --lr 0.05 --prop_lr 0.05 --weight_decay 0.0005 --prop_wd 0.0005 --dropout 0.5 --alpha 0.1 --hidden 64 --K 5 --ec 1
```

For other datasets, you may download the raw data through PyG, and then execute the proposed preprocessor.py to generate the data splits.

## ogbn-papers100M

```bash
python preprocessor_large.py --root ./data
python training_large.py --root ./data --net LSGPRL   --runs 5 --hidden 128 --weight_decay 0 --prop_wd 0 --dropout 0.2 --alpha 0.9 --K 2
python training_large.py --root ./data --net LSAPPNPL --runs 5 --hidden 128 --weight_decay 0 --prop_wd 0 --dropout 0.2 --alpha 0.1 --K 2
```

## MAG-Scholar-C

Place `mag_coarse.npz` in `data/MAG-scholar/`.

```bash
python preprocessor_mag.py --root ./data
python train_mag.py --root ./data --net LSGPRL_mag   --runs 5 --weight_decay 0 --prop_wd 0 --dropout 0.5 --alpha 0.5 --K 2
python train_mag.py --root ./data --net LSAPPNPL_mag --runs 5 --weight_decay 0 --prop_wd 0 --dropout 0.5 --alpha 0.5 --K 2
```
