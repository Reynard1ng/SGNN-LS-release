## Large-Scale Spectral Graph Neural Networks via Laplacian Sparsification

This repository contains the demo implementation of SGNN-LS.

**Update.** We have revised the theoretical analysis in the [technical report](SGNN-LS%20Technical%20Report.pdf) and corrected the small-graph implementation. The report still shows the original experimental results. We are rerunning the experiments and will update this repository with verified results and reproduction scripts as they become available.

## Original release environment
- pytorch 1.12.1
- torch-geometric 2.1.0
- ogb 1.3.5

## Cora demo

We include only the Cora data in `data/cora/` and the original splits in `data_saved/Cora.pt`.
Run these commands from the repository root to try GPR-LS and APPNP-LS with the corrected implementation. Scores may differ from the original report.

```bash
python training.py --dataset Cora --net LSGPR   --device 0 --lr 0.05 --prop_lr 0.05 --weight_decay 0.0005 --prop_wd 0.0005 --dropout 0.8 --alpha 0.9 --hidden 64 --K 10 --ec 3

python training.py --dataset Cora --net LSAPPNP --device 0 --lr 0.05 --prop_lr 0.05 --weight_decay 0.0005 --prop_wd 0.0005 --dropout 0.5 --alpha 0.1 --hidden 64 --K 5 --ec 10
```

For other datasets, you may download the raw data through PyG, and then execute the proposed preprocessor.py to generate the data splits.
For papers100M, you may execute the proposed preprocessor_large.py to convert the dataset into SparseTensor format.
These processes are just for convenience, which can be integrated into our main program without any extra computational burden.



