# GBFN

GBFN is a Gated Bimodal Fusion Network for continuous cancer drug sensitivity prediction. It combines SMI-TED drug embeddings with BulkFormer cell-line embeddings and predicts IC50 for aligned drug-cell pairs.

## Repository Contents

```text
GBFN_github/
  configs/gbfn_full.yaml          # model, data, split, and training hyperparameters
  evaluate.py                     # evaluate a trained checkpoint
  requirements.txt                # Python dependencies
  src/gbfn/model.py               # GBFN model code
  src/gbfn/data.py                # data loading and split utilities
  train.py                        # training script
```


## Dataset Summary

After alignment between the IC50 response matrix, SMI-TED drug embeddings, and BulkFormer cell-line embeddings, the dataset contains:

| Item | Value |
|---|---:|
| Drugs | 235 |
| Cell lines | 585 |
| Valid drug-cell pairs | 137,475 |
| Train pairs | 109,980 |
| Validation pairs | 13,747 |
| Test pairs | 13,748 |
| Split seed | 42 |

## Install

```bash
pip install -r requirements.txt
```

## Data

Put the required files under `/data/`:

```text
/data/drug_embeddings.pkl
/data/cell_line_embeddings.pkl
/data/IC50_CCLE_imputed.csv
```


## Train

```bash
python train.py --config configs/gbfn_full.yaml
```

By default, outputs are written to `/outputs/gbfn/`:

```text
/outputs/gbfn/gbfn_best.pt
/outputs/gbfn/test_predictions.csv
/outputs/gbfn/summary.json
/outputs/gbfn/splits/train_indices.csv
/outputs/gbfn/splits/val_indices.csv
/outputs/gbfn/splits/test_indices.csv
```

## Evaluate

```bash
python evaluate.py \
  --config configs/gbfn_full.yaml \
  --checkpoint /outputs/gbfn/gbfn_best.pt \
  --split-dir splits
```
