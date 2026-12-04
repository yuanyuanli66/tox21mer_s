# Data

| File | Role | In git? |
|------|------|---------|
| `tox21_toxprint.npz` | Tox21 / train ToxPrint (729-d) | yes (small) |
| `LOPAC_smiles_toxprint.npz` | External LOPAC ToxPrint cache | yes (small) |
| `tox21_lopac_2016_smiles_external.csv` | LOPAC SMILES for external scoring | yes |
| `lopac_predictions_*_branch_thresholded.xlsx` | LOPAC ground truth labels | yes |
| `combined.txt` | Tox21 replicate-level QC table (~1.3 GB) | **no** — Release asset |

## `combined.txt`

Download from the project Release (or your institutional copy) and place here as `Data/combined.txt`.  
Training will fail without it (`ProtocolConfig.COMBINED_DATA_PATH`).

Override the data root with:

```bash
export TOX21MER_S_DATA=/path/to/Data
```

## Assay backbone (teacher)

Not stored in this repo. Obtain from
[tox21-assay-backbone](https://github.com/yuanyuanli66/tox21-assay-backbone)
and pass `--assay-backbone-dir` (needs `PKLs/splits.pk` and `embeddings/assay_cls_agg_full.pkl`).

## ChemBERTa

Download once into a local Hugging Face cache (offline thereafter), e.g.:

```bash
export HF_HOME=/path/to/hf_cache
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
huggingface-cli download DeepChem/ChemBERTa-77M-MLM
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
```
