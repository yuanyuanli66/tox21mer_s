# Tox21mer-S

Protocol-conditioned **student** for Tox21 multi-assay activity: ChemBERTa + ToxPrint with FiLM fusion, Phase‑1 distillation from an assay teacher (CLS or offline bi), and Monte Carlo branch heads (mechanism / non-mechanism).

Teacher (assay backbone / CLS + DR exports):  
**[yuanyuanli66/tox21-assay-backbone](https://github.com/yuanyuanli66/tox21-assay-backbone)**

> **Status:** code accompanying a manuscript in preparation. A clean clone does not yet run end to end; see [What you need to supply](#what-you-need-to-supply).

## Layout

```
Code/              # Python source (run from here)
Data/              # LOPAC tables (see Data/README.md)
Example_script/    # example MC + LOPAC launch
Results/           # created at runtime (gitignored)
```

| File in `Code/` | Contents (by name and imports) |
|---|---|
| `mc_ensemble_branch_meanpoolStudent_claude.py` | Entry point: Monte Carlo branch training and external evaluation |
| `tox21_mc_protocol_runtime.py` | Data loading, teachers and training runtime |
| `model.py` | Assay backbone (teacher) model |
| `config.py` | Paths and settings |
| `toxprint.py`, `branch_fingerprints.py` | ToxPrint and fingerprint features |
| `hf_cache.py` | ChemBERTa cache handling |
| `destroy_chemberta.py`, `shuffle_dr_tokens.py` | Negative controls |

## What you need to supply

| Item | Where it goes | How to get it |
|---|---|---|
| `combined.txt` | `Data/` | Teacher repo ships `Data/combined.txt.gz` (Git LFS); confirm it is the same table used here |
| ToxPrint caches (`tox21_toxprint.npz`, `LOPAC_smiles_toxprint.npz`) | `Data/` | Not yet in this repo |
| `assay_cls_agg_full.pkl` and `PKLs/splits.pk` | assay-backbone directory | Generate with the teacher's training command (below) |
| ChemBERTa `DeepChem/ChemBERTa-77M-MLM` | Hugging Face cache | See `Data/README.md` |

The teacher repo bundles a compact `.npz` of CLS embeddings, but this code loads the teacher with `pickle` from `assay_cls_agg_full.pkl`, which is not bundled there. To generate it, from the teacher repo:

```bash
gunzip -k Data/combined.txt.gz
cd Code
python model.py -o /path/to/result --data-path ../Data/combined.txt --use-cc2 strict
# then use BACKBONE=/path/to/result/assay_backbone
```

## Install

```bash
cd Code
pip install -r ../requirements.txt
# + CUDA torch matching your system
```

## Minimal train + LOPAC eval

1. Add the items listed in [What you need to supply](#what-you-need-to-supply).
2. Point `BACKBONE` at your assay-backbone directory.
3. Cache ChemBERTa offline (`HF_HOME` / `HF_HUB_OFFLINE=1`).
4. Run:

```bash
cd Example_script
BACKBONE=/path/to/assay_backbone ./run.sh
```

The script runs in the background on GPU 0 and logs to `Results/lopac_film_cls_mc300/run.log`. Set `CUDA_VISIBLE_DEVICES`, `N_MC` or `OUT` to change this.

Default settings match the manuscript FiLM student: `--phase1-dr-teacher cls`, `--phase2-student-mode both`, IR = 0.8, MC = 300, ChemBERTa frozen / trunk trainable in Phase 2.

For an offline **bi** teacher, you need a cache produced by `distill_stadalone.py`, which is not included in this repo or the teacher repo. Then add:

```bash
--phase1-dr-teacher bi \
--bi-teacher-cache /path/to/bi_teacher_embedding_cache.pkl
```

## Env overrides

| Variable | Default |
|----------|---------|
| `TOX21MER_S_DATA` | `../Data` |
| `TOX21MER_S_RESULTS` | `../Results` |
| `HF_HOME` / `HUGGINGFACE_HUB_CACHE` | local ChemBERTa cache |

## Ablation utilities (off by default)

`destroy_chemberta.py` and `shuffle_dr_tokens.py` support negative-control flags (`USE_RANDOM_CHEMBERTA`, `USE_SHUFFLE_DR_PROTOCOL`). They are **not** used in the manuscript protocol but are required as import stubs for the current runtime.

The protocol-union option (`BRANCH_UNION_PROTOCOLS`) imports `build_protocol_union_pool.py`, which is not included.

## License

Not yet chosen; see `LICENSE`.

## Citation

Please cite this repository and the assay-backbone teacher repository when using Tox21mer-S.
