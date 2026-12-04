# Tox21mer-S

Protocol-conditioned **student** for Tox21 multi-assay activity: ChemBERTa + ToxPrint with FiLM fusion, Phase‑1 distillation from an assay teacher (CLS or offline bi), and Monte Carlo branch heads (mechanism / non-mechanism).

Teacher (assay backbone / CLS + DR exports):  
**[yuanyuanli66/tox21-assay-backbone](https://github.com/yuanyuanli66/tox21-assay-backbone)**

## Layout

```
Code/              # Python package (run from here)
Data/              # tables & fingerprints (see Data/README.md)
Example_script/    # example MC + LOPAC launch
Results/           # created at runtime (gitignored)
```

## Install

```bash
cd Code
pip install -r ../requirements.txt
# + CUDA torch matching your system
```

## Minimal train + LOPAC eval

1. Place `Data/combined.txt` (Release asset; see `Data/README.md`).
2. Point `BACKBONE` at a local assay-backbone extract.
3. Cache ChemBERTa offline (`HF_HOME` / `HF_HUB_OFFLINE=1`).
4. Run:

```bash
cd Example_script
BACKBONE=/path/to/assay_backbone ./run.sh
```

Default settings match the manuscript FiLM student: `--phase1-dr-teacher cls`, `--phase2-student-mode both`, IR = 0.8, MC = 300, ChemBERTa frozen / trunk trainable in Phase 2.

For an offline **bi** teacher, train/cache with `distill_stadalone.py` (teacher repo or sibling tools) and add:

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

## Citation

Please cite this repository and the assay-backbone teacher repository when using Tox21mer-S.
