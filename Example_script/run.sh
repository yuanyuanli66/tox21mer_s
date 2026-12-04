#!/usr/bin/env bash
# Tox21mer-S: FiLM ChemBERTa+ToxPrint student, Phase-1 CLS distill, LOPAC external eval.
# Usage:
#   BACKBONE=/path/to/assay_backbone ./run.sh
# Optional: OUT, N_MC, CUDA_VISIBLE_DEVICES, TOX21MER_S_DATA, HF_HOME

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CODE="${CODE:-${ROOT}/Code}"
DATA="${TOX21MER_S_DATA:-${ROOT}/Data}"
OUT="${OUT:-${ROOT}/Results/lopac_film_cls_mc300}"
BACKBONE="${BACKBONE:?Set BACKBONE to assay-backbone dir (PKLs/ + embeddings/assay_cls_agg_full.pkl)}"

export TOX21MER_S_DATA="${DATA}"
export TOX21MER_S_RESULTS="${TOX21MER_S_RESULTS:-${ROOT}/Results}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"

if [[ ! -f "${DATA}/combined.txt" ]]; then
  echo "Missing ${DATA}/combined.txt — see Data/README.md" >&2
  exit 1
fi
if [[ ! -f "${BACKBONE}/embeddings/assay_cls_agg_full.pkl" ]]; then
  echo "Missing assay CLS PKL under ${BACKBONE}/embeddings/" >&2
  exit 1
fi

ulimit -n 4096 || true
mkdir -p "${OUT}"
cd "${CODE}"

N_MC="${N_MC:-300}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" nohup python mc_ensemble_branch_meanpoolStudent_claude.py \
  --evaluate-external-chemical \
  --set "EXTERNAL_DATA_PATH=${DATA}/tox21_lopac_2016_smiles_external.csv" \
  --set "EXTERNAL_TOXPRINT_FEATURES_PATH=${DATA}/LOPAC_smiles_toxprint.npz" \
  --set "EXTERNAL_LABELS_DIR=${DATA}" \
  --set EXTERNAL_CHEMISTRY_FILTER=False \
  --set "BRANCH_TOXPRINT_FEATURES_PATH=${DATA}/tox21_toxprint.npz" \
  --phase1-distill-on \
  --phase1-dr-teacher cls --mse-alpha 0.1 \
  --set MAX_EPOCHS_DISTILL=30 \
  --phase2-student-mode both \
  --phase1-cls-fusion film --branch-feature-fusion film \
  --no-branch-curve-distill \
  --cc2-use strict \
  --assay-backbone-dir "${BACKBONE}" \
  --set "ASSAY_CLS_PATH=${BACKBONE}/embeddings/assay_cls_agg_full.pkl" \
  --assay-embeddings-dir "${BACKBONE}/embeddings" \
  --output-dir "${OUT}" \
  --set ALLOW_CC2_MAGNITUDE_5_IN_MECH_AGG=True \
  --set CHEMBERTA_EMBEDDING_CACHE=mean \
  --set SEED=42 \
  --set "N_MC_ITERATIONS=${N_MC}" \
  --set INACTIVE_RATIO=0.8 \
  --set DETERMINISTIC_CUDA=False \
  --set BATCH_SIZE=4096 \
  --set EXTERNAL_BATCH_SIZE=4096 \
  --set BATCH_SIZE_OUTCOME=2048 \
  --set NUM_WORKERS=8 \
  --set BRANCH_DATALOADER_NUM_WORKERS=8 \
  --set BRANCH_EVAL_NUM_WORKERS=0 \
  --set BRANCH_SAVE_CHECKPOINTS=False \
  --set BRANCH_AC50=none \
  --set WRITE_BRANCH_DIAGNOSTICS_TXT=False \
  --set BRANCH_ITER_TEXT_REPORT_EVERY=50 \
  --set BRANCH_WRITE_TEST_PREDICTION_CSVS=True \
  --set BRANCH_PHASE2_FREEZE_CHEMBERTA=True \
  --set BRANCH_PHASE2_FREEZE_SHARED_TRUNK=False \
  --branch-phase2-early-stop-metric loss \
  --set BRANCH_TRAIN_LOSS_BRANCHES="both" \
  --set MC_SPLIT_TRAIN_FRAC=0.7 \
  --set MC_SPLIT_VAL_FRAC=0.15 \
  --set MAX_EPOCHS_OUTCOME=20 \
  --set PATIENCE=6 \
  > "${OUT}/run.log" 2>&1 &

echo "Started pid $! — monitor: tail -f ${OUT}/run.log"
