#!/usr/bin/env bash
# NetraOCR pipeline end to end, from the project root (same purpose and outputs as the Kaggle notebook):
#   baseline (published) · netra_ft_gold · netra_ft_all → ONNX export → CPU predictions → KHCWER → table.
#
#   bash models/netra/run_all.sh                  # CPU, ~1-1.5 h if ft_all still has to train
#   nohup caffeinate -is bash models/netra/run_all.sh > runs/run_all.log 2>&1 &    # Mac: stay awake, survive closing Terminal
#
# Safe to re-run: a finished training run (train.log says "Done in") is reused, an interrupted one resumes
# from last.pth, exports and predictions are redone only when missing or older than the checkpoint.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}                    # inference + evaluation (netra-ocr / ONNX Runtime, pandas)
NT=${NT:-.venv-netra-train/bin/netra-train}   # training + export (third_party/Netra-OCR/training, PyTorch)
DEV=${DEVICE:-cpu}                            # cpu or cuda (Netra's trainer has no Apple-GPU / mps support)
INIT=${INIT:-published}
GOLD_EPOCHS=${GOLD_EPOCHS:-20} GOLD_PATIENCE=${GOLD_PATIENCE:-5}
ALL_EPOCHS=${ALL_EPOCHS:-10}   ALL_PATIENCE=${ALL_PATIENCE:-3}
SPLITS="val test"
log() { echo "$(date +%H:%M:%S) $*"; }

# 0. tools: shared evaluator (KHCWER, pinned) + metric / table dependencies
bash evaluation/setup_khcwer.sh
$PY -m pip install -q khmercut levenshtein tabulate matplotlib tqdm

# 1. data: shared splits (data/manifests) and Netra's format (data/netra)
$PY data/prepare.py
$PY models/netra/make_manifests.py

score() {  # $1 = model name, $2 = bundle ('' = published); predict where missing/outdated, then score
  local m=$1 bundle=$2
  for s in $SPLITS; do
    local out=results/predictions/${m}_$s.csv
    if [[ ! -f $out || ( -n $bundle && $bundle/encoder.onnx -nt $out ) ]]; then
      log "predict $m $s"
      $PY -m models.netra.predict --split $s ${bundle:+--bundle $bundle} --out $out
    fi
    $PY -m evaluation.evaluate --pred $out --split $s --name $m | tail -1
  done
}

train() {  # $1 = run name, $2 = Netra manifest, $3 = epochs, $4 = patience
  local r=runs/$1
  if [[ -f $r/best.pth && -f $r/train.log ]] && grep -q "Done in" $r/train.log; then
    log "$1: training already finished — reusing $r/best.pth"; return
  fi
  local start=(--init "$INIT")
  [[ -f $r/last.pth ]] && start=(--resume "$r/last.pth") && log "$1: resuming from $r/last.pth"
  log "$1: training on $2 ($DEV)"
  $NT train "${start[@]}" --data data/netra/$2.csv --val-data data/netra/val.csv --out-dir $r \
     --epochs $3 --patience $4 --lr 1e-4 --min-lr 1e-6 --warmup-epochs 1 --batch-size 32 \
     --device $DEV --num-workers 0
}

export_bundle() {  # $1 = run name → weights/<run>/recognition
  local w=weights/$1/recognition
  [[ -f runs/$1/best.pth ]] || { echo "ERROR: runs/$1/best.pth missing — training did not save a checkpoint"; exit 1; }
  if [[ ! -f $w/encoder.onnx || runs/$1/best.pth -nt $w/encoder.onnx ]]; then
    log "$1: exporting best.pth → $w"
    rm -rf "$w"
    $NT export --model runs/$1/best.pth --out "$w" --name "$1-recognition"
  fi
}

# 2. baseline: published model, no training
log "== netra_zeroshot =="
score netra_zeroshot ""

# 3. fine-tunes (same architecture and recipe; only the data differs)
log "== netra_ft_gold =="
train netra_ft_gold train_gold $GOLD_EPOCHS $GOLD_PATIENCE
export_bundle netra_ft_gold
score netra_ft_gold weights/netra_ft_gold/recognition

log "== netra_ft_all =="
train netra_ft_all train $ALL_EPOCHS $ALL_PATIENCE
export_bundle netra_ft_all
score netra_ft_all weights/netra_ft_all/recognition

# 4. comparison table + learning curves
$PY -m evaluation.make_table
log "done: results/netra_results.md, results/learning_curves.png"
