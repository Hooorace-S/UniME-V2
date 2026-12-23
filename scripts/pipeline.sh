#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET=
MODEL=
DRY_RUN="${DRY_RUN:-0}"
tta_flag=--tta

usage() {
  cat <<'HELP'
Usage: scripts/pipeline.sh --dataset DATASET --model MODEL [--no-tta] [--dry-run]

Datasets: BraTS-2023-GLI, BraTS-2024-GLI, BraTS-2024-GoAT, BraTS-2025-GLI, BraTS-2025-MET
Models:   UniMEV2Small, UniMEV2Base, UniMEV2Medium, UniMEV2Large

Runs pretraining, fine-tuning, and evaluation of validation-ranked checkpoints and the distinct final epoch.
Inputs default to prepared/<dataset>. Use FT_REGION_SUPERVISION=1 to train with region targets.
FT_AUGMENTATION selects basic or extensive (CUDA) for fine-tuning. Omit it to inherit the saved mode on resume.
Pretraining uses pretrain.txt by default. Set PT_USE_UNLABELED=1 to use pretrain_ext.txt.
Final evaluation uses eight-view TTA by default. Use --no-tta for single-view testing.
Use --dry-run to print commands. See README.md for a pipeline example and docs/datasets/ for data preparation.
HELP
}

while (( $# )); do
  case "$1" in
    --dataset|--model)
      if (( $# < 2 )) || [[ "$2" == -* ]]; then
        printf '%s requires a value. See --help.\n' "$1" >&2
        exit 2
      fi
      if [[ "$1" == --dataset ]]; then DATASET="$2"; else MODEL="$2"; fi
      shift 2
      ;;
    --no-tta) tta_flag=--no-tta; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --help|-h) usage; exit 0 ;;
    *) printf 'Unknown argument: %s. See --help.\n' "$1" >&2; exit 2 ;;
  esac
done

case "$DATASET" in
  BraTS-2023-GLI|BraTS-2024-GLI|BraTS-2024-GoAT|BraTS-2025-GLI|BraTS-2025-MET) ;;
  *) printf 'Select a supported --dataset. Got %s. See --help.\n' "${DATASET:-<missing>}" >&2; exit 2 ;;
esac
case "$MODEL" in
  UniMEV2Small|UniMEV2Base|UniMEV2Medium) default_window_batch=8 ;;
  UniMEV2Large) default_window_batch=4 ;;
  *) printf 'Select a supported --model. Got %s. See --help.\n' "${MODEL:-<missing>}" >&2; exit 2 ;;
esac

PYTHON="${PYTHON:-python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-${GPU:-0}}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-42}"
data_parent="$REPO_ROOT/prepared"
DATA_ROOT="${DATA_ROOT:-$data_parent/$DATASET}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/runs}"
RUN_ID="${RUN_ID:-seed${SEED}}"
RUN_DIR="${RUN_DIR:-${OUTPUT_ROOT}/${MODEL}/${DATASET}/${RUN_ID}}"
PRETRAIN_DIR="${PRETRAIN_DIR:-${RUN_DIR}/pretrain}"
FINETUNE_DIR="${FINETUNE_DIR:-${RUN_DIR}/finetune}"
EVALUATION_DIR="${EVALUATION_DIR:-${RUN_DIR}/evaluation}"
RUN_PRETRAIN="${RUN_PRETRAIN:-1}"
RUN_FINETUNE="${RUN_FINETUNE:-1}"
RUN_EVALUATION="${RUN_EVALUATION:-1}"
EVALUATE_FINAL="${EVALUATE_FINAL:-1}"
FROM_SCRATCH="${FROM_SCRATCH:-0}"
PT_COMPILE="${PT_COMPILE:-${COMPILE:-1}}"
FT_COMPILE="${FT_COMPILE:-${COMPILE:-1}}"
EVAL_COMPILE="${EVAL_COMPILE:-${COMPILE:-1}}"
PT_EMA="${PT_EMA:-${EMA:-1}}"
FT_EMA="${FT_EMA:-${EMA:-1}}"
PT_USE_UNLABELED="${PT_USE_UNLABELED:-0}"
FT_REGION_SUPERVISION="${FT_REGION_SUPERVISION:-0}"
FT_TOP_K="${FT_TOP_K:-3}"
CROP_SIZE="${CROP_SIZE:-96}"
EVAL_PRECISION="${EVAL_PRECISION:-fp16}"
VAL_WINDOW_BATCH_SIZE="${VAL_WINDOW_BATCH_SIZE:-${WINDOW_BATCH_SIZE:-$default_window_batch}}"
EVAL_WINDOW_BATCH_SIZE="${EVAL_WINDOW_BATCH_SIZE:-${WINDOW_BATCH_SIZE:-$default_window_batch}}"
OVERLAP="${OVERLAP:-0.5}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-sdpa}"

# Set the default pretraining worker lifetime.
pt_persistent=1
case "$DATASET/$MODEL" in
  BraTS-2023-GLI/UniMEV2Small|BraTS-2024-GLI/UniMEV2Small|BraTS-2024-GLI/UniMEV2Base|BraTS-2024-GLI/UniMEV2Large|\
  BraTS-2024-GoAT/UniMEV2Base|BraTS-2024-GoAT/UniMEV2Large|BraTS-2025-GLI/UniMEV2Medium) pt_persistent=0 ;;
esac
PT_PERSISTENT_WORKERS="${PT_PERSISTENT_WORKERS:-${PERSISTENT_WORKERS:-$pt_persistent}}"
FT_PERSISTENT_WORKERS="${FT_PERSISTENT_WORKERS:-${PERSISTENT_WORKERS:-1}}"

for setting in DRY_RUN RUN_PRETRAIN RUN_FINETUNE RUN_EVALUATION EVALUATE_FINAL FROM_SCRATCH \
  PT_COMPILE FT_COMPILE EVAL_COMPILE PT_EMA FT_EMA PT_USE_UNLABELED PT_PERSISTENT_WORKERS FT_PERSISTENT_WORKERS \
  FT_REGION_SUPERVISION; do
  if [[ "${!setting}" != 0 && "${!setting}" != 1 ]]; then
    printf '%s must be 0 or 1; got %s.\n' "$setting" "${!setting}" >&2
    exit 2
  fi
done
if [[ ! "$FT_TOP_K" =~ ^[1-9][0-9]*$ ]]; then
  printf 'FT_TOP_K must be a positive integer; got %s.\n' "$FT_TOP_K" >&2
  exit 2
fi
if [[ "$RUN_FINETUNE" == 1 && -v FT_AUGMENTATION ]]; then
  if [[ "$FT_AUGMENTATION" != basic && "$FT_AUGMENTATION" != extensive ]]; then
    printf 'FT_AUGMENTATION must be basic or extensive. Got %s.\n' "$FT_AUGMENTATION" >&2
    exit 2
  fi
  if [[ "$FT_AUGMENTATION" == extensive && "$DEVICE" == cpu ]]; then
    printf 'FT_AUGMENTATION=extensive requires CUDA.\n' >&2
    exit 2
  fi
fi

boolean_flag() {
  if [[ "$2" == 1 ]]; then printf -- '--%s' "$1"; else printf -- '--no-%s' "$1"; fi
}

run_command() {
  printf '+ '
  printf '%q ' "$@"
  printf '\n'
  if [[ "$DRY_RUN" == 0 ]]; then
    "$@"
  fi
}

# Resolve relative paths from the repository, independent of the caller's working directory.
cd -- "$REPO_ROOT"

if [[ "$RUN_EVALUATION" == 1 ]]; then
  evaluation_split=(--split test)
  if [[ "$DATASET" == BraTS-2024-GoAT ]]; then
    EVALUATION_DATA_ROOT="${EVALUATION_DATA_ROOT:-$data_parent}"
    if [[ -n "${TEST_LIST:-}" ]]; then
      printf 'The full GoAT plan uses test.txt. For custom training exclusions set RUN_EVALUATION=0.\n' >&2
      exit 2
    fi
    UCSF_DATA_ROOT="${UCSF_DATA_ROOT:-${EVALUATION_DATA_ROOT}/UCSF-PDGM}"
    SSA_DATA_ROOT="${SSA_DATA_ROOT:-${EVALUATION_DATA_ROOT}/BraTS-2023-SSA}"
    evaluation_split+=(--evaluation-plan goat --evaluation-data-root "$EVALUATION_DATA_ROOT"
      --ucsf-data-root "$UCSF_DATA_ROOT" --ssa-data-root "$SSA_DATA_ROOT")
    if [[ "$DRY_RUN" == 0 ]]; then
      for membership_path in "$DATA_ROOT"/test{,_gli,_men,_met}.txt \
        "$UCSF_DATA_ROOT/zero_shot_test.txt" "$SSA_DATA_ROOT/zero_shot_test.txt"; do
        if [[ ! -f "$membership_path" || ! -s "$membership_path" ]]; then
          printf 'Full GoAT evaluation requires a nonempty membership file: %s\n' "$membership_path" >&2
          exit 2
        fi
      done
    fi
  elif [[ -n "${TEST_LIST:-}" ]]; then
    evaluation_split+=(--split-list "$TEST_LIST")
  fi
fi

# Set the worker count and prefetch depth for each stage.
pt_workers=8 pt_prefetch=3 pt_val_workers=8 pt_val_prefetch=3
ft_workers=8 ft_prefetch=3
case "$DATASET/$MODEL" in
  BraTS-2025-MET/*) pt_workers=4 pt_prefetch=2 pt_val_workers=2 pt_val_prefetch=1 ;;
  */UniMEV2Medium|BraTS-2025-GLI/UniMEV2Small|BraTS-2025-GLI/UniMEV2Large)
    pt_prefetch=1 pt_val_prefetch=1 ;;
esac
if [[ "$DATASET/$MODEL" == BraTS-2023-GLI/UniMEV2Small ]]; then
  ft_workers=4 ft_prefetch=1
fi

model_data=(--model "$MODEL" --dataset "$DATASET" --data-root "$DATA_ROOT")
training=(
  "${model_data[@]}" --device "$DEVICE" --seed "$SEED" --crop-size "$CROP_SIZE"
  --min-lr "${MIN_LR:-1e-6}" --warmup-lr "${WARMUP_LR:-1e-5}" --warmup-ratio "${WARMUP_RATIO:-0.05}"
  --weight-decay "${WEIGHT_DECAY:-1e-4}" --grad-clip "${GRAD_CLIP:-1.0}"
  --ema-decay "${EMA_DECAY:-0.999}" --log-every "${LOG_EVERY:-5}"
  --mse-weight "${MSE_WEIGHT:-1.0}" --l1-weight "${L1_WEIGHT:-0.0}"
)
[[ -n "${TRAIN_LIST:-}" ]] && training+=(--train-list "$TRAIN_LIST")
[[ -n "${VAL_LIST:-}" ]] && training+=(--val-list "$VAL_LIST")
# A test subset selects reports only. Never shrink the held-out pool while training.
if [[ "$RUN_EVALUATION" == 0 && -n "${TEST_LIST:-}" ]]; then
  training+=(--test-list "$TEST_LIST")
fi

if [[ "$RUN_PRETRAIN" == 1 ]]; then
  pretrain_command=(
    "$PYTHON" "$REPO_ROOT/pretrain.py" "${training[@]}" --output-dir "$PRETRAIN_DIR"
    --epochs "${PT_EPOCHS:-600}" --steps-per-epoch "${PT_STEPS_PER_EPOCH:-500}"
    --batch-size "${PT_BATCH_SIZE:-8}" --accumulation-steps "${PT_ACCUMULATION_STEPS:-1}"
    --precision "${PT_PRECISION:-fp16}" --learning-rate "${PT_LEARNING_RATE:-5e-4}"
    --workers "${PT_WORKERS:-${WORKERS:-$pt_workers}}" --prefetch-factor "${PT_PREFETCH_FACTOR:-${PREFETCH_FACTOR:-$pt_prefetch}}"
    --val-num-workers "${PT_VAL_WORKERS:-${WORKERS:-$pt_val_workers}}"
    --val-prefetch-factor "${PT_VAL_PREFETCH_FACTOR:-${PREFETCH_FACTOR:-$pt_val_prefetch}}"
    --max-masked-modalities "${PT_MAX_MASKED_MODALITIES:-1}" --patch-mask-ratio "${PT_PATCH_MASK_RATIO:-0.75}"
    --val-start "${PT_VAL_START:-500}" --val-every "${PT_VAL_EVERY:-1}" --val-batch-size "${PT_VAL_BATCH_SIZE:-2}"
    "$(boolean_flag compile "$PT_COMPILE")" "$(boolean_flag ema "$PT_EMA")"
    "$(boolean_flag use-unlabeled "$PT_USE_UNLABELED")" "$(boolean_flag persistent-workers "$PT_PERSISTENT_WORKERS")"
  )
  if [[ -n "${PRETRAIN_RESUME:-}" ]]; then
    pretrain_command+=(--resume "$PRETRAIN_RESUME")
  fi
  run_command "${pretrain_command[@]}"
fi

if [[ "$RUN_FINETUNE" == 1 ]]; then
  finetune_command=(
    "$PYTHON" "$REPO_ROOT/finetune.py" "${training[@]}" --output-dir "$FINETUNE_DIR"
    --epochs "${FT_EPOCHS:-600}" --steps-per-epoch "${FT_STEPS_PER_EPOCH:-250}"
    --batch-size "${FT_BATCH_SIZE:-4}" --precision "${FT_PRECISION:-bf16}"
    --workers "${FT_WORKERS:-${WORKERS:-$ft_workers}}" --prefetch-factor "${FT_PREFETCH_FACTOR:-${PREFETCH_FACTOR:-$ft_prefetch}}"
    --val-num-workers "${FT_VAL_WORKERS:-${WORKERS:-$ft_workers}}"
    --val-prefetch-factor "${FT_VAL_PREFETCH_FACTOR:-${PREFETCH_FACTOR:-$ft_prefetch}}"
    --learning-rate "${FT_LEARNING_RATE:-3e-4}"
    --fusion-weight "${FUSION_WEIGHT:-1.0}" --deep-weight "${DEEP_WEIGHT:-1.0}"
    --auxiliary-weight "${AUXILIARY_WEIGHT:-1.0}" --reconstruction-weight "${RECONSTRUCTION_WEIGHT:-1.0}"
    --classification-weight "${CLASSIFICATION_WEIGHT:-1.0}"
    --val-start "${FT_VAL_START:-460}" --val-every "${FT_VAL_EVERY:-20}" --top-k "$FT_TOP_K"
    --val-precision "${VAL_PRECISION:-bf16}" --val-window-batch-size "$VAL_WINDOW_BATCH_SIZE"
    --eval-precision "$EVAL_PRECISION" --eval-window-batch-size "$EVAL_WINDOW_BATCH_SIZE"
    --attention-backend "$ATTENTION_BACKEND" --overlap "$OVERLAP" --no-test
    "$(boolean_flag compile "$FT_COMPILE")" "$(boolean_flag ema "$FT_EMA")"
    "$(boolean_flag persistent-workers "$FT_PERSISTENT_WORKERS")"
    "$(boolean_flag region-supervision "$FT_REGION_SUPERVISION")"
  )
  if [[ -v FT_AUGMENTATION ]]; then
    finetune_command+=(--augmentation "$FT_AUGMENTATION")
  fi
  if [[ -n "${FINETUNE_RESUME:-}" ]]; then
    finetune_command+=(--resume "$FINETUNE_RESUME")
  elif [[ "$FROM_SCRATCH" == 0 ]]; then
    finetune_command+=(--pretrained "${ENCODER_CHECKPOINT:-${PRETRAIN_DIR}/encoder_best.pt}")
  fi
  run_command "${finetune_command[@]}"
fi

if [[ "$RUN_EVALUATION" == 1 ]]; then
  if [[ "$DRY_RUN" == 1 ]]; then
    evaluation_checkpoints=(best "$FINETUNE_DIR/weights/<validation-selected-checkpoint>.pth")
    for (( rank=2; rank<=FT_TOP_K; rank++ )); do
      evaluation_checkpoints+=("rank-$rank" "$FINETUNE_DIR/weights/<rank-$rank-checkpoint>.pth")
    done
    if [[ "$EVALUATE_FINAL" == 1 ]]; then
      evaluation_checkpoints+=(final "$FINETUNE_DIR/weights/<final-checkpoint>.pth")
    fi
  else
    checkpoint_entries="$("$PYTHON" - "$FINETUNE_DIR" "$EVALUATE_FINAL" <<'PY'
import json
import sys
from pathlib import Path

run_directory = Path(sys.argv[1])
selection_path = run_directory / "checkpoint_selection.json"
try:
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    top = selection["top"]
    if not isinstance(top, list) or not top:
        raise ValueError("top must contain at least one ranked checkpoint")
    final = selection["final"]
    final_path = run_directory / final["path"]
    ranked_epochs = [record["epoch"] for record in top]
    if any(type(epoch) is not int for epoch in (*ranked_epochs, final["epoch"])):
        raise ValueError("checkpoint epochs must be integers")
    entries = [
        ("best" if rank == 1 else f"rank-{rank}", run_directory / record["path"])
        for rank, record in enumerate(top, start=1)
    ]
    if len(set(ranked_epochs)) != len(top):
        raise ValueError("ranked epochs must be unique")
    if final["epoch"] in ranked_epochs and final_path != entries[ranked_epochs.index(final["epoch"])][1]:
        raise ValueError("the final checkpoint disagrees with the ranked checkpoint for its epoch")
    if sys.argv[2] == "1" and final["epoch"] not in ranked_epochs:
        entries.append(("final", final_path))
except (OSError, KeyError, TypeError, ValueError) as error:
    raise SystemExit(f"Invalid checkpoint index {selection_path}: {error}") from None

for label, checkpoint in entries:
    if not checkpoint.resolve().is_relative_to(run_directory.resolve()) or "\n" in str(checkpoint):
        raise SystemExit(f"Invalid checkpoint path: {checkpoint}")
    if not checkpoint.is_file():
        raise SystemExit(f"The recorded {label} checkpoint is missing: {checkpoint}")
    print(label)
    print(checkpoint)
PY
)"
    mapfile -t evaluation_checkpoints <<< "$checkpoint_entries"
  fi
  evaluation_command=(
    "$PYTHON" "$REPO_ROOT/evaluate.py" "${model_data[@]}" "${evaluation_split[@]}"
    "$tta_flag" --device "$DEVICE" --seed "$SEED" --precision "$EVAL_PRECISION" --crop-size "$CROP_SIZE"
    --window-batch-size "$EVAL_WINDOW_BATCH_SIZE" --overlap "$OVERLAP" --attention-backend "$ATTENTION_BACKEND"
    --workers "${EVAL_WORKERS:-${WORKERS:-$ft_workers}}" --prefetch-factor "${EVAL_PREFETCH_FACTOR:-${PREFETCH_FACTOR:-$ft_prefetch}}"
    "$(boolean_flag compile "$EVAL_COMPILE")"
  )
  for (( index=0; index<${#evaluation_checkpoints[@]}; index+=2 )); do
    run_command "${evaluation_command[@]}" --checkpoint "${evaluation_checkpoints[index+1]}" \
      --output-dir "$EVALUATION_DIR/${evaluation_checkpoints[index]}"
  done
fi
