#!/usr/bin/env bash
set -euo pipefail

SELF_FORCING_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SELF_FORCING_DIR}/.." && pwd)"
VBENCH_DIR="${ROOT_DIR}/VBench"

VIDEOS_ROOT="${1:-${SELF_FORCING_DIR}/videos/vbench_standard_all_dimension}"
RESULTS_DIR="${2:-${SELF_FORCING_DIR}/evaluation_results/vbench_standard}"
MODEL_NAME="${3:-self_forcing_vbench}"
NGPUS="${NGPUS:-1}"

FULL_JSON_DIR="${VBENCH_DIR}/vbench/VBench_full_info.json"
EVAL_PY="${VBENCH_DIR}/evaluate.py"
CAL_SCORE_PY="${VBENCH_DIR}/scripts/cal_final_score.py"
ZIP_FILE="${RESULTS_DIR}/${MODEL_NAME}_evaluation_results.zip"

DIMENSIONS=(
  subject_consistency
  background_consistency
  temporal_flickering
  motion_smoothness
  dynamic_degree
  aesthetic_quality
  imaging_quality
  object_class
  multiple_objects
  human_action
  color
  spatial_relationship
  scene
  temporal_style
  appearance_style
  overall_consistency
)

declare -A DIMENSION_FOLDERS=(
  [subject_consistency]="subject_consistency"
  [background_consistency]="scene"
  [temporal_flickering]="temporal_flickering"
  [motion_smoothness]="subject_consistency"
  [dynamic_degree]="subject_consistency"
  [aesthetic_quality]="overall_consistency"
  [imaging_quality]="overall_consistency"
  [object_class]="object_class"
  [multiple_objects]="multiple_objects"
  [human_action]="human_action"
  [color]="color"
  [spatial_relationship]="spatial_relationship"
  [scene]="scene"
  [temporal_style]="temporal_style"
  [appearance_style]="appearance_style"
  [overall_consistency]="overall_consistency"
)

mkdir -p "${RESULTS_DIR}"

if [[ ! -d "${VIDEOS_ROOT}" ]]; then
  echo "Videos root does not exist: ${VIDEOS_ROOT}" >&2
  exit 1
fi

for DIMENSION in "${DIMENSIONS[@]}"; do
  VIDEOS_PATH="${VIDEOS_ROOT}/${DIMENSION_FOLDERS[$DIMENSION]}"
  if [[ ! -d "${VIDEOS_PATH}" ]]; then
    echo "Required videos folder for ${DIMENSION} does not exist: ${VIDEOS_PATH}" >&2
    exit 1
  fi

  if [[ "${NGPUS}" -gt 1 ]]; then
    torchrun --nproc_per_node="${NGPUS}" --standalone "${EVAL_PY}" \
      --videos_path "${VIDEOS_PATH}" \
      --output_path "${RESULTS_DIR}" \
      --full_json_dir "${FULL_JSON_DIR}" \
      --mode vbench_standard \
      --dimension "${DIMENSION}"
  else
    python "${EVAL_PY}" \
      --videos_path "${VIDEOS_PATH}" \
      --output_path "${RESULTS_DIR}" \
      --full_json_dir "${FULL_JSON_DIR}" \
      --mode vbench_standard \
      --dimension "${DIMENSION}"
  fi
done

rm -f "${ZIP_FILE}"
mapfile -t JSON_FILES < <(find "${RESULTS_DIR}" -maxdepth 1 -type f -name '*.json' | sort)

if [[ "${#JSON_FILES[@]}" -eq 0 ]]; then
  echo "No evaluation JSON files found under ${RESULTS_DIR}" >&2
  exit 1
fi

zip -jq "${ZIP_FILE}" "${JSON_FILES[@]}"

python "${CAL_SCORE_PY}" \
  --zip_file "${ZIP_FILE}" \
  --model_name "${MODEL_NAME}"
