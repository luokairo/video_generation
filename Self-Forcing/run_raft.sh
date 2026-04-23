#!/usr/bin/env bash
set -euo pipefail

PROMPT_INDICES=${PROMPT_INDICES:-"0,44,63"}
OUTPUT_FOLDER=${OUTPUT_FOLDER:-"videos/self_forcing_dmd_raft"}
RAFT_DEVICE=${RAFT_DEVICE:-"cuda"}
FLOW_BATCH_SIZE=${FLOW_BATCH_SIZE:-2}

python inference_raft.py \
    --config_path configs/self_forcing_dmd.yaml \
    --output_folder "${OUTPUT_FOLDER}" \
    --checkpoint_path checkpoints/self_forcing_dmd.pt \
    --data_path prompts/MovieGenVideoBench_extended.txt \
    --use_ema \
    --save_with_index \
    --prompt_indices "${PROMPT_INDICES}" \
    --raft_model large \
    --raft_weights default \
    --raft_device "${RAFT_DEVICE}" \
    --flow_batch_size "${FLOW_BATCH_SIZE}"
