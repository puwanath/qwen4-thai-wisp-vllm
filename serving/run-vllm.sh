#!/usr/bin/env bash
# Serve Qwen4-35B-A3B-FP8 with the repaired Thai output head on one GPU (tested: RTX PRO 6000 Blackwell Max-Q, 96 GB).
#   MODEL_DIR=/data/Qwen4-35B-A3B-TH-FP8 ./run-vllm.sh
set -euo pipefail
MODEL_DIR="${MODEL_DIR:?folder written by build_th_checkpoint.py}"
IMAGE="${IMAGE:-vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286}"  # tag qwen4, 10 Dec 2026
GPU_ID="${GPU_ID:-0}"; HOST="${HOST:-127.0.0.1}"; PORT="${PORT:-8003}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"   # 1M; lower it on a smaller card
GPU_UTIL="${GPU_UTIL:-0.92}"; MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
KV_DTYPE="${KV_DTYPE:-nvfp4}"               # use fp8 if the card does not support nvfp4
MTP_TOKENS="${MTP_TOKENS:-3}"               # 0 turns speculative decoding off (see the README before using it)
SPEC=(); [ "$MTP_TOKENS" = 0 ] || SPEC=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_TOKENS}")

# The API has no key here, so it listens on localhost. Add --api-key before setting HOST=0.0.0.0.
exec docker run --rm --init --name qwen4-th --gpus "device=$GPU_ID" --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864:67108864 -p "$HOST:$PORT:8000" \
  -e VLLM_USE_RUST_FRONTEND=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "$(realpath "$MODEL_DIR"):/models/th:ro" "$IMAGE" /models/th --served-model-name qwen4-35b-a3b-th \
  --host 0.0.0.0 --port 8000 --trust-remote-code --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_UTIL" --max-num-seqs "$MAX_NUM_SEQS" --enable-chunked-prefill --enable-prefix-caching \
  --disable-flashinfer-autotune --kv-cache-dtype "$KV_DTYPE" --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 "${SPEC[@]}"
