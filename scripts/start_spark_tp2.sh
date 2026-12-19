#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Turnkey 2x DGX Spark (GB10 aarch64 SM121a) / 2x RTX PRO 6000 (x86_64 SM120) TP2+EP2+CP2 Launcher
# Auto-detects ConnectX-7 mlx5_* 200GbE RDMA/RoCE interface when running across 2 nodes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN="${REPO_ROOT}/bin/ernie55_cuda_fe"

WEIGHT_ROOT="${WEIGHT_ROOT:-${REPO_ROOT}/checkpoints/active}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8052}"
PREFILL_CHUNK="${PREFILL_CHUNK:-2048}"
MAX_KV="${MAX_KV:-1048576}"
UMA_DIRECT="${UMA_DIRECT:-auto}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29552}"
RANK="${RANK:-auto}" # auto = launch both local ranks 0 & 1; or set 0/1 for multi-node Spark

while [[ $# -gt 0 ]]; do
  case "$1" in
    --weight-root) WEIGHT_ROOT="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --prefill-chunk) PREFILL_CHUNK="$2"; shift 2 ;;
    --max-kv) MAX_KV="$2"; shift 2 ;;
    --uma-direct) UMA_DIRECT="$2"; shift 2 ;;
    --master-addr) MASTER_ADDR="$2"; shift 2 ;;
    --master-port) MASTER_PORT="$2"; shift 2 ;;
    --rank) RANK="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

# Auto-detect ConnectX-7 mlx5_* interface & active netdev
CX7_HCA=""
CX7_IFACE=""
if [[ -d /sys/class/infiniband ]]; then
  for dev_dir in /sys/class/infiniband/mlx5_*; do
    [[ -d "$dev_dir" ]] || continue
    dev="$(basename "$dev_dir")"
    if grep -q "ACTIVE" "${dev_dir}"/ports/*/state 2>/dev/null; then
      CX7_HCA="${CX7_HCA:+${CX7_HCA},}${dev}"
      if [[ -z "$CX7_IFACE" && -d "${dev_dir}/device/net" ]]; then
        CX7_IFACE="$(ls -1 "${dev_dir}/device/net" 2>/dev/null | head -n1 || true)"
      fi
    fi
  done
fi

if [[ -n "$CX7_HCA" ]]; then
  export NCCL_IB_HCA="${NCCL_IB_HCA:-mlx5}"
  export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
  [[ -n "$CX7_IFACE" ]] && export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-$CX7_IFACE}"
  echo "[SPARK-TP2] Detected ConnectX-7 HCA=${CX7_HCA} iface=${CX7_IFACE:-default} (NCCL_IB_HCA=${NCCL_IB_HCA})"
else
  export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"
  echo "[SPARK-TP2] Single-node NVLink/PCIe mode (NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL})"
fi

export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"

if [[ "$RANK" == "auto" ]]; then
  echo "[SPARK-TP2] Launching Rank 1 (worker) + Rank 0 (:${PORT})..."
  "$BIN" --tp 2 --rank 1 --device 1 --weight-root "$WEIGHT_ROOT" \
    --max-kv "$MAX_KV" --prefill-chunk "$PREFILL_CHUNK" --uma-direct "$UMA_DIRECT" \
    --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" --worker &
  R1_PID=$!
  trap 'kill "$R1_PID" 2>/dev/null || true' EXIT INT TERM
  exec "$BIN" --tp 2 --rank 0 --device 0 --host "$HOST" --port "$PORT" \
    --weight-root "$WEIGHT_ROOT" --max-kv "$MAX_KV" --prefill-chunk "$PREFILL_CHUNK" \
    --uma-direct "$UMA_DIRECT" --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT"
elif [[ "$RANK" == "1" ]]; then
  exec "$BIN" --tp 2 --rank 1 --device 0 --weight-root "$WEIGHT_ROOT" \
    --max-kv "$MAX_KV" --prefill-chunk "$PREFILL_CHUNK" --uma-direct "$UMA_DIRECT" \
    --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" --worker
else
  exec "$BIN" --tp 2 --rank 0 --device 0 --host "$HOST" --port "$PORT" \
    --weight-root "$WEIGHT_ROOT" --max-kv "$MAX_KV" --prefill-chunk "$PREFILL_CHUNK" \
    --uma-direct "$UMA_DIRECT" --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT"
fi
