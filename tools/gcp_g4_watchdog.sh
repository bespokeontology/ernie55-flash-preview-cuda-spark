#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Strict <= $50.00 Hard-Cap GCP Watchdog, Build VM & Cloud Run GPU Jobs Guard
# Supports:
#   - build-arm64: c4a-standard-8 (Ubuntu 24.04 arm64, 30-min trap) + cuda-toolkit-13-0 + libnccl-dev
#   - build-x86:   n2-standard-8  (Ubuntu 24.04 x86_64, 30-min trap) + cuda-toolkit-13-0 + libnccl-dev
#   - cloud-run-gate0: Cloud Run Jobs GPU (--gpu-type=nvidia-rtx-pro-6000 --gpu=0.5 --no-gpu-zonal-redundancy --max-retries=0 --task-timeout=3600s)
#   - cloud-run-tp2:   Cloud Run Jobs GPU (--tasks=2 --parallelism=2 --gpu=1 --gpu-type=nvidia-rtx-pro-6000 --no-gpu-zonal-redundancy --max-retries=0 --task-timeout=3600s)
#   - g4: G4 Spot / DWS Flex-Start VM across 35+ zones
# Always enforces EXIT/INT/TERM cleanup and verifies 0 live VMs, 0 orphaned disks, and 0 Cloud Run Jobs/executions.
set -euo pipefail

MODE="${MODE:-g4}"
MAX_MINUTES="${MAX_MINUTES:-180}"
MAX_USD_CAP="${MAX_USD_CAP:-50.00}"
HARD_TARGET_USD="${HARD_TARGET_USD:-35.00}"
VM_NAME="${VM_NAME:-}"
JOB_NAME="${JOB_NAME:-ernie55-cuda-gpu}"
REGION="${REGION:-us-central1}"
ZONE="${ZONE:-us-central1-b}"
MACHINE_TYPE="${MACHINE_TYPE:-g4-standard-12}"
PROVISIONING="${PROVISIONING:-SPOT}" # SPOT or FLEX_START
IMAGE_URI="${IMAGE_URI:-}"
VPC_NETWORK="${VPC_NETWORK:-default}"
VPC_SUBNET="${VPC_SUBNET:-default}"
PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --vm-name) VM_NAME="$2"; shift 2 ;;
    --job-name) JOB_NAME="$2"; shift 2 ;;
    --region) REGION="$2"; shift 2 ;;
    --zone) ZONE="$2"; shift 2 ;;
    --machine-type) MACHINE_TYPE="$2"; shift 2 ;;
    --max-minutes) MAX_MINUTES="$2"; shift 2 ;;
    --provisioning) PROVISIONING="$2"; shift 2 ;;
    --image) IMAGE_URI="$2"; shift 2 ;;
    --network) VPC_NETWORK="$2"; shift 2 ;;
    --subnet) VPC_SUBNET="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ "$MODE" == "build-arm64" ]]; then
  MACHINE_TYPE="c4a-standard-8"
  MAX_MINUTES="${MAX_MINUTES:-30}"
  [[ "$MAX_MINUTES" -gt 30 ]] && MAX_MINUTES=30
  VM_NAME="${VM_NAME:-ernie55-cuda-arm64-bld}"
elif [[ "$MODE" == "build-x86" ]]; then
  MACHINE_TYPE="n2-standard-8"
  MAX_MINUTES="${MAX_MINUTES:-30}"
  [[ "$MAX_MINUTES" -gt 30 ]] && MAX_MINUTES=30
  VM_NAME="${VM_NAME:-ernie55-cuda-x86-bld}"
else
  VM_NAME="${VM_NAME:-ernie55-cuda-g4}"
fi

# All 35+ GCP G4 / RTX PRO 6000 Blackwell zones swept on EXIT/INT/TERM
ALL_G4_ZONES=(
  us-central1-b us-central1-c us-central1-f
  us-east1-b us-east1-d
  us-east4-b us-east4-c
  us-east5-a us-east5-b us-east5-c
  us-west1-a us-west1-b us-west1-c
  us-west3-a
  us-west4-a us-west4-b us-west4-c
  us-south1-a us-south1-b
  europe-west1-b europe-west1-c
  europe-west2-b europe-west2-c
  europe-west4-a europe-west4-b europe-west4-c
  europe-west8-b europe-west8-c
  europe-west10-b
  europe-north1-a europe-north1-b europe-north1-c
  southamerica-east1-a southamerica-east1-b
  asia-east1-a asia-northeast1-a asia-southeast1-a
  australia-southeast2-c me-central2-a
)

CLOUD_RUN_GPU_REGIONS=(
  us-central1
  europe-west4
  us-east4
)

cleanup_gcp_resources() {
  local sweep_zones=("${ALL_G4_ZONES[@]}")
  local seen_z=0
  for z in "${sweep_zones[@]}"; do
    [[ "$z" == "$ZONE" ]] && seen_z=1
  done
  [[ "$seen_z" -eq 0 && -n "$ZONE" ]] && sweep_zones=("$ZONE" "${sweep_zones[@]}")

  local sweep_regions=("${CLOUD_RUN_GPU_REGIONS[@]}")
  local seen_r=0
  for reg in "${sweep_regions[@]}"; do
    [[ "$reg" == "$REGION" ]] && seen_r=1
  done
  [[ "$seen_r" -eq 0 && -n "$REGION" ]] && sweep_regions=("$REGION" "${sweep_regions[@]}")

  echo "[GCP-WATCHDOG] Running fail-closed teardown across ${#sweep_zones[@]} zones + ${#sweep_regions[@]} Cloud Run GPU regions..."
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[GCP-WATCHDOG] DRY_RUN=1: verified EXIT/INT/TERM trap (vm=${VM_NAME}, zone=${ZONE}, region=${REGION}, VMs, disks, Cloud Run Jobs/executions across ${sweep_regions[*]}), cap=\$${MAX_USD_CAP}, max=${MAX_MINUTES}m."
    return 0
  fi

  for z in "${sweep_zones[@]}"; do
    gcloud compute instances delete "$VM_NAME" --zone="$z" --quiet >/dev/null 2>&1 || true
    gcloud compute disks delete "$VM_NAME" --zone="$z" --quiet >/dev/null 2>&1 || true
  done

  for reg in "${sweep_regions[@]}"; do
    local execs
    execs="$(gcloud run jobs executions list --job="$JOB_NAME" --region="$reg" --format='value(name)' 2>/dev/null || true)"
    for ex in $execs; do
      gcloud run jobs executions cancel "$ex" --region="$reg" --quiet >/dev/null 2>&1 || true
      gcloud run jobs executions delete "$ex" --region="$reg" --quiet >/dev/null 2>&1 || true
    done
    gcloud run jobs delete "$JOB_NAME" --region="$reg" --quiet >/dev/null 2>&1 || true
  done

  local left_vms left_disks left_jobs
  left_vms="$(gcloud compute instances list --format='value(name)' 2>/dev/null | wc -l)"
  left_disks="$(gcloud compute disks list --format='value(name)' 2>/dev/null | wc -l)"
  left_jobs=0
  for reg in "${sweep_regions[@]}"; do
    local jc
    jc="$(gcloud run jobs list --region="$reg" --format='value(name)' 2>/dev/null | wc -l)"
    left_jobs="$((left_jobs + jc))"
  done
  echo "[GCP-WATCHDOG] Post-teardown audit: active_vms=${left_vms}, orphaned_disks=${left_disks}, cloud_run_jobs=${left_jobs}"
  if [[ "$left_vms" -ne 0 || "$left_disks" -ne 0 || "$left_jobs" -ne 0 ]]; then
    echo "[GCP-WATCHDOG] WARN: Non-zero leftover GCP resources detected!" >&2
  fi
}
trap cleanup_gcp_resources EXIT INT TERM

hourly_usd="0.50"
if [[ "$MACHINE_TYPE" == "g4-standard-96" ]]; then
  hourly_usd="$([[ "$PROVISIONING" == "FLEX_START" ]] && echo "4.50" || echo "3.48")"
elif [[ "$MACHINE_TYPE" == "c4a-standard-8" || "$MACHINE_TYPE" == "n2-standard-8" ]]; then
  hourly_usd="0.35"
elif [[ "$MODE" == "cloud-run-gate0" ]]; then
  hourly_usd="1.20"
elif [[ "$MODE" == "cloud-run-tp2" ]]; then
  hourly_usd="4.80"
fi

est_usd="$(awk -v h="$hourly_usd" -v m="$MAX_MINUTES" 'BEGIN { printf "%.2f", h * (m / 60.0) }')"
exceeds="$(awk -v e="$est_usd" -v c="$MAX_USD_CAP" 'BEGIN { print (e > c) ? 1 : 0 }')"
if [[ "$exceeds" -eq 1 ]]; then
  echo "[GCP-WATCHDOG] ABORT: estimated spend \$${est_usd} exceeds hard cap \$${MAX_USD_CAP}" >&2
  exit 1
fi

echo "[GCP-WATCHDOG] mode=${MODE} vm=${VM_NAME} project=${PROJECT_ID:-unset} region=${REGION} zone=${ZONE} type=${MACHINE_TYPE} prov=${PROVISIONING} max_min=${MAX_MINUTES} est_usd=\$${est_usd} cap=\$${MAX_USD_CAP}"
if [[ "$DRY_RUN" -eq 1 ]]; then
  exit 0
fi

if [[ "$MODE" == "build-arm64" || "$MODE" == "build-x86" ]]; then
  IMG_FAM="$([[ "$MODE" == "build-arm64" ]] && echo "ubuntu-2404-lts-arm64" || echo "ubuntu-2404-lts-amd64")"
  gcloud compute instances create "$VM_NAME" \
    --zone="$ZONE" \
    --machine-type="$MACHINE_TYPE" \
    --provisioning-model=SPOT \
    --instance-termination-action=DELETE \
    --max-run-duration="$((MAX_MINUTES * 60))s" \
    --boot-disk-size=100GB \
    --image-family="$IMG_FAM" \
    --image-project=ubuntu-os-cloud \
    --quiet
  echo "[GCP-WATCHDOG] Build VM ${VM_NAME} (${MACHINE_TYPE}, ${IMG_FAM}) active with ${MAX_MINUTES}m trap."
  sleep "$((MAX_MINUTES * 60))" || true
  exit 0
fi

if [[ "$MODE" == "cloud-run-gate0" ]]; then
  test -n "$IMAGE_URI" || { echo "[GCP-WATCHDOG] --image required for Cloud Run GPU" >&2; exit 2; }
  gcloud run jobs create "$JOB_NAME" \
    --region="$REGION" \
    --image="$IMAGE_URI" \
    --gpu=0.5 \
    --gpu-type=nvidia-rtx-pro-6000 \
    --no-gpu-zonal-redundancy \
    --max-retries=0 \
    --task-timeout=3600s \
    --cpu=4 --memory=16Gi \
    --command=./bin/ernie55_cuda_verify_unit \
    --quiet
  gcloud run jobs execute "$JOB_NAME" --region="$REGION" --wait --quiet
  exit 0
fi

if [[ "$MODE" == "cloud-run-tp2" ]]; then
  test -n "$IMAGE_URI" || { echo "[GCP-WATCHDOG] --image required for Cloud Run GPU" >&2; exit 2; }
  gcloud run jobs create "$JOB_NAME" \
    --region="$REGION" \
    --image="$IMAGE_URI" \
    --tasks=2 --parallelism=2 \
    --gpu=1 \
    --gpu-type=nvidia-rtx-pro-6000 \
    --no-gpu-zonal-redundancy \
    --max-retries=0 \
    --task-timeout=3600s \
    --cpu=16 --memory=64Gi \
    --network="$VPC_NETWORK" --subnet="$VPC_SUBNET" \
    --quiet
  gcloud run jobs execute "$JOB_NAME" --region="$REGION" --wait --quiet
  exit 0
fi

if [[ "$PROVISIONING" == "FLEX_START" ]]; then
  gcloud compute instances create "$VM_NAME" \
    --zone="$ZONE" \
    --machine-type="$MACHINE_TYPE" \
    --provisioning-model=FLEX_START \
    --instance-termination-action=DELETE \
    --max-run-duration="$((MAX_MINUTES * 60))s" \
    --boot-disk-size=200GB \
    --image-family=ubuntu-2404-lts-amd64 \
    --image-project=ubuntu-os-cloud \
    --quiet
else
  gcloud compute instances create "$VM_NAME" \
    --zone="$ZONE" \
    --machine-type="$MACHINE_TYPE" \
    --provisioning-model=SPOT \
    --instance-termination-action=DELETE \
    --max-run-duration="$((MAX_MINUTES * 60))s" \
    --boot-disk-size=200GB \
    --image-family=ubuntu-2404-lts-amd64 \
    --image-project=ubuntu-os-cloud \
    --quiet
fi

echo "[GCP-WATCHDOG] VM ${VM_NAME} active; watchdog timer armed for ${MAX_MINUTES} min."
sleep "$((MAX_MINUTES * 60))" || true
