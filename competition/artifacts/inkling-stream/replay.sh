#!/usr/bin/env bash
# Run from the checkout root on an x86-64 Linux host with 16 available CPUs.
set -euo pipefail
umask 077
stage=${1:?choose cpu, cpu-threads, or rtx}
parent=${2:?give a scratch directory outside the repository}
case "$stage" in
  cpu-threads) ref=f65b20ed36a7b022b23a52a7e6c2db2b706be294; stage=cpu ;;
  cpu|rtx) ref=0dc476890102a59ae1ffa4b24e06498f02f0e0fc ;;
  *) echo 'Choose cpu, cpu-threads, or rtx.' >&2; exit 2 ;;
esac
mask=7b57c03dbf4f9ae2f076158a7e5c199a6b733c03
root=$(git rev-parse --show-toplevel)
cd "$root"
parent=$(realpath "$parent")
case "$parent/" in "$root/"*) echo 'Choose scratch outside the checkout.' >&2; exit 2 ;; esac
work=$(mktemp -d "$parent/inkling.XXXXXXXX")
mkdir -p "$work"/{mask,stream,scratch/tmp,results,driver}
echo "Results will stay in $work/results"
paths=(halo scripts pyproject.toml LICENSE examples tests/__init__.py tests/common jinja-templates)
git archive "$mask" -- "${paths[@]}" | tar -x -C "$work/mask"
git archive "$ref" -- "${paths[@]}" | tar -x -C "$work/stream"
driver="$work/driver"
tar -xzf "$root/competition/artifacts/inkling-stream/driver.tar.gz" -C "$driver"
gpu=()
if [[ "$stage" == rtx ]]; then
  gpu=(--gpus 1)
fi
docker run --rm --platform linux/amd64 --user "$(id -u):$(id -g)" "${gpu[@]}" \
  -v "$work/stream:/workspace:ro" -v "$work/mask:/mask:ro" -v "$driver:/driver:ro" \
  -v "$work/scratch:/scratch" -v "$work/results:/results" -w /workspace \
  -e STAGE="$stage" -e RESULTS_DIR=/results -e HF_HOME=/scratch/hf -e TMPDIR=/scratch/tmp \
  -e HALO_SCRATCH=/scratch -e HALO_DATA_ROOT=/scratch -e HOME=/scratch -e WANDB_DISABLED=true \
  --entrypoint bash public.ecr.aws/whitecircle/halo:blackwell-1.3.0 -c '
    if [[ "$STAGE" == rtx ]]; then
      name=$(nvidia-smi --query-gpu=name --format=csv,noheader)
      echo "$name" | grep -F "RTX PRO 6000 Blackwell" || exit 2
    fi
    exec bash /driver/worker.sh'
