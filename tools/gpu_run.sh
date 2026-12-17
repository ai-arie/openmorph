#!/usr/bin/env bash
# Run any command with GPU metering.
#
#   tools/gpu_run.sh <tag> <phase> [--gpus 0,1,...] [--interval 10] -- <command ...>
#
# Examples
#   tools/gpu_run.sh grid_M_d100 grid --gpus 0,1,2,3,4,5,6,7 -- torchrun --nproc_per_node 8 train.py --config configs/M.yaml
#   tools/gpu_run.sh eval_M_tuab eval --gpus 3 -- python eval.py --ckpt ckpts/M_d100.pt --task tuab
#
# The command's exit code is passed through. Ctrl-C / SIGTERM are forwarded to it.
# Logs: logs/gpu/<tag>__<timestamp>__<pid>.csv   (override with GPU_LOG_DIR)
set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"

usage() { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[[ $# -ge 3 ]] || usage
tag="$1"; phase="$2"; shift 2

meter_args=()
while [[ $# -gt 0 && "$1" != "--" ]]; do
  case "$1" in
    --gpus|--interval|--threshold|--attribution) meter_args+=("$1" "$2"); shift 2 ;;
    *) echo "unknown option before --: $1" >&2; usage ;;
  esac
done
[[ "${1:-}" == "--" ]] || usage
shift
[[ $# -gt 0 ]] || usage

# The nodes are shared with another project (11-12) and container PIDs are hidden from nvidia-smi, so the meter
# attributes by device: a job that names no GPUs would count every busy GPU of the node, the other project's too.
if [[ ! " ${meter_args[*]-} " == *" --gpus "* && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "gpu_run.sh: give --gpus or set CUDA_VISIBLE_DEVICES (shared node: the meter must know this job's GPUs)" >&2
  exit 2
fi

logdir="${GPU_LOG_DIR:-$repo/logs/gpu}"
python_bin="${PYTHON:-python3}"

"$@" &
child=$!

forward() { kill -"$1" "$child" 2>/dev/null; }
trap 'forward INT' INT
trap 'forward TERM' TERM

"$python_bin" "$here/gpu_meter.py" record --pid "$child" --tag "$tag" --phase "$phase" \
  --out "$logdir" ${meter_args[@]+"${meter_args[@]}"} &
meter=$!

# wait for the command; a forwarded signal interrupts `wait`, so loop until it is gone
rc=0
while true; do
  wait "$child"; rc=$?
  kill -0 "$child" 2>/dev/null || break
done

# the meter notices the exit within ~1 s and takes a final sample
wait "$meter" 2>/dev/null
exit "$rc"
