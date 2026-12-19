#!/usr/bin/env bash
set -euo pipefail
suite=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$suite/../.." && pwd)
mode=${1:?use cpu, gpu, or parity}
shift
image=${NEOX_IMAGE:-eleutherai/gpt-neox:main-te}
mkdir -p "$suite/runs"
run=$(mktemp -d "$suite/runs/$(git -C "$repo" rev-parse --short HEAD)-$mode-XXXXXXXX")
git -C "$repo" rev-parse HEAD upstream/main > "$run/revisions.txt"
git -C "$repo" diff --binary HEAD > "$run/working-tree.patch"
docker image inspect --format '{{.Id}} {{json .RepoDigests}}' "$image" > "$run/image.txt"
container_user="$(id -u):$(id -g)"
if [[ $(docker info --format '{{json .SecurityOptions}}') == *'"name=rootless"'* ]]; then
  container_user=0:0
fi
case "$mode" in
  cpu) devices=(--env NVIDIA_VISIBLE_DEVICES=void --env CUDA_VISIBLE_DEVICES=) ;;
  gpu|parity) devices=(--gpus all) ;;
  *) echo "Unknown test group $mode" >&2; exit 2 ;;
esac
if [[ $mode == parity ]]; then
  if [[ -n ${HF_ACTIVATIONS_FILE:-} ]]; then
    cp "$HF_ACTIVATIONS_FILE" "$run/hf_activations.py"
  else
    curl -fsSL https://raw.githubusercontent.com/huggingface/transformers/v4.56.2/src/transformers/activations.py -o "$run/hf_activations.py"
  fi
  (cd "$run" && echo '7b83cb02127676a22e6af6855aa7bd6baaa5db9bb5afcdaa843a271552f27773  hf_activations.py' | sha256sum -c -)
fi
echo "Results: $run"
set +e
docker run --rm --user "$container_user" --network none --shm-size 2g "${devices[@]}" \
  --volume "$repo:/checkout:ro" --volume "$run:/results" --workdir /checkout \
  --env HOME=/tmp --env HF_HUB_OFFLINE=1 --env WANDB_MODE=disabled \
  --env PYTHONDONTWRITEBYTECODE=1 --env OMP_NUM_THREADS=1 \
  --env GIT_CONFIG_COUNT=1 --env GIT_CONFIG_KEY_0=safe.directory \
  --env 'GIT_CONFIG_VALUE_0=*' --entrypoint bash "$image" \
  /checkout/logs/xielu_activation_testing/inside.sh "$mode" "$@" 2>&1 | tee "$run/console.log"
status=("${PIPESTATUS[@]}")
set -e
echo "${status[0]}" > "$run/exit_code"
if (( status[0] )); then exit "${status[0]}"; fi
exit "${status[1]}"
