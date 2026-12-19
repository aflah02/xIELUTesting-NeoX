#!/usr/bin/env bash
set -euo pipefail
suite=/checkout/logs/xielu_activation_testing
work=$(mktemp -d)
git archive HEAD | tar -x -C "$work"
cd "$work"
if [[ -s /results/working-tree.patch ]]; then
  git apply /results/working-tree.patch
fi
export PYTHONPATH="$work:/checkout/logs/weight_decay_exclude_testing/moe_packages"
export GIT_DIR=/checkout/.git GIT_WORK_TREE="$work"
python - <<'PY'
import platform
import torch
from importlib.metadata import version
from transformers import activations
print(f"Python {platform.python_version()}  torch {torch.__version__}  CUDA {torch.version.cuda}")
print(f"DeepSpeed {version('deepspeed')}  transformers {version('transformers')}  HF XIELUActivation {hasattr(activations, 'XIELUActivation')}")
print("Devices", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
PY
case "$1" in
  cpu)
    python -O -m pytest -c tests/pytest.ini -p no:cacheprovider --junitxml=/results/optimized.xml -q \
      tests/unit/test_xielu.py::test_checkpoint_checks_fixed_xielu_settings
    exec python -m pytest -c tests/pytest.ini -p no:cacheprovider --junitxml=/results/pytest.xml -q -ra \
      tests/unit/test_{xielu,weight_decay_exclude,parallel_mlp,convert_neox_to_hf_pipeline}.py \
      tests/unit/test_v_norm.py::{test_checkpoint_checks_effective_attention_norm,test_checkpoint_checks_learned_qk_norm_sharing} \
      tests/neox_args/test_{neoxargs_load,neoxargs_implementation}.py ;;
  gpu)
    data=/checkout/logs/inter_document_attention_1b_smoke/data
    mkdir -p data
    cp "$data"/gpt2-{vocab.json,merges.txt} data/
    for ext in idx bin; do cp "$data/wikitext2_raw/wikitext2_raw_text_document.$ext" "data/wiki.$ext"; done
    shift
    exec python "$suite/training.py" "$@" ;;
  parity)
    exec python -m pytest -c tests/pytest.ini -p no:cacheprovider --junitxml=/results/parity.xml -q -ra "$suite/test_parity.py" ;;
esac
