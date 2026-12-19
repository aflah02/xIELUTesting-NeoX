# xIELU branch tests

Tested `aflah02:xielu_activation` at `babd5b9` against `upstream/main` at `f75b29d`. The runs used the `eleutherai/gpt-neox:main-te` image, PyTorch `2.3.0a0+ebedce2`, DeepSpeed `0.16.5+0c91f204`, CUDA 12.3, and two H100 PCIe GPUs. [Revisions](runs/babd5b9-cpu-F8BY7mOG/revisions.txt) · [Image digest](runs/babd5b9-cpu-F8BY7mOG/image.txt)

## Checkpoint fix verification

New xIELU checkpoints include the effective `xielu_beta` and `xielu_eps` in the fixed model arguments. Removing both fields from a copy of the step 2 checkpoint caused the trainer to reject it before step 3. Changing beta from 0.5 to 0.125 or epsilon from −0.000001 to −0.25 also stopped the trainer before step 3. Both mismatch errors included the saved and requested values. [Missing fields](runs/babd5b9-gpu-Qy332NpB/tp1_missing_settings.log) · [Changed beta](runs/babd5b9-gpu-Qy332NpB/tp1_changed_beta.log) · [Changed epsilon](runs/babd5b9-gpu-Qy332NpB/tp1_changed_eps.log)

All 51 selected CPU tests passed. The checkpoint regression rejected each missing field independently and also passed under `python -O`. Changing alpha initialization settings allowed a matching xIELU checkpoint to resume. GELU checkpoints ignored inactive xIELU options. [CPU JUnit](runs/babd5b9-cpu-lZPF5fGi/pytest.xml) · [Optimized Python JUnit](runs/babd5b9-cpu-lZPF5fGi/optimized.xml) · [Tested patch](runs/babd5b9-cpu-lZPF5fGi/working-tree.patch)

Matching resumes reproduced the uninterrupted step 3 loss and all four learned scalars exactly in FP32 on one H100 and BF16 on two H100s with tensor and sequence parallelism. The CPU and GPU runs used the same working-tree patch. [GPU results](runs/babd5b9-gpu-Qy332NpB/summary.json)

## Original repository tests on `babd5b9`

All 47 selected tests passed. The seven branch tests cover activation values and gradients in FP32, BF16 and FP16, configuration validation, per-layer parameter ownership and weight decay, a clipped optimizer step with two Gloo tensor-parallel ranks against a single-rank reference, checkpoint reload, and all three Hugging Face converter guards. The other 40 tests cover argument loading, optimizer grouping, the existing dense MLP and supported one- and two-layer checkpoint exports to Hugging Face. [Console log](runs/babd5b9-cpu-F8BY7mOG/console.log) · [JUnit](runs/babd5b9-cpu-F8BY7mOG/pytest.xml)

## Hugging Face numerical comparison

The image ships Transformers 4.51.3, so the repository tests use their inline reference. A separate run loaded the upstream Transformers 4.56.2 activation module and called its Python implementation directly. Both modules received identical stored alpha parameters, 2,048 input values and identical upstream gradients. Inputs included zero, values around epsilon and a large negative value. [Comparison test](test_parity.py) · [Tagged source used](runs/babd5b9-parity-HViOrNhq/hf_activations.py)

| Beta | Precision | Devices | Exact output and gradient comparison |
| --- | --- | --- | --- |
| 0.5 (default) | FP32, BF16, FP16 | CPU and CUDA | All six passed |
| 0.4 | FP32 | CPU and CUDA | Both passed |
| 0.4 | BF16, FP16 | CPU and CUDA | All four differed in outputs and input gradients |
| 0.4 rounded to the activation dtype in NeoX (control) | BF16, FP16 | CPU and CUDA | All four passed |

NeoX uses a Python float for beta. Transformers stores it as a buffer in the activation dtype. For BF16 on CUDA, 316 of 2,048 outputs differed, with a maximum absolute difference of 0.03125. For FP16 on CUDA, 818 differed, with a maximum absolute difference of 0.125. Both alpha gradients matched in these cases. Rounding only NeoX's beta to the reference buffer value restored exact agreement on both devices. [Comparison log](runs/babd5b9-parity-HViOrNhq/console.log) · [JUnit](runs/babd5b9-parity-HViOrNhq/parity.xml)

## GPU training

The public `deepy.py train.py` launcher trained a two-layer, width-128 model for three iterations on WikiText-2. The optimizer used gradient accumulation and clipping. Each configuration produced three finite losses with zero skipped or NaN iterations. The checkpoints contained both learned scalars for each layer, and each scalar changed during training. [Per-step scalar values and losses](runs/babd5b9-gpu-JqQhrjsk/summary.json) · [Training harness](training.py)

| Configuration | Step 1 loss | Step 2 loss | Step 3 loss |
| --- | ---: | ---: | ---: |
| One H100, FP32, sequential model | 10.84905 | 10.65622 | 10.18970 |
| Two H100s, BF16, tensor and sequence parallelism, activation checkpointing | 10.85250 | 10.68395 | 10.09271 |
| Two H100s, BF16, two pipeline stages, activation checkpointing | 10.82843 | 10.70060 | 10.18775 |

The two tensor-parallel ranks saved identical activation scalars at each checked step. Restarting at step 2 reproduced the logged step 3 loss and all four saved scalars exactly for both FP32 on one GPU and BF16 with tensor and sequence parallelism. For the two-stage pipeline, the first layer's BF16 `alpha_n` moved from −1.046875 to −1.0546875 and back. Comparing only its first and last checkpoint would miss that update. [Single-rank resume](runs/babd5b9-gpu-JqQhrjsk/tp1_resume.log) · [Two-rank resume](runs/babd5b9-gpu-JqQhrjsk/tp2_sp_resume.log) · [Pipeline log](runs/babd5b9-gpu-JqQhrjsk/pp2.log)

## Original checkpoint resume finding on `babd5b9`

The FP32 trainer saved a checkpoint at step 2. Three runs resumed that same checkpoint for step 3 using the same data and optimizer state. The original run and matching-config resume produced the same logged loss and bitwise-equal saved activation scalars. Changing either fixed coefficient was accepted and changed both the loss and the learned scalars.

| FP32 configuration on resume | Step 3 loss | Largest absolute difference in a saved alpha from uninterrupted training |
| --- | ---: | ---: |
| Same beta and epsilon | 10.18970 | 0 |
| Only beta changed from 0.5 to 0.125 | 10.17194 | 0.002499 |
| Only epsilon changed from −0.000001 to −0.25 | 10.21986 | 0.003280 |

The layer state contained the two learned alphas. Beta and epsilon were Python attributes, and the loader's fixed-argument comparison omitted both. The loader therefore used those values from the new config. [Matched resume](runs/babd5b9-gpu-JqQhrjsk/tp1_resume.log) · [Changed beta](runs/babd5b9-gpu-JqQhrjsk/tp1_changed_beta.log) · [Changed epsilon](runs/babd5b9-gpu-JqQhrjsk/tp1_changed_eps.log)

## Reproduce

From the NeoX checkout, run each group independently. Each invocation writes its revision, image digest, log and exit status to a fresh directory under `runs/`. Pytest groups also save JUnit XML. The parity group exits nonzero for the four numerical mismatches on this revision.

```bash
bash logs/xielu_activation_testing/run.sh cpu
bash logs/xielu_activation_testing/run.sh parity
bash logs/xielu_activation_testing/run.sh gpu
```

The runner tests a temporary copy of the committed source with tracked working-tree changes applied. Each run records the tested diff in `working-tree.patch`. The GPU group uses the WikiText-2 index and GPT-2 vocabulary from `logs/inter_document_attention_1b_smoke/data/`. It saves per-launch YAML, training logs and a JSON summary of the checkpointed scalars. The checkpoints themselves live in the temporary container. The parity group verifies the downloaded reference file's SHA-256. Set `HF_ACTIVATIONS_FILE` to a local copy to reproduce offline. [Runner](run.sh) · [Training checks](training.py)
