"""Exercise the public trainer and inspect the xIELU scalars in its checkpoints."""
import json
import math
import re
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

import torch
import yaml

OUT = Path("/results")
STEP = re.compile(r"iteration\s+(\d+)/\s*(\d+)\s*\|.*?lm_loss:\s*(\S+)\s*\|"
                  r"\s*number of skipped iterations:\s*(\d+)\s*\|\s*number of nan iterations:\s*(\d+)")
BASE = dict(
    num_gpus=1, global_num_gpus=1, model_parallel_size=1, pipe_parallel_size=0,
    num_layers=2, hidden_size=128, num_attention_heads=4, seq_length=64,
    max_position_embeddings=64, pos_emb="rotary", rotary_pct=1.0,
    activation="xielu", attention_config=[[["global"], "all"]],
    attention_dropout=0.0, hidden_dropout=0.0, use_bias_in_mlp=True,
    precision="fp32", checkpoint_activations=False, partition_activations=False,
    train_micro_batch_size_per_gpu=2, gradient_accumulation_steps=2, gradient_clipping=1.0,
    optimizer={"type": "Adam", "params": {"lr": 0.007}}, weight_decay=0.1,
    lr_decay_style="constant", warmup=0.0, train_iters=3, lr_decay_iters=3, eval_iters=0,
    log_interval=1, use_wandb=False, seed=1234, extra_save_iters=[0, 1, 2, 3],
    tokenizer_type="GPT2BPETokenizer", vocab_file="data/gpt2-vocab.json",
    merge_file="data/gpt2-merges.txt", data_path="data/wiki", split="90,5,5",
    data_impl="mmap", dataset_impl="gpt2", num_workers=0,
)
BF16 = dict(num_gpus=2, global_num_gpus=2, precision="bfloat16", bf16={"enabled": True},
            data_types={"grad_accum_dtype": "fp32"}, fp32_allreduce=True,
            checkpoint_activations=True, checkpoint_num_layers=1)
TP2 = BF16 | dict(model_parallel_size=2, pipe_parallel_size=1, sequence_parallel=True)
CASES = {
    "tp1": {},
    "tp2_sp": TP2,
    "pp2": BF16 | dict(pipe_parallel_size=2),
    "tp1_resume": dict(load="checkpoints/tp1", iteration=2),
    "tp2_sp_resume": TP2 | dict(load="checkpoints/tp2_sp", iteration=2),
    "tp1_changed_beta": dict(load="checkpoints/tp1", iteration=2, xielu_beta=0.125),
    "tp1_changed_eps": dict(load="checkpoints/tp1", iteration=2, xielu_eps=-0.25),
    "tp1_missing_settings": dict(load="checkpoints/missing_fields", iteration=2),
}


def scalars(folder, config):
    layers = sorted(folder.glob("layer_*-model_*-model_states.pt"))
    files = layers or sorted(folder.glob("mp_rank_*_model_states.pt"))
    replicas = {}
    for path in files:
        state = torch.load(path, map_location="cpu")
        if layers:
            layer, rank = re.fullmatch(r"layer_(\d+)-model_(\d+)-model_states.pt", path.name).groups()
        else:
            rank = re.fullmatch(r"mp_rank_(\d+)_model_states.pt", path.name).group(1)
            layer, state = "", state["module"]
        for key, value in state.items():
            if key.endswith(("activation_func.alpha_p", "activation_func.alpha_n")):
                assert value.shape == (1,) and torch.isfinite(value).all(), (path, key, value)
                replicas.setdefault(f"{layer}/{key}", {})[int(rank)] = value.item()
    assert len(replicas) == 2 * config["num_layers"], (folder, replicas)
    for key, copies in replicas.items():
        assert set(copies) == set(range(config["model_parallel_size"])), (key, copies)
        assert len(set(copies.values())) == 1, (key, copies)
    return {key: copies[0] for key, copies in replicas.items()}


def train(name, overrides, completed):
    config = BASE | overrides | {"save": f"checkpoints/{name}"}
    if name == "tp1_missing_settings":
        folder = Path(config["load"]) / "global_step2"
        shutil.copytree("checkpoints/tp1/global_step2", folder)
        path = folder / "mp_rank_00_model_states.pt"
        state = torch.load(path, map_location="cpu")
        for key in ("xielu_beta", "xielu_eps"):
            del state["args"][key]
        torch.save(state, path)
        del state
    path = OUT / f"{name}.yml"
    path.write_text(yaml.safe_dump(config))
    log = OUT / f"{name}.log"
    with log.open("w") as stream:
        status = subprocess.run([sys.executable, "deepy.py", "train.py", str(path)],
                                stdout=stream, stderr=subprocess.STDOUT, timeout=420)
    output = log.read_text()
    rows = STEP.findall(output)
    expected_error = {
        "tp1_changed_beta": "xielu_beta value from checkpoint (0.5) is not equal to the currently set argument value (0.125).",
        "tp1_changed_eps": "xielu_eps value from checkpoint (-1e-06) is not equal to the currently set argument value (-0.25).",
        "tp1_missing_settings": "xIELU checkpoint is missing required argument xielu_beta.",
    }
    if name in expected_error:
        message = expected_error[name]
        assert status.returncode != 0 and message in output, log
        assert not rows and not (Path(config["save"]) / "global_step3").exists(), log
        return {"rejected_before_step_3": True, "error": message}
    assert status.returncode == 0, f"trainer returned {status.returncode}; see {log.name}"
    start = config.get("iteration", 0)
    assert [int(row[0]) for row in rows] == list(range(start + 1, 4)), rows
    assert all(int(n) == 3 and math.isfinite(float(loss)) and int(skipped) == int(nan) == 0
               for _, n, loss, skipped, nan in rows), rows
    losses = [float(row[2]) for row in rows]
    checkpoints = Path(config["save"])
    final = scalars(checkpoints / "global_step3", config)
    record = dict(losses=losses, final_scalars=final)
    if not start:
        initial = scalars(checkpoints / "global_step0", config)
        history = [scalars(checkpoints / f"global_step{i}", config) for i in (1, 2)] + [final]
        assert all(step.keys() == initial.keys() for step in history)
        assert all(any(step[k] != initial[k] for step in history) for k in initial), (initial, history)
        return record | {"initial_scalars": initial, "scalars_by_step": history}
    original = completed[Path(config["load"]).name]
    record.update(max_alpha_difference=max(abs(final[k] - original["final_scalars"][k]) for k in final),
                  loss_difference=losses[-1] - original["losses"][-1])
    assert record["max_alpha_difference"] == 0 and record["loss_difference"] == 0, record
    return record


if __name__ == "__main__":
    completed = {}
    failed = {}
    for name in sys.argv[1:] or CASES:
        print(f"Starting {name}", flush=True)
        try:
            completed[name] = train(name, CASES[name], completed)
            print(name, json.dumps(completed[name]), flush=True)
        except Exception as error:
            failed[name] = str(error)
            traceback.print_exc()
        (OUT / "summary.json").write_text(json.dumps({"completed": completed, "failed": failed}, indent=2) + "\n")
    sys.exit(bool(failed))
