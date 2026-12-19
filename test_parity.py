"""Compare the tagged Transformers Python activation and its backward pass."""
import importlib.util

import pytest
import torch

from megatron.model.activations import XIELU


spec = importlib.util.spec_from_file_location("transformers.xielu_reference", "/results/hf_activations.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


def compare(device, dtype, beta, round_beta=False):
    eps = -1e-6
    native = XIELU(beta=beta, eps=eps, dtype=dtype).to(device)
    hf = reference.XIELUActivation(beta=beta, eps=eps, dtype=dtype).to(device)
    hf.load_state_dict({**hf.state_dict(), **native.state_dict()})
    if round_beta:
        native.beta = hf.beta.item()
    generator = torch.Generator().manual_seed(1234)
    values = torch.randn(2048, generator=generator)
    values[:7] = torch.tensor([-300.0, -2.0, 2 * eps, eps, eps / 2, 0, 1e-7])
    values = values.to(device=device, dtype=dtype)
    upstream = torch.randn(values.shape, generator=generator).to(values)

    def evaluate(module, forward):
        x = values.detach().clone().requires_grad_()
        y = forward(x)
        grads = torch.autograd.grad(y, (x, module.alpha_p, module.alpha_n), upstream)
        return y.detach(), *grads

    actual = evaluate(native, native)
    expected = evaluate(hf, hf._xielu_python)
    discrepancies = {}
    for name, a, b in zip(("output", "input_grad", "alpha_p_grad", "alpha_n_grad"), actual, expected):
        assert a.dtype == b.dtype == dtype
        assert torch.isfinite(a).all() and torch.isfinite(b).all(), name
        if not torch.equal(a, b):
            discrepancies[name] = {"elements": (a != b).sum().item(),
                                   "max_absolute_error": (a.float() - b.float()).abs().max().item()}
    assert not discrepancies, discrepancies


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("beta", [0.5, 0.4])
def test_outputs_and_gradients(device, dtype, beta):
    compare(device, dtype, beta)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rounded_beta_control(device, dtype):
    compare(device, dtype, beta=0.4, round_beta=True)
