# BF16 xIELU outputs differ between Apertus v1 pretraining and Hugging Face Transformers

With the published `beta=0.5` and identical learned alpha parameters, the Transformers Python implementation gives a different xIELU output from the Apertus v1 training code. A single negative input reproduces it. [Apertus v1 architecture, §2.1](https://arxiv.org/html/2509.14233v1#S2.SS1)

The Python fallback has used this operation order since the original Apertus integration. [Transformers PR #39381](https://github.com/huggingface/transformers/pull/39381)

The negative branch uses the same mathematical formula with different floating-point operations. Writing `t = expm1(min(x, eps))`, the training code evaluates `n*t - n*x + beta*x`. Transformers evaluates `(t - x)*n + beta*x`. The outputs already differ when both expressions run eagerly. The training code also compiles this expression on PyTorch 2.2 and newer, which affects rounding again. [Megatron training expression](https://github.com/swiss-ai/Megatron-LM/blob/0dfda571ffffebc5529cecd7fb9ac9819c7a24a1/megatron/training/activations.py#L11-L15) · [Training compiler selection](https://github.com/swiss-ai/Megatron-LM/blob/0dfda571ffffebc5529cecd7fb9ac9819c7a24a1/megatron/core/jit.py#L7-L10) · [Transformers v4.56.2](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/activations.py#L240-L247) · [Swiss AI Transformers fork](https://github.com/swiss-ai/transformers/blob/46d849f242250819ec330e7d636592a82b72db62/src/transformers/activations.py#L281-L288)

### Reproducer

This uses both implementations' default beta and epsilon and shares the same alpha tensors. Calling `_xielu_python` selects the Transformers Python path explicitly. No model download is needed.

```python
import torch
import torch.nn.functional as F
from transformers.activations import XIELUActivation

def training_expr(x, p, n, eps):
    t = torch.expm1(torch.minimum(x, eps))
    return torch.where(x > 0, p * x * x + 0.5 * x, n * t - n * x + 0.5 * x)

hf = XIELUActivation(dtype=torch.bfloat16).cuda()
x = torch.tensor([-2.0], dtype=torch.bfloat16, device="cuda", requires_grad=True)
p = F.softplus(hf.alpha_p)
n = 0.5 + F.softplus(hf.alpha_n)

for name, y in [
    ("training, eager", training_expr(x, p, n, hf.eps)),
    ("training, compiled", torch.compile(training_expr)(x, p, n, hf.eps)),
    ("Transformers, Python", hf._xielu_python(x)),
]:
    (dx,) = torch.autograd.grad(y, x)
    print(name, y.item(), dx.item())
```

### Observed results

NVIDIA H100 PCIe, PyTorch `2.3.0a0+ebedce2`, CUDA 12.3, xIELU Python implementation from Transformers `v4.56.2`.

| Implementation | Output at `x = -2` | Input gradient |
| --- | ---: | ---: |
| Training expression, eager control | -0.08984375 | -0.19140625 |
| Training expression, compiled | -0.0908203125 | -0.1923828125 |
| Transformers, Python | -0.0859375 | -0.19140625 |

There is a second difference for custom beta values. Megatron keeps beta as a Python float. Transformers creates a tensor in the activation dtype, so a configured `0.4` becomes `0.400390625` in BF16. The published `0.5` is exactly representable, which isolates the expression and execution-mode differences in the example above. [Megatron constructor](https://github.com/swiss-ai/Megatron-LM/blob/0dfda571ffffebc5529cecd7fb9ac9819c7a24a1/megatron/training/activations.py#L33-L45) · [Transformers constructor](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/activations.py#L197-L212)

What degree of numerical agreement should users expect from the HF Python path when loading the released Apertus weights? If the target is pretraining parity, could the two implementations share the negative-branch operation order and a BF16 forward/backward regression test with an agreed tolerance for compiled execution?
