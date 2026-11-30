"""Where the networks run: one switch for the CPU (Mac), Apple's GPU (MPS) and an NVIDIA GPU (CUDA: a B200 of MIT Engaging now,
an H100 of CLAIX c23g later; the same code and wheels run on both).

    pick_device("auto")   CUDA when the machine has it, otherwise the CPU. This keeps the Mac runs on the CPU, as before.
    pick_device("mps")    Apple GPU, on request only (single precision only; slower than the CPU for small networks)
    ML_DEVICE=cuda        the environment variable replaces "auto" (the SLURM scripts set nothing: auto finds the B200 or H100)

Mixed precision (amp=True, CUDA only): the forward pass runs in bfloat16, the weights and the loss stay in float32.
bfloat16 keeps the exponent range of float32 and 8 bits of mantissa (about 3 digits), so no loss scaling is needed
(Micikevicius et al. 2018 describe the float16 form, which does need it). It halves the memory traffic of the gather and
scatter steps of the message passing. On the CPU the same switch works and is slower; it is there to test the path.
"""
from __future__ import annotations

import os
from contextlib import nullcontext

import torch

DEVICES = ("auto", "cuda", "mps", "cpu")


def pick_device(name: str | None = "auto") -> torch.device:
    name = (name or "auto").lower()
    if name == "auto":
        name = os.environ.get("ML_DEVICE", "auto").lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' asked for, but this PyTorch sees no NVIDIA GPU (torch.cuda.is_available() is False)")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("device 'mps' asked for, but this PyTorch has no Apple GPU backend")
    return torch.device(name)


def describe(dev: torch.device) -> str:
    """One line for the log and the metrics file: which hardware produced the numbers."""
    if dev.type == "cuda":
        i = dev.index or 0
        p = torch.cuda.get_device_properties(i)
        return f"cuda: {p.name}, {p.total_memory / 2 ** 30:.0f} GB, CUDA {torch.version.cuda}, torch {torch.__version__}"
    if dev.type == "mps":
        return f"mps: Apple GPU, torch {torch.__version__}"
    return f"cpu: {torch.get_num_threads()} threads, torch {torch.__version__}"


def autocast(dev: torch.device, amp: bool):
    """Context of the forward pass: bfloat16 when amp is on (CUDA, and the CPU for the tests), otherwise nothing."""
    if amp and dev.type in ("cuda", "cpu"):
        return torch.autocast(dev.type, dtype=torch.bfloat16)
    return nullcontext()


def peak_memory_gb(dev: torch.device) -> float | None:
    return torch.cuda.max_memory_allocated(dev) / 2 ** 30 if dev.type == "cuda" else None
