"""Chrono v4.2 — First-Class `ChronoHybridAutogradBridge` & FP16 Safety Primitives.

Lets users accelerate 90–97% of FLOPs (Transformer / TCN / ConvNeXt / MLP backbones) inside
a flat-arena `cudaGraph` / `hipGraph` GPU engine while keeping arbitrary domain-specific
geometric / physics / IK / custom loss heads in PyTorch autograd across ONE clean
double-buffered pinned DMA or zero-copy CUDA pointer boundary (`h_out` / `dh_out`), with
optional FP16 input staging and overflow-safe `safe_softplus`.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable

import numpy as np


def safe_softplus(x: Any, threshold: float = 20.0) -> Any:
    """Overflow-safe Softplus (`x > threshold` linear tail).

    Prevents the `exp(x)/(1 + exp(x)) -> Inf/Inf = NaN` backward explosion observed on
    FP16 / DirectML / mixed-precision barrier losses for `x > 88.7`.
    Works transparently on both NumPy arrays and PyTorch tensors.
    """
    if type(x).__module__.startswith("torch"):
        import torch
        import torch.nn.functional as F

        return torch.where(x > threshold, x, F.softplus(x.clamp(max=threshold)))
    arr = np.asarray(x, dtype=np.float32)
    return np.where(arr > threshold, arr, np.log1p(np.exp(np.minimum(arr, threshold)))).astype(np.float32)


@dataclass
class HybridStepStats:
    backbone_fwd_ms: float = 0.0
    head_fwd_bwd_ms: float = 0.0
    backbone_bwd_ms: float = 0.0
    dma_bytes: int = 0
    loss_value: float = 0.0


class ChronoHybridAutogradBridge:
    """Bridges a fast GPU flat-arena backbone with an external PyTorch autograd head.

    Protocol (zero `2N` per-tensor PCIe sync cliffs — ONE boundary transfer per step!):
      1. `backbone_fwd(x)` executes on GPU (flat VRAM arena + graph capture) and produces
         the compact latent tensor `h_out` (optionally staged as FP16 -> FP32).
      2. If head runs on GPU CUDA/ROCm, `h_out` crosses **zero-copy**; if head runs on
         CPU (e.g. exact FP32 geometric FK/IK on Windows AMD without DirectML), `h_out`
         crosses via a single reusable double-buffered pinned host tensor (`pin_memory=True`).
      3. External PyTorch `head_loss_fn(h_leaf, target)` runs exact FP32 autograd (`loss.backward()`)
         producing `dh_out = h_leaf.grad`.
      4. `backbone_bwd(dh_out)` injects `dh_out` back into the GPU backbone in ONE transfer
         and executes the fused GPU backward + AdamW graph step.
    """

    def __init__(
        self,
        backbone_fwd: Callable[[Any], Any],
        backbone_bwd: Callable[[Any], None],
        head_loss_fn: Callable[[Any, Any], Any],
        head_optimizer: Any | None = None,
        *,
        head_device: str = "cpu",
        stage_fp16_inputs: bool = False,
        grad_clip_norm: float | None = None,
    ) -> None:
        self.backbone_fwd = backbone_fwd
        self.backbone_bwd = backbone_bwd
        self.head_loss_fn = head_loss_fn
        self.head_optimizer = head_optimizer
        self.head_device = head_device
        self.stage_fp16_inputs = bool(stage_fp16_inputs)
        self.grad_clip_norm = grad_clip_norm
        self._pinned_slots: list[Any] = [None, None]
        self._slot_idx: int = 0
        self.step_count: int = 0

    def _to_head_leaf(self, h_out: Any) -> tuple[Any, int]:
        import torch

        slot = self._slot_idx & 1
        self._slot_idx ^= 1

        if isinstance(h_out, np.ndarray):
            h_contig = np.ascontiguousarray(h_out, dtype=np.float32)
            t = torch.from_numpy(h_contig).to(self.head_device)
            leaf = t.detach().requires_grad_(True)
            return leaf, int(h_contig.nbytes)

        # PyTorch tensor from GPU backbone
        if str(h_out.device).startswith(self.head_device):
            leaf = h_out.detach().to(torch.float32).requires_grad_(True)
            return leaf, 0

        if self.head_device == "cpu" and h_out.is_cuda:
            buf = self._pinned_slots[slot]
            if buf is None or buf.shape != h_out.shape or buf.dtype != torch.float32:
                buf = torch.empty(h_out.shape, dtype=torch.float32, pin_memory=True)
                self._pinned_slots[slot] = buf
            buf.copy_(h_out.detach().to(torch.float32), non_blocking=False)
            leaf = buf.detach().clone().requires_grad_(True)
            return leaf, int(buf.numel() * 4)

        leaf = h_out.detach().to(device=self.head_device, dtype=torch.float32).requires_grad_(True)
        return leaf, int(leaf.numel() * 4)

    def step(self, x_batch: Any, target: Any, head_params: Any | None = None) -> HybridStepStats:
        """Execute one complete hybrid forward + head autograd + backbone backward step."""
        import torch

        x_in = x_batch
        if self.stage_fp16_inputs:
            if isinstance(x_batch, np.ndarray) and x_batch.dtype != np.float16:
                x_in = np.ascontiguousarray(x_batch, dtype=np.float16)
            elif type(x_batch).__module__.startswith("torch") and x_batch.dtype != torch.float16:
                x_in = x_batch.to(torch.float16).contiguous()

        t0 = time.perf_counter()
        h_out = self.backbone_fwd(x_in)
        t1 = time.perf_counter()

        h_leaf, dma_fwd = self._to_head_leaf(h_out)
        if self.head_optimizer is not None:
            self.head_optimizer.zero_grad(set_to_none=True)

        loss = self.head_loss_fn(h_leaf, target)
        loss.backward()

        if self.grad_clip_norm is not None and head_params is not None:
            torch.nn.utils.clip_grad_norm_(head_params, float(self.grad_clip_norm))
        if self.head_optimizer is not None:
            self.head_optimizer.step()

        dh = h_leaf.grad
        if dh is None:
            raise RuntimeError("ChronoHybridAutogradBridge: head_loss_fn did not produce gradients for h_out")
        t2 = time.perf_counter()

        dh_back: Any
        dma_bwd = 0
        if isinstance(h_out, np.ndarray):
            dh_back = np.ascontiguousarray(dh.detach().cpu().numpy(), dtype=np.float32)
            dma_bwd = int(dh_back.nbytes)
        elif hasattr(h_out, "device") and h_out.device != dh.device:
            dh_back = dh.detach().to(device=h_out.device, dtype=h_out.dtype, non_blocking=True)
            dma_bwd = int(dh.numel() * dh.element_size())
        else:
            dh_back = dh.detach()

        self.backbone_bwd(dh_back)
        t3 = time.perf_counter()
        self.step_count += 1

        return HybridStepStats(
            backbone_fwd_ms=(t1 - t0) * 1e3,
            head_fwd_bwd_ms=(t2 - t1) * 1e3,
            backbone_bwd_ms=(t3 - t2) * 1e3,
            dma_bytes=dma_fwd + dma_bwd,
            loss_value=float(loss.detach().item()),
        )
