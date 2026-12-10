# language: Python, target: PyTorch 2.x + Transformers >= 5.24 / Dory1.0-4B (L4/A100 BF16)
"""Axis-normalized LoRA wrappers, recurrent LR grouping, Gate 5 merge, and adapter-only checkpoints."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from dory_hopfield import normalize_axis_weight
except ImportError:
    from colab.dory_hopfield import normalize_axis_weight

# Verified axes from DoryForCausalLM.weight_specs() (Spec Section 1.1)
AXIS_0_MODULES = {"o_proj", "down_proj"}
AXIS_1_MODULES = {"q_proj", "k_proj", "v_proj", "g_proj", "gate_proj", "up_proj"}
DEFAULT_TARGET_MODULES = tuple(sorted(AXIS_0_MODULES | AXIS_1_MODULES))


def get_dory_norm_axis(module_name: str) -> int:
    """Return hypersphere normalization axis (0 for o_proj/down_proj, 1 for others)."""
    leaf = module_name.rsplit(".", 1)[-1]
    if leaf in AXIS_0_MODULES:
        return 0
    if leaf in AXIS_1_MODULES:
        return 1
    raise ValueError(f"Unknown Dory projection module {module_name!r} for axis normalization")


def is_recurrent_layer_name(module_name: str, config=None) -> bool:
    """Detect whether a named submodule belongs to Dory's shared recurrent block."""
    low = module_name.lower()
    if "recurrent" in low:
        return True
    # Physical layer index check when backbone stores a flat ModuleList of 72/36 layers
    n_in = getattr(config, "n_input_layers", None) if config is not None else None
    n_rec = getattr(config, "n_recurrent_layers", None) if config is not None else None
    if isinstance(n_in, int) and isinstance(n_rec, int):
        parts = module_name.split(".")
        for i, part in enumerate(parts):
            if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                idx = int(parts[i + 1])
                return n_in <= idx < (n_in + n_rec)
    return False


class AxisNormLinearLoRA(nn.Module):
    """LoRA wrapper computing F.linear(x, normalize_axis(W_0 + scale * B @ A, axis))."""

    def __init__(self, base_linear: nn.Linear, axis: int, r: int = 16, lora_alpha: float = 32.0, is_recurrent: bool = False):
        super().__init__()
        if not isinstance(base_linear, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(base_linear).__name__}")
        if axis not in (0, 1):
            raise ValueError(f"axis must be 0 or 1, got {axis}")
        self.base = base_linear
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.axis = axis
        self.r = int(r)
        self.lora_alpha = float(lora_alpha)
        self.scaling = self.lora_alpha / self.r
        self.is_recurrent = bool(is_recurrent)

        dev = base_linear.weight.device
        dt = base_linear.weight.dtype
        out_f, in_f = base_linear.weight.shape
        self.lora_A = nn.Parameter(torch.empty(self.r, in_f, device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros(out_f, self.r, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def effective_weight(self) -> torch.Tensor:
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        raw = self.base.weight.float() + delta
        return normalize_axis_weight(raw, self.axis).to(self.base.weight.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_eff = self.effective_weight().to(x.dtype)
        bias = self.base.bias.to(x.dtype) if self.base.bias is not None else None
        return F.linear(x, w_eff, bias)

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        """Return the base nn.Linear updated with axis-normalized merged weights."""
        self.base.weight.copy_(self.effective_weight())
        return self.base


def apply_axis_norm_lora(
    model: nn.Module,
    r: int = 16,
    lora_alpha: float = 32.0,
    target_modules: Iterable[str] = DEFAULT_TARGET_MODULES,
) -> list[str]:
    """Replace matching nn.Linear layers on Dory with AxisNormLinearLoRA wrappers."""
    targets = set(target_modules)
    cfg = getattr(model, "config", None)
    replaced: list[str] = []

    for full_name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        leaf = full_name.rsplit(".", 1)[-1]
        if leaf not in targets:
            continue
        parent_name = full_name.rsplit(".", 1)[0] if "." in full_name else ""
        parent = model.get_submodule(parent_name) if parent_name else model
        axis = get_dory_norm_axis(full_name)
        recurrent = is_recurrent_layer_name(full_name, config=cfg)
        wrapper = AxisNormLinearLoRA(mod, axis=axis, r=r, lora_alpha=lora_alpha, is_recurrent=recurrent)
        setattr(parent, leaf, wrapper)
        replaced.append(full_name)

    return replaced


def merge_axis_norm_lora(model: nn.Module) -> list[str]:
    """Merge all AxisNormLinearLoRA wrappers back into plain axis-normalized nn.Linear layers."""
    merged: list[str] = []
    for full_name, mod in list(model.named_modules()):
        if not isinstance(mod, AxisNormLinearLoRA):
            continue
        leaf = full_name.rsplit(".", 1)[-1]
        parent_name = full_name.rsplit(".", 1)[0] if "." in full_name else ""
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, leaf, mod.merge_to_linear())
        merged.append(full_name)
    return merged


def build_optimizer_param_groups(
    projector: nn.Module,
    dory_model: nn.Module | None,
    base_lr: float,
    weight_decay: float = 0.01,
    recurrent_lr_mult: float = 0.25,
) -> list[dict]:
    """
    Build AdamW parameter groups obeying Spec Section 3.3 & 4.2:
    - Exclude RMSNorm, rank_emb, slot_queries, null_mem_tokens, mem_start_emb, mem_end_emb, and 1D/bias params from weight_decay.
    - Apply recurrent_lr_mult (0.25x) to LoRA weights inside Dory's shared recurrent block.
    """
    no_decay_names = {
        "rank_emb",
        "slot_queries",
        "null_mem_tokens",
        "mem_start_emb",
        "mem_end_emb",
        "hopfield_bias_scale",
    }

    proj_decay, proj_no_decay = [], []
    for name, param in projector.named_parameters():
        if not param.requires_grad:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in no_decay_names or "norm" in name.lower() or param.ndim <= 1:
            proj_no_decay.append(param)
        else:
            proj_decay.append(param)

    lora_std, lora_rec = [], []
    if dory_model is not None:
        for mod_name, mod in dory_model.named_modules():
            if isinstance(mod, AxisNormLinearLoRA):
                target = lora_rec if mod.is_recurrent else lora_std
                for p in (mod.lora_A, mod.lora_B):
                    if p.requires_grad:
                        target.append(p)

    groups: list[dict] = []
    if proj_decay:
        groups.append({"params": proj_decay, "lr": base_lr, "weight_decay": weight_decay, "tag": "proj_decay"})
    if proj_no_decay:
        groups.append({"params": proj_no_decay, "lr": base_lr, "weight_decay": 0.0, "tag": "proj_no_decay"})
    if lora_std:
        groups.append({"params": lora_std, "lr": base_lr, "weight_decay": weight_decay, "tag": "lora_std"})
    if lora_rec:
        groups.append({"params": lora_rec, "lr": base_lr * recurrent_lr_mult, "weight_decay": weight_decay, "tag": "lora_recurrent"})
    return groups


def extract_adapter_state(projector: nn.Module, dory_model: nn.Module | None) -> dict[str, dict[str, torch.Tensor]]:
    """Collect only trainable projector + LoRA state dicts (~450 MB max, never frozen 8 GB weights)."""
    lora_state: dict[str, torch.Tensor] = {}
    if dory_model is not None:
        for mod_name, mod in dory_model.named_modules():
            if isinstance(mod, AxisNormLinearLoRA):
                lora_state[f"{mod_name}.lora_A"] = mod.lora_A.detach().cpu()
                lora_state[f"{mod_name}.lora_B"] = mod.lora_B.detach().cpu()
    proj_state = {k: v.detach().cpu() for k, v in projector.state_dict().items()}
    return {"projector": proj_state, "lora": lora_state}


def save_adapter_checkpoint(
    path: str | Path,
    projector: nn.Module,
    dory_model: nn.Module | None,
    optimizer: torch.optim.Optimizer | None,
    meta: dict,
) -> Path:
    """Atomically save adapter-only checkpoint to Drive/disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    payload = extract_adapter_state(projector, dory_model)
    payload["optimizer"] = optimizer.state_dict() if optimizer is not None else None
    payload["meta"] = meta
    torch.save(payload, tmp)
    tmp.replace(out)
    return out


def load_adapter_checkpoint(
    path: str | Path,
    projector: nn.Module,
    dory_model: nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
    load_optimizer: bool = True,
) -> dict:
    """Restore adapter-only checkpoint into projector, optional LoRA wrappers, and matching optimizer."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    projector.load_state_dict(payload["projector"], strict=True)
    if dory_model is not None and payload.get("lora"):
        lora_dict = payload["lora"]
        for mod_name, mod in dory_model.named_modules():
            if isinstance(mod, AxisNormLinearLoRA):
                a_key, b_key = f"{mod_name}.lora_A", f"{mod_name}.lora_B"
                if a_key in lora_dict and b_key in lora_dict:
                    with torch.no_grad():
                        mod.lora_A.copy_(lora_dict[a_key].to(mod.lora_A.device, dtype=mod.lora_A.dtype))
                        mod.lora_B.copy_(lora_dict[b_key].to(mod.lora_B.device, dtype=mod.lora_B.dtype))
    opt_state = payload.get("optimizer")
    if load_optimizer and optimizer is not None and opt_state is not None:
        if len(optimizer.param_groups) == len(opt_state.get("param_groups", [])):
            optimizer.load_state_dict(opt_state)
    return payload.get("meta", {})
