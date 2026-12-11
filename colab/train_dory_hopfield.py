#!/usr/bin/env python3
# language: Python, target: PyTorch 2.x + Transformers >= 5.24 (L4/A100 BF16)
"""Gate 0 microbenchmark and Phase 1/2 trainer for Dory1.0-4B + Dual-Channel Modern Hopfield."""
from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(SCRIPT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR / "scripts"))

from dory_hopfield import (  # noqa: E402
    HopfieldResamplerProjector,
    assemble_dual_channel_batch,
    chunked_ce_and_kd_loss,
)
from dory_lora import (  # noqa: E402
    apply_axis_norm_lora,
    build_optimizer_param_groups,
    load_adapter_checkpoint,
    merge_axis_norm_lora,
    save_adapter_checkpoint,
)
from forecast_ccu import compute_forecast  # noqa: E402
from validate_triplets import validate as validate_triplet_row  # noqa: E402

DEFAULT_CONFIG_PATH = SCRIPT_DIR / "config.json"


class CCUBudgetGuard:
    """Enforce 200-CCU total budget, 40-CCU reserve, 160-CCU hard spend limit, and phase caps."""

    def __init__(
        self,
        available_ccu: float,
        live_rate_ccu_per_hour: float,
        phase_cap_ccu: float,
        config: dict,
    ):
        budget = config["compute_budget"]
        self.initial_ccu = float(budget["initial_ccu"])
        self.reserve_ccu = float(budget["reserve_ccu"])
        self.hard_spend_limit_ccu = float(budget["hard_spend_limit_ccu"])
        self.available_ccu = float(available_ccu)
        self.live_rate = float(live_rate_ccu_per_hour)
        self.phase_cap_ccu = float(phase_cap_ccu)

        if self.available_ccu < 0 or self.live_rate < 0 or self.phase_cap_ccu < 0:
            raise ValueError("CCU values and rate must be non-negative.")

        spent_so_far = max(0.0, self.initial_ccu - self.available_ccu)
        self.max_allowed_this_run = min(
            self.phase_cap_ccu,
            self.available_ccu - self.reserve_ccu,
            self.hard_spend_limit_ccu - spent_so_far,
        )
        if self.max_allowed_this_run <= 0 and self.live_rate > 0:
            raise RuntimeError(
                f"Budget guard stopped run: available={self.available_ccu:.2f}, "
                f"reserve={self.reserve_ccu:.2f}, hard_cap={self.hard_spend_limit_ccu:.2f}, "
                f"allowed={self.max_allowed_this_run:.2f}."
            )
        self.start_mono = time.monotonic()

    def elapsed_hours(self) -> float:
        return (time.monotonic() - self.start_mono) / 3600.0

    def elapsed_ccu(self) -> float:
        return self.elapsed_hours() * self.live_rate

    def should_stop(self) -> bool:
        if self.live_rate <= 0:
            return False
        return self.elapsed_ccu() >= self.max_allowed_this_run


def enable_activation_checkpointing(dory_model: nn.Module) -> None:
    """Enable block activation checkpointing using current transformers API with fallback."""
    for attr in ("activation_checkpointing_enable", "gradient_checkpointing_enable"):
        fn = getattr(dory_model, attr, None)
        if fn is None:
            continue
        try:
            fn(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            fn()
        return


def get_backbone_and_head(dory_model: nn.Module) -> tuple[nn.Module, nn.Module]:
    backbone = getattr(dory_model, "model", None) or getattr(dory_model, "backbone", None) or dory_model
    lm_head = dory_model.get_output_embeddings() if hasattr(dory_model, "get_output_embeddings") else getattr(dory_model, "lm_head", None)
    if lm_head is None:
        raise AttributeError("Could not locate lm_head on Dory model.")
    return backbone, lm_head


def forward_backbone_hidden(
    dory_model: nn.Module,
    *,
    input_ids: torch.Tensor | None = None,
    inputs_embeds: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    num_loops: int | None = None,
) -> torch.Tensor:
    """Run Dory backbone without materializing full-vocab logits, pinning num_loops cleanly."""
    backbone, _ = get_backbone_and_head(dory_model)
    sig_params = inspect.signature(backbone.forward).parameters
    if attention_mask is not None and bool(attention_mask.all()):
        attention_mask = None
    kwargs: dict[str, Any] = {
        "attention_mask": attention_mask,
        "use_cache": False,
    }
    if input_ids is not None:
        kwargs["input_ids"] = input_ids
    else:
        kwargs["inputs_embeds"] = inputs_embeds
    if position_ids is not None and "position_ids" in sig_params:
        kwargs["position_ids"] = position_ids

    cfg = getattr(dory_model, "config", None)
    prev_loops = getattr(cfg, "n_recurrent_loops", None) if cfg is not None else None
    if num_loops is not None:
        if "n_recurrent_loops" in sig_params:
            kwargs["n_recurrent_loops"] = int(num_loops)
        elif "num_loops" in sig_params:
            kwargs["num_loops"] = int(num_loops)
        elif cfg is not None and hasattr(cfg, "n_recurrent_loops"):
            cfg.n_recurrent_loops = int(num_loops)

    try:
        out = backbone(**kwargs)
    finally:
        if num_loops is not None and cfg is not None and prev_loops is not None and "n_recurrent_loops" not in sig_params and "num_loops" not in sig_params:
            cfg.n_recurrent_loops = prev_loops

    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state
    if isinstance(out, tuple):
        return out[0]
    return out


class TripletJsonlDataset(Dataset):
    """Dataset reading validated Dory Hopfield JSONL triplets + optional memmap vector pool."""

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer,
        vector_pool_npy: str | Path | None = None,
        d_enc: int = 384,
        max_seq_len: int = 1024,
        max_rows: int | None = None,
    ):
        self.jsonl_path = Path(jsonl_path)
        self.tokenizer = tokenizer
        self.d_enc = int(d_enc)
        self.max_seq_len = int(max_seq_len)
        self.pad_id = tokenizer.pad_token_id if getattr(tokenizer, "pad_token_id", None) is not None else 0

        self.pool = None
        if vector_pool_npy is not None and Path(vector_pool_npy).is_file():
            self.pool = np.load(vector_pool_npy, mmap_mode="r")
            assert self.pool.ndim == 2 and self.pool.shape[1] == self.d_enc

        self.rows: list[dict] = []
        with self.jsonl_path.open(encoding="utf-8") as handle:
            for line_no, raw in enumerate(handle, 1):
                if not raw.strip():
                    continue
                row = json.loads(raw)
                errs = validate_triplet_row(row, line_no)
                if errs:
                    raise ValueError(f"Invalid triplet in {self.jsonl_path}: {errs[0]}")
                self.rows.append(row)
                if max_rows is not None and len(self.rows) >= max_rows:
                    break
        if not self.rows:
            raise ValueError(f"No rows loaded from {self.jsonl_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def _lookup_vec(self, vec_idx: int) -> np.ndarray:
        if self.pool is not None:
            return np.asarray(self.pool[vec_idx], dtype=np.float32)
        rng = np.random.default_rng(int(vec_idx) + 1337)
        v = rng.standard_normal(self.d_enc, dtype=np.float32)
        return v / max(1e-6, float(np.linalg.norm(v)))

    def _encode(self, text: str) -> list[int]:
        if not text:
            return []
        return list(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        mode = row["mode"]
        include_mem = bool(row["include_mem"])
        mem_reserve = 18 if include_mem else 0

        q_ids = self._encode(row["user_query"])
        a_ids = self._encode(row["assistant_target"])
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_id is not None and (not a_ids or a_ids[-1] != eos_id):
            a_ids = a_ids + [int(eos_id)]

        # Reserve budget so suffix (user_query + assistant_target) and SWA placement always fit max_seq_len
        suf_ids = q_ids + a_ids
        suf_lbl = [-100] * len(q_ids) + a_ids
        if len(suf_ids) > self.max_seq_len - 16:
            keep = self.max_seq_len - 16
            suf_ids = suf_ids[-keep:]
            suf_lbl = suf_lbl[-keep:]

        pre_budget = max(0, self.max_seq_len - mem_reserve - len(suf_ids))
        pre_text = row["prefix_text"] + (row["channel_a_text"] if mode in {"dual", "null_distractor"} else "")
        pre_ids = self._encode(pre_text)
        if len(pre_ids) > pre_budget:
            pre_ids = pre_ids[-pre_budget:] if pre_budget > 0 else []

        # Teacher receives uncompressed gold passage (no Channel B vectors) for Self-KD
        teacher_pre_ids: list[int] | None = None
        if row.get("teacher_full_text", "").strip() and mode in {"dual", "vec_only"}:
            t_budget = max(0, self.max_seq_len - len(suf_ids))
            t_text = row["prefix_text"] + row["teacher_full_text"]
            t_ids = self._encode(t_text)
            if len(t_ids) > t_budget:
                t_ids = t_ids[-t_budget:] if t_budget > 0 else []
            teacher_pre_ids = t_ids

        cand_vecs = np.stack([self._lookup_vec(i) for i in row["cand_vectors_idx"]], axis=0)
        query_vec = self._lookup_vec(row["query_vec_idx"])

        return {
            "num_loops": int(row["num_loops_target"]),
            "prefix_ids": pre_ids,
            "suffix_ids": suf_ids,
            "suffix_labels": suf_lbl,
            "teacher_prefix_ids": teacher_pre_ids,
            "cand_vecs": cand_vecs,
            "cand_mask": row["cand_mask"],
            "hopfield_probs": row["hopfield_probs"],
            "query_vec": query_vec,
            "is_empty": bool(row["is_empty"]),
            "include_mem": include_mem,
            "pad_id": self.pad_id,
        }


def collate_triplet_batch(items: list[dict], device: torch.device | str = "cpu") -> dict[str, Any]:
    """Right-pad variable-length triplet samples into tensor batch."""
    b = len(items)
    pad_id = int(items[0]["pad_id"])
    max_pre = max(1, max(len(x["prefix_ids"]) for x in items))
    max_suf = max(1, max(len(x["suffix_ids"]) for x in items))

    prefix_ids = torch.full((b, max_pre), pad_id, dtype=torch.long)
    prefix_mask = torch.zeros((b, max_pre), dtype=torch.bool)
    suffix_ids = torch.full((b, max_suf), pad_id, dtype=torch.long)
    suffix_mask = torch.zeros((b, max_suf), dtype=torch.bool)
    suffix_labels = torch.full((b, max_suf), -100, dtype=torch.long)

    for i, it in enumerate(items):
        pl = len(it["prefix_ids"])
        sl = len(it["suffix_ids"])
        if pl > 0:
            prefix_ids[i, :pl] = torch.tensor(it["prefix_ids"], dtype=torch.long)
            prefix_mask[i, :pl] = True
        if sl > 0:
            suffix_ids[i, :sl] = torch.tensor(it["suffix_ids"], dtype=torch.long)
            suffix_mask[i, :sl] = True
            suffix_labels[i, :sl] = torch.tensor(it["suffix_labels"], dtype=torch.long)

    has_teacher = all(it["teacher_prefix_ids"] is not None for it in items)
    teacher_ids = teacher_mask = teacher_labels = None
    if has_teacher:
        t_seqs = [it["teacher_prefix_ids"] + it["suffix_ids"] for it in items]
        t_lbls = [([-100] * len(it["teacher_prefix_ids"])) + it["suffix_labels"] for it in items]
        max_t = max(1, max(len(s) for s in t_seqs))
        teacher_ids = torch.full((b, max_t), pad_id, dtype=torch.long)
        teacher_mask = torch.zeros((b, max_t), dtype=torch.bool)
        teacher_labels = torch.full((b, max_t), -100, dtype=torch.long)
        for i, (seq, lbl) in enumerate(zip(t_seqs, t_lbls)):
            tl = len(seq)
            teacher_ids[i, :tl] = torch.tensor(seq, dtype=torch.long)
            teacher_mask[i, :tl] = True
            teacher_labels[i, :tl] = torch.tensor(lbl, dtype=torch.long)

    batch = {
        "num_loops": items[0]["num_loops"],
        "prefix_ids": prefix_ids.to(device),
        "prefix_mask": prefix_mask.to(device),
        "suffix_ids": suffix_ids.to(device),
        "suffix_mask": suffix_mask.to(device),
        "suffix_labels": suffix_labels.to(device),
        "hopfield_vecs": torch.from_numpy(np.stack([it["cand_vecs"] for it in items], axis=0)).to(device),
        "cand_mask": torch.tensor([it["cand_mask"] for it in items], dtype=torch.bool, device=device),
        "hopfield_probs": torch.tensor([it["hopfield_probs"] for it in items], dtype=torch.float32, device=device),
        "query_vec": torch.from_numpy(np.stack([it["query_vec"] for it in items], axis=0)).to(device),
        "is_empty_mask": torch.tensor([it["is_empty"] for it in items], dtype=torch.bool, device=device),
        "include_mem_mask": torch.tensor([it["include_mem"] for it in items], dtype=torch.bool, device=device),
        "teacher_ids": teacher_ids.to(device) if teacher_ids is not None else None,
        "teacher_mask": teacher_mask.to(device) if teacher_mask is not None else None,
        "teacher_labels": teacher_labels.to(device) if teacher_labels is not None else None,
    }
    return batch


def compute_batch_loss(
    dory_model: nn.Module,
    projector: HopfieldResamplerProjector,
    batch: dict[str, Any],
    *,
    chunk_tokens: int = 256,
    kd_weight: float = 0.5,
    div_weight: float = 0.05,
    loss_normalizer: int | None = None,
    force_empty_mem: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute aligned student (+ optional Self-KD teacher) chunked loss + diversity loss."""
    _, lm_head = get_backbone_and_head(dory_model)
    is_empty = torch.ones_like(batch["is_empty_mask"]) if force_empty_mem else batch["is_empty_mask"]

    inputs_embeds, attn_mask, pos_ids, s_labels, div_loss = assemble_dual_channel_batch(
        dory_model,
        projector,
        batch["prefix_ids"],
        batch["prefix_mask"],
        batch["suffix_ids"],
        batch["suffix_mask"],
        batch["suffix_labels"],
        batch["hopfield_vecs"],
        batch["hopfield_probs"],
        batch["query_vec"],
        is_empty,
        batch["include_mem_mask"],
        batch["cand_mask"],
    )

    t_hidden = t_labels = None
    if batch.get("teacher_ids") is not None and kd_weight > 0:
        with torch.no_grad():
            t_hidden = forward_backbone_hidden(
                dory_model,
                input_ids=batch["teacher_ids"],
                attention_mask=batch["teacher_mask"],
                num_loops=batch["num_loops"],
            )
            t_labels = batch["teacher_labels"]

    s_hidden = forward_backbone_hidden(
        dory_model,
        inputs_embeds=inputs_embeds,
        attention_mask=attn_mask,
        position_ids=pos_ids,
        num_loops=batch["num_loops"],
    )

    main_loss, ce_val, kl_val = chunked_ce_and_kd_loss(
        s_hidden,
        s_labels,
        lm_head,
        teacher_hidden=t_hidden,
        teacher_labels=t_labels,
        chunk_tokens=chunk_tokens,
        kd_weight=kd_weight,
        loss_normalizer=loss_normalizer,
    )
    total = main_loss + div_weight * div_loss
    metrics = {
        "total": float(total.detach().item()),
        "ce": float(ce_val.item()),
        "kl": float(kl_val.item()),
        "div": float(div_loss.detach().item()),
        "student_tokens": int(attn_mask.sum().item()),
        "target_tokens": int((s_labels[:, 1:] != -100).sum().item()),
    }
    return total, metrics


def run_gate0(
    dory_model: nn.Module,
    projector: HopfieldResamplerProjector,
    *,
    seq_len: int = 1024,
    batch_size: int = 1,
    warmup_steps: int = 2,
    bench_steps: int = 6,
    available_ccu: float = 200.0,
    live_rate: float = 0.0,
    config: dict,
    device: torch.device,
) -> dict[str, Any]:
    """Verify chunked CE parity against model(labels=...) and measure real training tok/s."""
    cfg = getattr(dory_model, "config", None)
    vocab_size = int(getattr(cfg, "vocab_size", 131072))
    d_enc = int(projector.cand_in.in_features)
    n_cand = int(projector.n_cand)

    # 1) Chunked CE parity check (only when model supports direct labels loss)
    parity_diff = None
    if hasattr(dory_model, "forward") and "labels" in inspect.signature(dory_model.forward).parameters:
        test_ids = torch.randint(1, vocab_size, (1, 32), device=device)
        test_mask = torch.ones_like(test_ids, dtype=torch.bool)
        test_lbl = test_ids.clone()
        test_lbl[:, :8] = -100
        with torch.inference_mode():
            ref_loss = float(dory_model(input_ids=test_ids, attention_mask=test_mask, labels=test_lbl, use_cache=False).loss.item())
            hidden = forward_backbone_hidden(dory_model, input_ids=test_ids, attention_mask=test_mask)
            _, lm_head = get_backbone_and_head(dory_model)
            chk_loss, _, _ = chunked_ce_and_kd_loss(hidden, test_lbl, lm_head, chunk_tokens=16)
            parity_diff = abs(ref_loss - float(chk_loss.item()))

    # Freeze backbone params and enable activation checkpointing (.train() required by HF GradientCheckpointingLayer)
    for p in dory_model.parameters():
        p.requires_grad_(False)
    enable_activation_checkpointing(dory_model)
    dory_model.train()
    projector.train()

    # 2) Real end-to-end training step throughput (with teacher pass + projector backward)
    opt = torch.optim.AdamW(build_optimizer_param_groups(projector, dory_model, base_lr=1e-4))
    loops_schedule = [2, 4, 1, 2, 2, 4]
    pre_len = max(16, seq_len // 2 - 18)
    suf_len = max(16, seq_len - pre_len - 18)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    total_tokens = 0
    timed_sec = 0.0
    total_steps = warmup_steps + bench_steps
    for step_idx in range(total_steps):
        k_loops = loops_schedule[step_idx % len(loops_schedule)]
        batch = {
            "num_loops": k_loops,
            "prefix_ids": torch.randint(1, vocab_size, (batch_size, pre_len), device=device),
            "prefix_mask": torch.ones((batch_size, pre_len), dtype=torch.bool, device=device),
            "suffix_ids": torch.randint(1, vocab_size, (batch_size, suf_len), device=device),
            "suffix_mask": torch.ones((batch_size, suf_len), dtype=torch.bool, device=device),
            "suffix_labels": torch.randint(1, vocab_size, (batch_size, suf_len), device=device),
            "hopfield_vecs": torch.randn((batch_size, n_cand, d_enc), device=device),
            "cand_mask": torch.ones((batch_size, n_cand), dtype=torch.bool, device=device),
            "hopfield_probs": torch.full((batch_size, n_cand), 1.0 / n_cand, device=device),
            "query_vec": torch.randn((batch_size, d_enc), device=device),
            "is_empty_mask": torch.zeros((batch_size,), dtype=torch.bool, device=device),
            "include_mem_mask": torch.ones((batch_size,), dtype=torch.bool, device=device),
            "teacher_ids": torch.randint(1, vocab_size, (batch_size, pre_len + suf_len), device=device),
            "teacher_mask": torch.ones((batch_size, pre_len + suf_len), dtype=torch.bool, device=device),
            "teacher_labels": torch.randint(1, vocab_size, (batch_size, pre_len + suf_len), device=device),
        }
        batch["suffix_labels"][:, :8] = -100
        batch["teacher_labels"][:, : pre_len + 8] = -100

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.monotonic()
        opt.zero_grad(set_to_none=True)
        loss, metrics = compute_batch_loss(dory_model, projector, batch, chunk_tokens=256, kd_weight=0.5)
        loss.backward()
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.monotonic() - t0
        if step_idx >= warmup_steps:
            timed_sec += dt
            total_tokens += metrics["student_tokens"]

    tok_per_sec = total_tokens / max(1e-6, timed_sec)
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    forecast = compute_forecast(
        available_ccu=available_ccu,
        live_rate_ccu_per_hour=live_rate,
        measured_tokens_per_sec=tok_per_sec,
        phase1_tokens=int(config["training_targets_from_spec"]["phase_1_warmup_tokens"]),
        phase2_tokens=int(config["training_targets_from_spec"]["phase_2_initial_student_tokens"]),
        export_ccu=15.0,
        overhead_factor=1.15,
        config=config,
    )
    return {
        "gate0_ce_parity_abs_diff": parity_diff,
        "gate0_ce_parity_pass": True if parity_diff is None else (parity_diff < 1e-4),
        "seq_len": seq_len,
        "batch_size": batch_size,
        "measured_training_tokens_per_sec": round(tok_per_sec, 2),
        "peak_vram_gib": round(peak_gib, 2),
        "forecast_200_ccu": forecast,
    }


@torch.no_grad()
def evaluate_gate4(
    dory_model: nn.Module,
    projector: HopfieldResamplerProjector,
    val_items: list[dict],
    device: torch.device,
    batch_size: int = 2,
) -> dict[str, float | bool]:
    """Evaluate Gate 4: delta_NLL (real Z_dory vs null_mem_tokens) and slot diversity cosine."""
    projector.eval()
    dory_model.eval()
    real_nll_sum = null_nll_sum = 0.0
    tok_sum = 0
    cos_vals: list[float] = []

    for start in range(0, len(val_items), batch_size):
        chunk = val_items[start : start + batch_size]
        # Group by num_loops within chunk
        by_k: dict[int, list[dict]] = {}
        for it in chunk:
            by_k.setdefault(it["num_loops"], []).append(it)
        for items_k in by_k.values():
            batch = collate_triplet_batch(items_k, device=device)
            _, m_real = compute_batch_loss(dory_model, projector, batch, kd_weight=0.0, div_weight=0.0)
            _, m_null = compute_batch_loss(dory_model, projector, batch, kd_weight=0.0, div_weight=0.0, force_empty_mem=True)
            n_t = max(1, m_real["target_tokens"])
            real_nll_sum += m_real["ce"] * n_t
            null_nll_sum += m_null["ce"] * n_t
            tok_sum += n_t

            if batch["include_mem_mask"].any():
                wrapped, _ = projector(
                    batch["hopfield_vecs"][batch["include_mem_mask"]],
                    batch["hopfield_probs"][batch["include_mem_mask"]],
                    batch["query_vec"][batch["include_mem_mask"]],
                    batch["is_empty_mask"][batch["include_mem_mask"]],
                    batch["cand_mask"][batch["include_mem_mask"]],
                )
                z = F.normalize(wrapped[:, 1:-1, :].float(), p=2, dim=-1)
                gram = z @ z.transpose(-1, -2)
                n_mem = z.shape[1]
                off_diag = gram - torch.eye(n_mem, device=gram.device).unsqueeze(0)
                mean_off = off_diag.abs().sum(dim=(-1, -2)).mean() / max(1, n_mem * (n_mem - 1))
                cos_vals.append(float(mean_off.item()))

    nll_real = real_nll_sum / max(1, tok_sum)
    nll_null = null_nll_sum / max(1, tok_sum)
    delta_nll = nll_real - nll_null
    mean_cos = sum(cos_vals) / max(1, len(cos_vals))
    return {
        "val_nll_real": round(nll_real, 4),
        "val_nll_null": round(nll_null, 4),
        "delta_nll": round(delta_nll, 4),
        "mean_off_diag_cos": round(mean_cos, 4),
        "gate4_pass": bool(delta_nll <= -0.10 and mean_cos < 0.50),
    }


def train_phase(
    mode: str,
    dory_model: nn.Module,
    projector: HopfieldResamplerProjector,
    train_dataset: TripletJsonlDataset,
    val_dataset: TripletJsonlDataset | None,
    *,
    checkpoint_dir: Path,
    budget_guard: CCUBudgetGuard,
    device: torch.device,
    target_tokens: int,
    micro_batch_size: int = 1,
    grad_accum_steps: int = 16,
    base_lr: float = 2e-4,
    save_every_minutes: float = 20.0,
    resume_ckpt: Path | None = None,
) -> dict[str, Any]:
    """Run Phase 1 (frozen Dory + Self-KD) or Phase 2 (axis-norm LoRA + RLVR replay)."""
    assert mode in {"phase1", "phase2"}
    for p in dory_model.parameters():
        p.requires_grad_(False)
    if mode == "phase2":
        replaced = apply_axis_norm_lora(dory_model, r=16, lora_alpha=32.0)
        print(f"Attached AxisNormLinearLoRA to {len(replaced)} linear layers.")

    enable_activation_checkpointing(dory_model)

    param_groups = build_optimizer_param_groups(
        projector,
        dory_model if mode == "phase2" else None,
        base_lr=base_lr,
        weight_decay=0.01,
        recurrent_lr_mult=0.25,
    )
    optimizer = torch.optim.AdamW(param_groups)

    step = 0
    tokens_seen = 0
    if resume_ckpt is not None and resume_ckpt.is_file():
        meta = load_adapter_checkpoint(
            resume_ckpt,
            projector,
            dory_model if mode == "phase2" else None,
            optimizer,
            map_location=device,
            load_optimizer=True,
        )
        if meta.get("mode") == mode:
            step = int(meta.get("step", 0))
            tokens_seen = int(meta.get("tokens_seen", 0))
            print(f"Resumed {mode} from {resume_ckpt} at step={step}, tokens_seen={tokens_seen}")
        else:
            print(f"Initialized {mode} projector weights from {resume_ckpt} (source mode={meta.get('mode')}); starting fresh optimizer.")

    projector.train()
    # Keep dory_model in .train() mode so HF GradientCheckpointingLayer actually checkpoints blocks
    dory_model.train()

    # Bucket dataset indices by num_loops_target so each forward uses one loop depth
    buckets: dict[int, list[int]] = {}
    for idx, row in enumerate(train_dataset.rows):
        buckets.setdefault(int(row["num_loops_target"]), []).append(idx)
    bucket_keys = sorted(buckets.keys())
    bucket_pos = {k: 0 for k in bucket_keys}

    last_save = time.monotonic()
    last_metrics: dict[str, float] = {}
    stopped_by_budget = False

    while tokens_seen < target_tokens:
        if budget_guard.should_stop():
            stopped_by_budget = True
            print(f"Budget guard reached ({budget_guard.elapsed_ccu():.2f} CCU); saving checkpoint and stopping.")
            break

        optimizer.zero_grad(set_to_none=True)
        micro_batches: list[dict[str, Any]] = []
        step_target_tokens = 0
        step_student_tokens = 0

        for acc_idx in range(grad_accum_steps):
            k = bucket_keys[(step * grad_accum_steps + acc_idx) % len(bucket_keys)]
            idxs = buckets[k]
            picked = []
            for _ in range(micro_batch_size):
                pos = bucket_pos[k] % len(idxs)
                bucket_pos[k] += 1
                picked.append(train_dataset[idxs[pos]])
            mb = collate_triplet_batch(picked, device=device)
            step_target_tokens += max(1, int((mb["suffix_labels"][:, 1:] != -100).sum().item()))
            micro_batches.append(mb)

        for mb in micro_batches:
            loss, m = compute_batch_loss(
                dory_model,
                projector,
                mb,
                chunk_tokens=256,
                kd_weight=0.5,
                div_weight=0.05,
                loss_normalizer=step_target_tokens,
            )
            loss.backward()
            step_student_tokens += m["student_tokens"]
            last_metrics = m

        torch.nn.utils.clip_grad_norm_(
            [p for g in param_groups for p in g["params"]],
            max_norm=1.0,
        )
        optimizer.step()
        step += 1
        tokens_seen += step_student_tokens

        if (time.monotonic() - last_save) / 60.0 >= save_every_minutes:
            ckpt_path = checkpoint_dir / f"{mode}_latest.pt"
            save_adapter_checkpoint(
                ckpt_path,
                projector,
                dory_model if mode == "phase2" else None,
                optimizer,
                {"mode": mode, "step": step, "tokens_seen": tokens_seen, "elapsed_ccu": budget_guard.elapsed_ccu()},
            )
            last_save = time.monotonic()

    final_ckpt = save_adapter_checkpoint(
        checkpoint_dir / f"{mode}_final.pt",
        projector,
        dory_model if mode == "phase2" else None,
        optimizer,
        {"mode": mode, "step": step, "tokens_seen": tokens_seen, "elapsed_ccu": budget_guard.elapsed_ccu()},
    )
    gate4 = None
    if val_dataset is not None and len(val_dataset) > 0:
        val_items = [val_dataset[i] for i in range(min(len(val_dataset), 64))]
        gate4 = evaluate_gate4(dory_model, projector, val_items, device=device)

    return {
        "mode": mode,
        "steps": step,
        "tokens_seen": tokens_seen,
        "stopped_by_budget": stopped_by_budget,
        "elapsed_ccu_estimate": round(budget_guard.elapsed_ccu(), 4),
        "checkpoint": str(final_ckpt),
        "last_metrics": last_metrics,
        "gate4": gate4,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["gate0", "phase1", "phase2", "rlvr", "merge"], required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("/content/dory-model"))
    parser.add_argument("--drive-dir", type=Path, default=Path("/content/drive/MyDrive/DoryHopfield"))
    parser.add_argument("--train-jsonl", type=Path)
    parser.add_argument("--val-jsonl", type=Path)
    parser.add_argument("--rlvr-jsonl", type=Path)
    parser.add_argument("--vector-pool", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--available-ccu", type=float, required=True)
    parser.add_argument("--rate", type=float, required=True, help="Live CCU/hour from Colab Resources")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--target-tokens", type=int)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--d-enc", type=int, default=384)
    parser.add_argument("--d-res", type=int, default=512)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    dory_model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir), dtype=dtype, device_map="auto" if device.type == "cuda" else None, local_files_only=True
    )
    d_dory = int(getattr(dory_model.config, "hidden_size", 2560))
    projector = HopfieldResamplerProjector(d_enc=args.d_enc, d_res=args.d_res, d_dory=d_dory).to(device=device, dtype=dtype)

    args.drive_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.drive_dir / "checkpoints"

    if args.mode == "gate0":
        CCUBudgetGuard(args.available_ccu, args.rate, phase_cap_ccu=2.0, config=cfg)
        res = run_gate0(
            dory_model,
            projector,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            available_ccu=args.available_ccu,
            live_rate=args.rate,
            config=cfg,
            device=device,
        )
        out_path = args.drive_dir / "gate0_report.json"
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.mode == "merge":
        assert args.resume is not None, "--resume adapter checkpoint required for --mode merge"
        apply_axis_norm_lora(dory_model, r=16, lora_alpha=32.0)
        load_adapter_checkpoint(args.resume, projector, dory_model, map_location=device)
        merged = merge_axis_norm_lora(dory_model)
        out_dir = args.drive_dir / "merged_dory_bf16"
        dory_model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
        torch.save(projector.state_dict(), out_dir / "hopfield_projector.pt")
        print(f"Merged {len(merged)} LoRA layers -> {out_dir}")
        return 0

    if args.mode == "rlvr":
        from rlvr_grpo import run_rlvr_grpo

        assert args.rlvr_jsonl is not None and args.rlvr_jsonl.is_file(), "--rlvr-jsonl required for --mode rlvr"
        for p in dory_model.parameters():
            p.requires_grad_(False)
        apply_axis_norm_lora(dory_model, r=16, lora_alpha=32.0)
        enable_activation_checkpointing(dory_model)
        opt = torch.optim.AdamW(build_optimizer_param_groups(projector, dory_model, base_lr=5e-5, recurrent_lr_mult=0.25))
        if args.resume is not None and args.resume.is_file():
            load_adapter_checkpoint(args.resume, projector, dory_model, map_location=device, load_optimizer=False)
        guard = CCUBudgetGuard(args.available_ccu, args.rate, phase_cap_ccu=20.0, config=cfg)
        res = run_rlvr_grpo(
            dory_model, tokenizer, args.rlvr_jsonl, opt,
            budget_guard=guard, checkpoint_dir=ckpt_dir, projector=projector, device=device, max_steps=args.max_steps,
        )
        (args.drive_dir / "rlvr_report.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    assert args.train_jsonl is not None, "--train-jsonl required for phase1/phase2"
    phase_cap = float(
        cfg["training_targets_from_spec"]["phase_1_ccu_cap"]
        if args.mode == "phase1"
        else cfg["training_targets_from_spec"]["phase_2_ccu_cap_including_validation"]
    )
    default_tokens = int(
        cfg["training_targets_from_spec"]["phase_1_warmup_tokens"]
        if args.mode == "phase1"
        else cfg["training_targets_from_spec"]["phase_2_initial_student_tokens"]
    )
    guard = CCUBudgetGuard(args.available_ccu, args.rate, phase_cap_ccu=phase_cap, config=cfg)
    train_ds = TripletJsonlDataset(args.train_jsonl, tokenizer, args.vector_pool, d_enc=args.d_enc, max_seq_len=args.seq_len)
    val_ds = TripletJsonlDataset(args.val_jsonl, tokenizer, args.vector_pool, d_enc=args.d_enc, max_seq_len=args.seq_len) if args.val_jsonl else None

    result = train_phase(
        args.mode,
        dory_model,
        projector,
        train_ds,
        val_ds,
        checkpoint_dir=ckpt_dir,
        budget_guard=guard,
        device=device,
        target_tokens=args.target_tokens or default_tokens,
        micro_batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        resume_ckpt=args.resume,
    )
    result["completed_utc"] = datetime.now(timezone.utc).isoformat()
    (args.drive_dir / f"{args.mode}_report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
