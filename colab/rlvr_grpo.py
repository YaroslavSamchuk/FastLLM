#!/usr/bin/env python3
# language: Python, target: PyTorch 2.x + Transformers >= 5.24 (L4/A100 BF16)
"""GRPO / Verifiable Coding RLVR post-training module (FrogNano / Guided-RLVR 2026)."""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(text: str) -> str:
    """Extract Python code block from markdown fence or return raw text."""
    m = _FENCE_RE.search(text)
    return m.group(1).strip() if m else text.strip()


def verify_python_with_tests(code: str, test_code: str, timeout_sec: float = 3.0) -> float:
    """Score generated Python code against unit tests in an isolated subprocess (1.0 pass, 0.2 syntax-ok, 0.0 fail)."""
    cleaned = extract_python_code(code)
    if not cleaned:
        return 0.0
    try:
        ast.parse(cleaned)
    except SyntaxError:
        return 0.0

    script = f"{cleaned}\n\n{test_code}\n"
    try:
        res = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        return 1.0 if res.returncode == 0 else 0.2
    except subprocess.TimeoutExpired:
        return 0.1
    except Exception:
        return 0.0


def compute_grpo_advantages(rewards: list[float]) -> torch.Tensor:
    """Group-relative normalized advantages A_i = (r_i - mean) / (std + 1e-4)."""
    t = torch.tensor(rewards, dtype=torch.float32)
    if t.numel() <= 1:
        return torch.zeros_like(t)
    std = t.std(unbiased=False)
    if float(std.item()) < 1e-6:
        return torch.zeros_like(t)
    return (t - t.mean()) / (std + 1e-4)


def run_rlvr_grpo(
    dory_model,
    tokenizer,
    tasks_jsonl: Path,
    optimizer: torch.optim.Optimizer,
    *,
    budget_guard,
    checkpoint_dir: Path,
    projector,
    device: torch.device,
    group_size: int = 4,
    max_new_tokens: int = 192,
    max_steps: int = 100,
) -> dict[str, Any]:
    """Run GRPO updates over verifiable coding tasks (prompt + test_code JSONL)."""
    from dory_lora import save_adapter_checkpoint
    from train_dory_hopfield import get_backbone_and_head

    tasks = [json.loads(ln) for ln in tasks_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not tasks:
        raise ValueError(f"No RLVR tasks found in {tasks_jsonl}")

    _, lm_head = get_backbone_and_head(dory_model)
    dory_model.train()
    step = 0
    reward_hist: list[float] = []

    for idx in range(max_steps):
        if budget_guard.should_stop():
            break
        task = tasks[idx % len(tasks)]
        prompt = str(task["prompt"])
        test_code = str(task["test_code"])

        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        p_ids = enc["input_ids"].to(device)
        p_len = p_ids.shape[1]

        dory_model.eval()
        with torch.inference_mode():
            rep_ids = p_ids.expand(group_size, -1)
            gen_ids = dory_model.generate(
                input_ids=rep_ids,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                use_cache=True,
            )

        completions = [tokenizer.decode(gen_ids[g, p_len:], skip_special_tokens=True) for g in range(group_size)]
        rewards = [verify_python_with_tests(c, test_code) for c in completions]
        reward_hist.append(sum(rewards) / len(rewards))
        adv = compute_grpo_advantages(rewards)
        if float(adv.abs().max().item()) < 1e-6:
            continue

        dory_model.train()
        optimizer.zero_grad(set_to_none=True)
        total_pg = torch.zeros((), device=device, dtype=torch.float32)

        for g in range(group_size):
            if abs(float(adv[g].item())) < 1e-6:
                continue
            seq = gen_ids[g : g + 1]
            if seq.shape[1] <= p_len + 1:
                continue
            backbone = getattr(dory_model, "model", None) or getattr(dory_model, "backbone", None) or dory_model
            out = backbone(input_ids=seq, use_cache=False)
            h = out.last_hidden_state if hasattr(out, "last_hidden_state") else (out[0] if isinstance(out, tuple) else out)
            comp_h = h[:, p_len - 1 : -1, :]
            comp_tgt = seq[:, p_len:]
            logits = lm_head(comp_h.squeeze(0)).float()
            log_probs = F.log_softmax(logits, dim=-1)
            tok_lp = log_probs.gather(-1, comp_tgt.squeeze(0).unsqueeze(-1)).squeeze(-1)
            pg_loss = -(adv[g].to(device) * tok_lp.mean()) / group_size
            pg_loss.backward()
            total_pg = total_pg + pg_loss.detach()

        torch.nn.utils.clip_grad_norm_(
            [p for grp in optimizer.param_groups for p in grp["params"]],
            max_norm=1.0,
        )
        optimizer.step()
        step += 1

    ckpt = save_adapter_checkpoint(
        checkpoint_dir / "rlvr_final.pt",
        projector,
        dory_model,
        optimizer,
        {"mode": "rlvr", "step": step, "elapsed_ccu": budget_guard.elapsed_ccu()},
    )
    return {
        "mode": "rlvr",
        "steps": step,
        "mean_reward": round(sum(reward_hist) / max(1, len(reward_hist)), 4),
        "checkpoint": str(ckpt),
        "elapsed_ccu_estimate": round(budget_guard.elapsed_ccu(), 4),
    }
