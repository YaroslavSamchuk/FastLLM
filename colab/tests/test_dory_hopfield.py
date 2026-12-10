"""CPU unit tests for Dual-Channel Hopfield modules, triplet validator, and 200-CCU forecaster."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

COLAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COLAB_DIR))
sys.path.insert(0, str(COLAB_DIR / "scripts"))

import dory_hopfield as dh  # noqa: E402
import forecast_ccu as fc  # noqa: E402
import validate_triplets as vt  # noqa: E402


class _TinyDoryStub(nn.Module):
    def __init__(self, vocab: int = 64, d_dory: int = 32):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_dory)
        with torch.no_grad():
            self.emb.weight.copy_(dh.l2_norm_fp32(self.emb.weight))

    def get_input_embeddings(self):
        return self.emb


def test_hopfield_refine_dedup_and_mask():
    torch.manual_seed(0)
    q = torch.tensor([1.0, 0.0, 0.0, 0.0])
    keys = torch.tensor([
        [0.90, 0.435, 0.0, 0.0],   # unique high match
        [0.89, 0.455, 0.0, 0.0],   # near duplicate of row 0 (> 0.92 cos)
        [0.0, 1.0, 0.0, 0.0],      # orthogonal valid
        [0.0, 0.0, 0.0, 0.0],      # masked padding
    ])
    valid_mask = torch.tensor([True, True, True, False])
    rrf = torch.tensor([0.05, 0.04, 0.02, 0.0])
    xi, p = dh.hopfield_refine(q, keys, valid_mask=valid_mask, rrf_scores=rrf)
    assert torch.isclose(xi.norm(), torch.tensor(1.0), atol=1e-5)
    assert p[1].item() == 0.0  # deduplicated
    assert p[3].item() == 0.0  # masked
    assert torch.isclose(p.sum(), torch.tensor(1.0), atol=1e-5)


def test_projector_unit_norm_and_no_nan_grads():
    torch.manual_seed(7)
    proj = dh.HopfieldResamplerProjector(d_enc=16, d_res=32, d_dory=64, n_cand=6, n_mem=4)
    hv = torch.randn(3, 6, 16)
    hp = torch.tensor([
        [0.5, 0.3, 0.2, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ])
    cm = torch.tensor([
        [True, True, True, False, False, False],
        [False, False, False, False, False, False],
        [True, False, False, False, False, False],
    ])
    qv = torch.randn(3, 16)
    is_empty = torch.tensor([False, True, False])

    wrapped, div_loss = proj(hv, hp, qv, is_empty, cm)
    assert wrapped.shape == (3, 6, 64)
    norms = wrapped.float().norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    assert torch.isfinite(div_loss)

    loss = wrapped.sum() + div_loss
    loss.backward()
    for name, param in proj.named_parameters():
        assert param.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad for {name}"


def test_assemble_dual_channel_batch_text_replay_zero_mem():
    torch.manual_seed(1)
    model = _TinyDoryStub(vocab=64, d_dory=32)
    proj = dh.HopfieldResamplerProjector(d_enc=16, d_res=32, d_dory=32, n_cand=4, n_mem=4)

    prefix_ids = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    prefix_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    suffix_ids = torch.tensor([[6, 7, 8], [9, 10, 0]])
    suffix_mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
    suffix_labels = torch.tensor([[-100, 7, 8], [-100, 10, -100]])

    hv = torch.randn(2, 4, 16)
    hp = torch.full((2, 4), 0.25)
    qv = torch.randn(2, 16)
    is_empty = torch.tensor([False, False])
    include_mem = torch.tensor([True, False])  # row 1 is pure text_replay

    embeds, attn, pos, labels, _ = dh.assemble_dual_channel_batch(
        model, proj, prefix_ids, prefix_mask, suffix_ids, suffix_mask, suffix_labels,
        hv, hp, qv, is_empty, include_mem,
    )
    # Row 0: 3 + (4+2) + 3 = 12 tokens; Row 1: 2 + 0 + 2 = 4 tokens (right-padded to 12)
    assert embeds.shape == (2, 12, 32)
    assert attn[0].sum().item() == 12
    assert attn[1].sum().item() == 4
    assert torch.equal(attn[1], torch.tensor([True] * 4 + [False] * 8))
    assert (labels[1] != -100).sum().item() == 1
    assert pos.shape == (2, 12)


def test_chunked_ce_and_kd_loss_matches_dense():
    torch.manual_seed(42)
    s_h = torch.randn(2, 10, 16, requires_grad=True)
    t_h = torch.randn(2, 12, 16)
    lm_w = torch.randn(23, 16)

    s_lbl = torch.full((2, 10), -100, dtype=torch.long)
    s_lbl[0, 4:9] = torch.tensor([1, 2, 3, 4, 5])
    s_lbl[1, 6:9] = torch.tensor([6, 7, 8])

    t_lbl = torch.full((2, 12), -100, dtype=torch.long)
    t_lbl[0, 6:11] = torch.tensor([1, 2, 3, 4, 5])
    t_lbl[1, 8:11] = torch.tensor([6, 7, 8])

    total, ce, kl = dh.chunked_ce_and_kd_loss(s_h, s_lbl, lm_w, t_h, t_lbl, chunk_tokens=3, kd_weight=0.5)

    # Dense reference
    sv = s_lbl[:, 1:] != -100
    tv = t_lbl[:, 1:] != -100
    s_logits = F.linear(s_h[:, :-1, :][sv], lm_w)
    t_logits = F.linear(t_h[:, :-1, :][tv], lm_w)
    ref_ce = F.cross_entropy(s_logits, s_lbl[:, 1:][sv], reduction="mean")
    ref_kl = F.kl_div(F.log_softmax(s_logits, -1), F.log_softmax(t_logits, -1), log_target=True, reduction="batchmean")
    ref_total = 0.5 * ref_ce + 0.5 * ref_kl

    assert torch.allclose(ce, ref_ce, atol=1e-5)
    assert torch.allclose(kl, ref_kl, atol=1e-5)
    assert torch.allclose(total, ref_total, atol=1e-5)
    total.backward()
    assert torch.isfinite(s_h.grad).all()


def test_validate_triplets_and_ccu_forecast():
    row = {
        "id": "uk_001",
        "mode": "dual",
        "num_loops_target": 2,
        "lang": "uk",
        "prefix_text": "sys",
        "channel_a_text": "def foo(): pass",
        "user_query": "Як працює foo?",
        "assistant_target": "Вона нічого не робить.",
        "teacher_full_text": "def foo(): pass",
        "cand_vectors_idx": list(range(30)),
        "cand_mask": [True] * 2 + [False] * 28,
        "hopfield_probs": [0.7, 0.3] + [0.0] * 28,
        "query_vec_idx": 99,
        "is_empty": False,
        "include_mem": True,
    }
    assert vt.validate(row, 1) == []

    bad_dual = dict(row, channel_a_text="")
    assert vt.validate(bad_dual, 2)

    cfg = json.loads((COLAB_DIR / "config.json").read_text(encoding="utf-8"))
    f_ok = fc.compute_forecast(198.0, 2.0, 800.0, 15_000_000, 45_000_000, 15.0, 1.15, cfg)
    assert f_ok["fits_200_ccu_budget"] is True
    assert f_ok["total_projected_spend_ccu"] <= 160.0

    f_over = fc.compute_forecast(198.0, 13.1, 800.0, 15_000_000, 45_000_000, 15.0, 1.15, cfg)
    assert f_over["fits_200_ccu_budget"] is False
