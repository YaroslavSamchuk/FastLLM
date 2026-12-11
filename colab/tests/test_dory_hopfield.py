"""CPU unit tests for Dual-Channel Hopfield modules, AxisNormLoRA, Gate 0, and trainer."""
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
import dory_lora as dl  # noqa: E402
import export_gguf as eg  # noqa: E402
import forecast_ccu as fc  # noqa: E402
import build_dataset as bd  # noqa: E402
import local_code_agent as lca  # noqa: E402
import prepare_smoke_triplets as pst  # noqa: E402
import rlvr_grpo as rg  # noqa: E402
import train_dory_hopfield as tdh  # noqa: E402
import validate_triplets as vt  # noqa: E402


class _TinyDoryStub(nn.Module):
    def __init__(self, vocab: int = 64, d_dory: int = 32):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_dory)
        with torch.no_grad():
            self.emb.weight.copy_(dh.l2_norm_fp32(self.emb.weight))

    def get_input_embeddings(self):
        return self.emb


class _TinyAttentionStub(nn.Module):
    def __init__(self, d: int = 32):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.g_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        g = torch.sigmoid(self.g_proj(x))
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(attn * g)


class _TinyMLPStub(nn.Module):
    def __init__(self, d: int = 32):
        super().__init__()
        self.gate_proj = nn.Linear(d, d * 2, bias=False)
        self.up_proj = nn.Linear(d, d * 2, bias=False)
        self.down_proj = nn.Linear(d * 2, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyLayerStub(nn.Module):
    def __init__(self, d: int = 32):
        super().__init__()
        self.self_attn = _TinyAttentionStub(d)
        self.mlp = _TinyMLPStub(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = dh.l2_norm_fp32(x + self.self_attn(x))
        return dh.l2_norm_fp32(x + self.mlp(x))


class _TinyBackboneStub(nn.Module):
    def __init__(self, config, d: int = 32):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, d)
        with torch.no_grad():
            self.embed_tokens.weight.copy_(dh.l2_norm_fp32(self.embed_tokens.weight))
        self.layers = nn.ModuleList([_TinyLayerStub(d) for _ in range(3)])

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, position_ids=None, use_cache=False):
        h = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        h = self.layers[0](h)
        for _ in range(int(self.config.n_recurrent_loops)):
            h = self.layers[1](h)
        h = self.layers[2](h)
        return h


class _TinyDoryCausalStub(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 32):
        super().__init__()
        self.config = type(
            "Cfg",
            (),
            {"vocab_size": vocab, "hidden_size": d, "n_input_layers": 1, "n_recurrent_layers": 1, "n_recurrent_loops": 2},
        )()
        self.model = _TinyBackboneStub(self.config, d=d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, labels=None, use_cache=False):
        h = self.model(input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=use_cache)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
        return type("Out", (), {"logits": logits, "loss": loss})()


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, text: str, add_special_tokens: bool = False):
        ids = [3 + (ord(ch) % 50) for ch in text[:48]] or [3]
        return {"input_ids": ids}


def test_hopfield_refine_dedup_and_mask():
    torch.manual_seed(0)
    q = torch.tensor([1.0, 0.0, 0.0, 0.0])
    keys = torch.tensor([
        [0.90, 0.435, 0.0, 0.0],
        [0.89, 0.455, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    valid_mask = torch.tensor([True, True, True, False])
    rrf = torch.tensor([0.05, 0.04, 0.02, 0.0])
    xi, p = dh.hopfield_refine(q, keys, valid_mask=valid_mask, rrf_scores=rrf)
    assert torch.isclose(xi.norm(), torch.tensor(1.0), atol=1e-5)
    assert p[1].item() == 0.0
    assert p[3].item() == 0.0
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
    include_mem = torch.tensor([True, False])

    embeds, attn, pos, labels, _ = dh.assemble_dual_channel_batch(
        model, proj, prefix_ids, prefix_mask, suffix_ids, suffix_mask, suffix_labels,
        hv, hp, qv, is_empty, include_mem,
    )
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


def test_axis_norm_lora_merge_and_lr_groups(tmp_path: Path):
    torch.manual_seed(9)
    model = _TinyDoryCausalStub(vocab=64, d=32)
    proj = dh.HopfieldResamplerProjector(d_enc=16, d_res=32, d_dory=32, n_cand=4, n_mem=4)
    replaced = dl.apply_axis_norm_lora(model, r=4, lora_alpha=8.0)
    assert len(replaced) == 3 * 8

    for mod in model.modules():
        if isinstance(mod, dl.AxisNormLinearLoRA):
            with torch.no_grad():
                mod.lora_B.normal_(std=0.05)

    groups = {g["tag"]: g for g in dl.build_optimizer_param_groups(proj, model, base_lr=1e-4, recurrent_lr_mult=0.25)}
    assert groups["proj_no_decay"]["weight_decay"] == 0.0
    assert groups["lora_recurrent"]["lr"] == 2.5e-5
    assert groups["lora_std"]["lr"] == 1e-4

    ckpt = dl.save_adapter_checkpoint(tmp_path / "adapter.pt", proj, model, None, {"step": 5})
    assert ckpt.stat().st_size < 1_000_000

    x = torch.randint(1, 64, (2, 8))
    model.eval()
    with torch.no_grad():
        logits_unmerged = model(input_ids=x).logits

    dl.merge_axis_norm_lora(model)
    o_w = model.model.layers[1].self_attn.o_proj.weight
    q_w = model.model.layers[1].self_attn.q_proj.weight
    assert torch.allclose(o_w.norm(dim=0), torch.ones(o_w.shape[1]), atol=1e-5)
    assert torch.allclose(q_w.norm(dim=1), torch.ones(q_w.shape[0]), atol=1e-5)

    with torch.no_grad():
        logits_merged = model(input_ids=x).logits
    assert torch.allclose(logits_unmerged, logits_merged, atol=1e-5)


def test_gate0_and_smoke_training_phases(tmp_path: Path):
    torch.manual_seed(11)
    cfg = json.loads((COLAB_DIR / "config.json").read_text(encoding="utf-8"))
    model = _TinyDoryCausalStub(vocab=64, d=32)
    proj = dh.HopfieldResamplerProjector(d_enc=16, d_res=32, d_dory=32, n_cand=30, n_mem=4)

    gate0 = tdh.run_gate0(
        model,
        proj,
        seq_len=64,
        batch_size=1,
        warmup_steps=1,
        bench_steps=2,
        available_ccu=199.0,
        live_rate=4.13,
        config=cfg,
        device=torch.device("cpu"),
    )
    assert gate0["gate0_ce_parity_pass"] is True
    assert gate0["gate0_ce_parity_abs_diff"] < 1e-4
    assert gate0["measured_training_tokens_per_sec"] > 0

    tr_path, va_path, pool_path = pst.generate_smoke_dataset(tmp_path / "smoke", n_train=12, n_val=6, d_enc=16)
    tok = _FakeTokenizer()
    train_ds = tdh.TripletJsonlDataset(tr_path, tok, pool_path, d_enc=16, max_seq_len=128)
    val_ds = tdh.TripletJsonlDataset(va_path, tok, pool_path, d_enc=16, max_seq_len=128)
    guard = tdh.CCUBudgetGuard(199.0, 4.13, phase_cap_ccu=25.0, config=cfg)

    p1 = tdh.train_phase(
        "phase1",
        model,
        proj,
        train_ds,
        val_ds,
        checkpoint_dir=tmp_path / "ckpts",
        budget_guard=guard,
        device=torch.device("cpu"),
        target_tokens=60,
        micro_batch_size=2,
        grad_accum_steps=2,
    )
    assert p1["steps"] >= 1
    assert Path(p1["checkpoint"]).is_file()
    assert p1["gate4"] is not None

    p2 = tdh.train_phase(
        "phase2",
        model,
        proj,
        train_ds,
        val_ds,
        checkpoint_dir=tmp_path / "ckpts",
        budget_guard=guard,
        device=torch.device("cpu"),
        target_tokens=60,
        micro_batch_size=2,
        grad_accum_steps=2,
        resume_ckpt=Path(p1["checkpoint"]),
    )
    assert p2["steps"] >= 1
    assert p2["tokens_seen"] >= 60

    model_resumed = _TinyDoryCausalStub(vocab=64, d=32)
    proj_resumed = dh.HopfieldResamplerProjector(d_enc=16, d_res=32, d_dory=32, n_cand=30, n_mem=4)
    p2_cont = tdh.train_phase(
        "phase2",
        model_resumed,
        proj_resumed,
        train_ds,
        val_ds,
        checkpoint_dir=tmp_path / "ckpts",
        budget_guard=guard,
        device=torch.device("cpu"),
        target_tokens=p2["tokens_seen"] + 60,
        micro_batch_size=2,
        grad_accum_steps=2,
        resume_ckpt=Path(p2["checkpoint"]),
    )
    assert p2_cont["steps"] > p2["steps"]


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


def test_build_dataset_no_leakage_and_bm25(tmp_path: Path):
    toks = bd.tokenize_code_bm25("getUserID_v2")
    assert "getuserid_v2" in toks
    assert "user" in toks

    repo_dir = tmp_path / "sample_repo"
    repo_dir.mkdir()
    for i in range(6):
        (repo_dir / f"mod_{i}.py").write_text(
            f"def func_{i}(x):\n    '''Helper function {i} for Dory Hopfield cache eviction.'''\n    return x + {i}\n",
            encoding="utf-8",
        )
    out_dir = tmp_path / "ds_out"
    summary = bd.build_dataset(
        [repo_dir],
        out_dir,
        embedder_name="hash",
        d_enc=32,
        val_ratio=0.33,
        allow_hash_fallback=True,
    )
    assert summary["train_rows"] > 0 and summary["val_rows"] > 0
    tr_docs = {json.loads(ln)["source_document"] for ln in (out_dir / "train_triplets.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()}
    va_docs = {json.loads(ln)["source_document"] for ln in (out_dir / "val_triplets.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()}
    assert tr_docs.isdisjoint(va_docs)

    ds = tdh.TripletJsonlDataset(out_dir / "train_triplets.jsonl", _FakeTokenizer(), out_dir / "vector_pool.npy", d_enc=32, max_seq_len=128)
    item = ds[0]
    assert item["cand_vecs"].shape == (30, 32)
    assert (out_dir / "imatrix_code.txt").is_file()


def test_export_gguf_drive_copy_priority(tmp_path: Path):
    src = tmp_path / "src"
    dst = tmp_path / "drive_exports"
    src.mkdir()
    proj = src / "hopfield_projector_bf16.pt"
    q5 = src / "dory-hopfield-q5_k_m.gguf"
    proj.write_bytes(b"proj" * 64)
    q5.write_bytes(b"gguf" * 64)
    copied = eg.copy_what_fits_to_drive(
        {"PROJECTOR_BF16": str(proj), "GGUF_Q5_K_M": str(q5)},
        dst,
        reserve_gib=0.0,
    )
    assert len(copied) == 2
    assert (dst / "dory-hopfield-q5_k_m.gguf").is_file()


def test_code_quality_symbol_graph_and_rlvr(tmp_path: Path):
    good = "def solve_kv(x: int) -> int:\n    y = x * 2\n    z = y + 1\n    a = z - 3\n    b = a + 4\n    c = b * 2\n    d = c + 5\n    return d\n"
    bad = "// auto-generated\nx = 1\n"
    assert bd.is_high_signal_code(good, max_stars=10, min_stars=3) is True
    assert bd.is_high_signal_code(good, max_stars=1, min_stars=3) is False
    assert bd.is_high_signal_code(bad) is False

    # Symbol graph + local agent multi-file retrieval
    repo = tmp_path / "mini_repo"
    repo.mkdir()
    (repo / "defs.py").write_text("def special_hopfield_kernel(q, k):\n    return q @ k.T\n" + ("    pass\n" * 6), encoding="utf-8")
    (repo / "caller.py").write_text("from defs import special_hopfield_kernel\ndef run_step(q, k):\n    return special_hopfield_kernel(q, k)\n" + ("    pass\n" * 6), encoding="utf-8")
    ctx = lca.retrieve_repo_context(repo, "special_hopfield_kernel", top_k=2)
    assert "special_hopfield_kernel" in ctx

    # RLVR sandbox scoring & GRPO advantages
    assert rg.verify_python_with_tests("```python\ndef add(a, b):\n    return a + b\n```", "assert add(2, 3) == 5") == 1.0
    assert rg.verify_python_with_tests("def add(a, b):\n    return a - b", "assert add(2, 3) == 5") == 0.2
    assert rg.verify_python_with_tests("def broken(", "assert True") == 0.0
    adv = rg.compute_grpo_advantages([1.0, 0.2, 0.2, 0.0])
    assert adv[0].item() > 0.0 and adv[3].item() < 0.0
