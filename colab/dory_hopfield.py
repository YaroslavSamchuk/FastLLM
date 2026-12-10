# language: Python, target: PyTorch 2.x + Transformers >= 5.24 / NeMo AutoModel (A100/L4 BF16)
"""Dual-Channel Modern Hopfield Memory & Resampler reference module (Spec v2.2)."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def l2_norm_fp32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Strict unit-hypersphere projection in FP32 to prevent BF16 norm drift."""
    return F.normalize(x.float(), p=2, dim=-1, eps=eps).to(x.dtype)


def normalize_axis_weight(weight: torch.Tensor, axis: int, eps: float = 1e-6) -> torch.Tensor:
    """Axis-aware unit-hypersphere normalization matching DoryForCausalLM.weight_specs()."""
    if axis not in (0, 1, -1):
        raise ValueError(f"Unsupported normalization axis {axis}; expected 0 or 1/-1")
    return F.normalize(weight.float(), p=2, dim=axis, eps=eps).to(weight.dtype)


def hopfield_refine(
    query: torch.Tensor,
    keys: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    rrf_scores: torch.Tensor | None = None,
    betas: tuple[float, ...] = (8.0, 16.0, 32.0),
    anchor_alpha: float = 0.35,
    rrf_lambda: float = 0.35,
    dedup_cos_thresh: float = 0.92,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Query-anchored, deduplicated Continuous Modern Hopfield update."""
    q = F.normalize(query.float(), p=2, dim=-1, eps=1e-6)
    k = F.normalize(keys.float(), p=2, dim=-1, eps=1e-6)
    m_len = k.shape[0]
    mask = (
        valid_mask.to(device=k.device, dtype=torch.bool).clone()
        if valid_mask is not None
        else torch.ones(m_len, dtype=torch.bool, device=k.device)
    )

    if m_len > 1:
        sim = k @ k.T
        idx = torch.arange(m_len, device=k.device)
        for i in range(m_len):
            if not mask[i]:
                continue
            dup = (sim[i] > dedup_cos_thresh) & (idx > i)
            mask[dup] = False

    if not mask.any():
        return q, torch.zeros(m_len, device=k.device, dtype=torch.float32)

    attn_mask = torch.full((m_len,), float("-inf"), device=k.device, dtype=torch.float32).masked_fill(mask, 0.0)
    xi = q
    for beta in betas:
        logits = beta * (k @ xi) + attn_mask
        probs = F.softmax(logits, dim=-1)
        m_vec = probs @ k
        if m_vec.norm() < 1e-6:
            xi = q
        else:
            xi = F.normalize((1.0 - anchor_alpha) * m_vec + anchor_alpha * q, p=2, dim=-1, eps=1e-6)

    p_hop = F.softmax(betas[-1] * (k @ xi) + attn_mask, dim=-1)

    if rrf_scores is not None:
        rrf_f = rrf_scores.to(device=k.device, dtype=torch.float32)
        valid_vals = rrf_f[mask]
        std = valid_vals.std(unbiased=False).clamp_min(1e-6)
        z_rrf = torch.where(mask, (rrf_f - valid_vals.mean()) / std, torch.zeros_like(rrf_f))
        p_final = F.softmax(torch.log(p_hop.clamp_min(1e-8)) + rrf_lambda * z_rrf + attn_mask, dim=-1)
    else:
        p_final = p_hop

    return xi, p_final


class LeanResamplerBlock(nn.Module):
    """Single Pre-RMSNorm CrossAttn + Slot SelfAttn + SwiGLU block with per-head Hopfield bias."""

    def __init__(self, d_res: int = 512, n_heads: int = 8):
        super().__init__()
        assert d_res % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_res // n_heads

        self.norm_q = nn.RMSNorm(d_res)
        self.norm_kv = nn.RMSNorm(d_res)
        self.q_proj = nn.Linear(d_res, d_res, bias=False)
        self.k_proj = nn.Linear(d_res, d_res, bias=False)
        self.v_proj = nn.Linear(d_res, d_res, bias=False)
        self.out_proj = nn.Linear(d_res, d_res, bias=False)

        self.norm_sa = nn.RMSNorm(d_res)
        self.sa_qkv = nn.Linear(d_res, 3 * d_res, bias=False)
        self.sa_out = nn.Linear(d_res, d_res, bias=False)

        hidden_mlp = ((int(d_res * 8 / 3) + 63) // 64) * 64
        self.norm_mlp = nn.RMSNorm(d_res)
        self.w_gate = nn.Linear(d_res, hidden_mlp, bias=False)
        self.w_up = nn.Linear(d_res, hidden_mlp, bias=False)
        self.w_down = nn.Linear(hidden_mlp, d_res, bias=False)

        self.hopfield_bias_scale = nn.Parameter(torch.ones(n_heads))

    def forward(
        self,
        slots: torch.Tensor,
        memory_bank: torch.Tensor,
        cand_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        b, lm, d = slots.shape
        lc = memory_bank.shape[1]

        qn = self.norm_q(slots)
        kvn = self.norm_kv(memory_bank)
        q = self.q_proj(qn).view(b, lm, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kvn).view(b, lc, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kvn).view(b, lc, self.n_heads, self.head_dim).transpose(1, 2)

        attn_bias = None
        if cand_bias is not None:
            # Mask -inf AFTER scaling finite values so autograd never evaluates 0.0 * (-inf) = NaN.
            valid = torch.isfinite(cand_bias)
            safe_bias = torch.where(valid, cand_bias, 0.0).to(q.dtype)
            scaled = self.hopfield_bias_scale.to(q.dtype)[None, :, None, None] * safe_bias[:, None, None, :]
            attn_bias = torch.where(valid[:, None, None, :], scaled, float("-inf"))

        ca_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        slots = slots + self.out_proj(ca_out.transpose(1, 2).contiguous().view(b, lm, d))

        h = self.norm_sa(slots)
        qkv = self.sa_qkv(h).view(b, lm, 3, self.n_heads, self.head_dim)
        sq, sk, sv = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        sa_out = F.scaled_dot_product_attention(sq, sk, sv)
        slots = slots + self.sa_out(sa_out.transpose(1, 2).contiguous().view(b, lm, d))

        hm = self.norm_mlp(slots)
        slots = slots + self.w_down(F.silu(self.w_gate(hm)) * self.w_up(hm))
        return slots


class HopfieldResamplerProjector(nn.Module):
    """Lean 1-block (~6.04M params at d_res=512) bridge compressing Top-N_cand Hopfield candidates."""

    def __init__(self, d_enc: int = 384, d_res: int = 512, d_dory: int = 2560, n_cand: int = 30, n_mem: int = 16):
        super().__init__()
        self.n_cand = n_cand
        self.n_mem = n_mem
        self.d_res = d_res
        self.cand_in = nn.Linear(d_enc, d_res, bias=False)
        self.query_cond = nn.Linear(d_enc, d_res, bias=False)
        self.rank_emb = nn.Parameter(torch.randn(1, n_cand, d_res) * 0.1)

        slots_init = torch.empty(n_mem, d_res)
        nn.init.orthogonal_(slots_init)
        self.slot_queries = nn.Parameter((F.normalize(slots_init, dim=-1) * math.sqrt(d_res)).unsqueeze(0))

        self.block = LeanResamplerBlock(d_res=d_res, n_heads=8)
        self.final_norm = nn.RMSNorm(d_res)
        self.to_dory = nn.Linear(d_res, d_dory, bias=False)

        self.null_mem_tokens = nn.Parameter(l2_norm_fp32(torch.randn(1, n_mem, d_dory)))
        self.mem_start_emb = nn.Parameter(l2_norm_fp32(torch.randn(1, 1, d_dory)))
        self.mem_end_emb = nn.Parameter(l2_norm_fp32(torch.randn(1, 1, d_dory)))

    def forward(
        self,
        hopfield_vecs: torch.Tensor,
        hopfield_probs: torch.Tensor,
        query_vec: torch.Tensor,
        is_empty_mask: torch.Tensor,
        cand_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (wrapped_mem_tokens [B, N_mem+2, d_dory], diversity_loss scalar)."""
        b, nc, _ = hopfield_vecs.shape
        assert nc <= self.n_cand
        w_dtype = self.to_dory.weight.dtype
        out = l2_norm_fp32(self.null_mem_tokens).to(w_dtype).expand(b, -1, -1).clone()
        div_loss = out.new_zeros((), dtype=torch.float32)

        effective_empty = is_empty_mask.bool()
        if cand_mask is not None:
            effective_empty = effective_empty | (cand_mask.sum(dim=-1) == 0)

        active = ~effective_empty
        if active.any():
            hv = l2_norm_fp32(hopfield_vecs[active]).to(w_dtype)
            hp = hopfield_probs[active].float()
            qv = l2_norm_fp32(query_vec[active]).to(w_dtype)
            cm = cand_mask[active].bool() if cand_mask is not None else torch.ones_like(hp, dtype=torch.bool)

            hp = hp * cm.float()
            hp = hp / hp.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            log_p = torch.log(hp.clamp_min(1e-7))
            valid_cnt = cm.sum(dim=-1, keepdim=True).clamp_min(1)
            mean_log = (log_p * cm.float()).sum(dim=-1, keepdim=True) / valid_cnt
            cand_bias = torch.where(cm, log_p - mean_log, float("-inf"))

            rms_scale = math.sqrt(self.d_res)
            cand_proj = l2_norm_fp32(self.cand_in(hv))
            c_proj = cand_proj * rms_scale + self.rank_emb[:, :nc].to(cand_proj.dtype)
            q_cond = l2_norm_fp32(self.query_cond(qv)).unsqueeze(1) * (0.25 * rms_scale)
            slots = self.slot_queries.to(q_cond.dtype).expand(hv.shape[0], -1, -1) + q_cond
            slots = self.block(slots, c_proj, cand_bias)

            z_dory = l2_norm_fp32(self.to_dory(self.final_norm(slots)))
            out[active] = z_dory.to(out.dtype)

            gram = z_dory.float() @ z_dory.float().transpose(-1, -2)
            eye = torch.eye(self.n_mem, device=gram.device).unsqueeze(0)
            div_loss = ((gram - eye) ** 2).sum(dim=(-1, -2)).mean() / (self.n_mem * (self.n_mem - 1))

        start = l2_norm_fp32(self.mem_start_emb).to(w_dtype).expand(b, -1, -1)
        end = l2_norm_fp32(self.mem_end_emb).to(w_dtype).expand(b, -1, -1)
        return torch.cat([start, out, end], dim=1), div_loss


def assemble_dual_channel_batch(
    dory_model,
    projector: HopfieldResamplerProjector,
    prefix_ids: torch.Tensor,
    prefix_mask: torch.Tensor,
    suffix_ids: torch.Tensor,
    suffix_mask: torch.Tensor,
    suffix_labels: torch.Tensor,
    hopfield_vecs: torch.Tensor,
    hopfield_probs: torch.Tensor,
    query_vec: torch.Tensor,
    is_empty_mask: torch.Tensor,
    include_mem_mask: torch.Tensor,
    cand_mask: torch.Tensor | None = None,
):
    """Assemble SWA-safe right-padded inputs_embeds, attention_mask, position_ids, labels, div_loss."""
    embed_layer = dory_model.get_input_embeddings()
    pre_emb = l2_norm_fp32(embed_layer(prefix_ids))
    suf_emb = l2_norm_fp32(embed_layer(suffix_ids))

    b, _, d_dory = pre_emb.shape
    device = pre_emb.device
    div_loss = pre_emb.new_zeros((), dtype=torch.float32)

    mem_wrapped = None
    if include_mem_mask.any():
        mem_wrapped_act, div_loss = projector(
            hopfield_vecs[include_mem_mask],
            hopfield_probs[include_mem_mask],
            query_vec[include_mem_mask],
            is_empty_mask[include_mem_mask],
            cand_mask[include_mem_mask] if cand_mask is not None else None,
        )
        mem_wrapped = mem_wrapped_act.to(pre_emb.dtype)

    seq_embeds, seq_labels, seq_lens = [], [], []
    mem_ptr = 0
    for i in range(b):
        pre_len = int(prefix_mask[i].sum().item())
        suf_len = int(suffix_mask[i].sum().item())
        parts_emb = [pre_emb[i, :pre_len]]
        parts_lbl = [torch.full((pre_len,), -100, dtype=suffix_labels.dtype, device=device)]

        if bool(include_mem_mask[i].item()):
            assert mem_wrapped is not None
            m_tok = mem_wrapped[mem_ptr]
            mem_ptr += 1
            parts_emb.append(m_tok)
            parts_lbl.append(torch.full((m_tok.shape[0],), -100, dtype=suffix_labels.dtype, device=device))

        parts_emb.append(suf_emb[i, :suf_len])
        parts_lbl.append(suffix_labels[i, :suf_len])

        cat_emb = torch.cat(parts_emb, dim=0)
        cat_lbl = torch.cat(parts_lbl, dim=0)
        seq_embeds.append(cat_emb)
        seq_labels.append(cat_lbl)
        seq_lens.append(cat_emb.shape[0])

    max_len = max(seq_lens)
    inputs_embeds = pre_emb.new_zeros((b, max_len, d_dory))
    attention_mask = torch.zeros((b, max_len), dtype=torch.bool, device=device)
    labels = torch.full((b, max_len), -100, dtype=suffix_labels.dtype, device=device)

    for i, slen in enumerate(seq_lens):
        inputs_embeds[i, :slen] = seq_embeds[i]
        attention_mask[i, :slen] = True
        labels[i, :slen] = seq_labels[i]

    position_ids = torch.arange(max_len, dtype=torch.long, device=device).unsqueeze(0).expand(b, -1)
    return inputs_embeds, attention_mask, position_ids, labels, div_loss


def chunked_ce_and_kd_loss(
    student_hidden: torch.Tensor,
    student_labels: torch.Tensor,
    lm_weight,
    teacher_hidden: torch.Tensor | None = None,
    teacher_labels: torch.Tensor | None = None,
    chunk_tokens: int = 256,
    kd_weight: float = 0.5,
    loss_normalizer: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Memory-bounded CE + aligned Self-KD KL loss over full vocabulary.

    `lm_weight` may be a `[V, D]` weight tensor or a callable/nn.Module (`model.lm_head`).
    """
    s_shift_h = student_hidden[:, :-1, :]
    s_shift_lbl = student_labels[:, 1:]
    s_valid = s_shift_lbl != -100
    s_h = s_shift_h[s_valid]
    tgt = s_shift_lbl[s_valid]
    n_tok = int(tgt.numel())

    if n_tok == 0:
        z = student_hidden.sum() * 0.0
        return z, z.detach(), z.detach()
    denom = n_tok if loss_normalizer is None else int(loss_normalizer)
    if denom <= 0:
        raise ValueError("loss_normalizer must be positive")

    t_h = None
    if teacher_hidden is not None and teacher_labels is not None:
        t_shift_h = teacher_hidden[:, :-1, :]
        t_shift_lbl = teacher_labels[:, 1:]
        t_valid = t_shift_lbl != -100
        t_h = t_shift_h[t_valid].detach()
        assert t_h.shape[0] == n_tok, f"Aligned target token mismatch: student={n_tok}, teacher={t_h.shape[0]}"

    is_tensor_weight = isinstance(lm_weight, torch.Tensor)
    if is_tensor_weight:
        head_dtype = lm_weight.dtype
        head_requires_grad = lm_weight.requires_grad
    else:
        params = list(lm_weight.parameters()) if isinstance(lm_weight, nn.Module) else []
        head_dtype = params[0].dtype if params else student_hidden.dtype
        head_requires_grad = any(p.requires_grad for p in params)

    def _project_logits(h_c: torch.Tensor) -> torch.Tensor:
        if is_tensor_weight:
            return F.linear(h_c.to(head_dtype), lm_weight).float()
        return lm_weight(h_c.to(head_dtype)).float()

    def _chunk_fn(sh_c: torch.Tensor, tgt_c: torch.Tensor, th_c: torch.Tensor | None):
        s_logits = _project_logits(sh_c)
        ce_c = F.cross_entropy(s_logits, tgt_c, reduction="sum")
        if th_c is not None:
            with torch.no_grad():
                t_logits = _project_logits(th_c)
                t_log_p = F.log_softmax(t_logits, dim=-1)
            s_log_p = F.log_softmax(s_logits, dim=-1)
            kl_c = F.kl_div(s_log_p, t_log_p, log_target=True, reduction="sum")
        else:
            kl_c = ce_c.new_zeros(())
        return ce_c, kl_c

    ce_sum = student_hidden.new_zeros((), dtype=torch.float32)
    kl_sum = student_hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, n_tok, chunk_tokens):
        end = min(start + chunk_tokens, n_tok)
        sh_c = s_h[start:end]
        tgt_c = tgt[start:end]
        th_c = t_h[start:end] if t_h is not None else None
        if sh_c.requires_grad or head_requires_grad:
            ce_c, kl_c = checkpoint(_chunk_fn, sh_c, tgt_c, th_c, use_reentrant=False)
        else:
            ce_c, kl_c = _chunk_fn(sh_c, tgt_c, th_c)
        ce_sum = ce_sum + ce_c
        kl_sum = kl_sum + kl_c

    ce_loss = ce_sum / denom
    kl_loss = kl_sum / denom
    total = (1.0 - kd_weight) * ce_loss + kd_weight * kl_loss if t_h is not None else ce_loss
    return total, ce_loss.detach(), kl_loss.detach()
