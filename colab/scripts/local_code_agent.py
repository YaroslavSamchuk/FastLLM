#!/usr/bin/env python3
"""Local Windows 11 RTX 4050 coding assistant using Code-BM25 + Symbol Graph PPR + Hopfield + Best-of-N verification."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
COLAB_DIR = SCRIPT_DIR.parent
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_dataset import CodeBM25Index, SymbolGraphIndex, chunk_text, collect_documents  # noqa: E402
from dory_hopfield import hopfield_refine  # noqa: E402

DEFAULT_LLAMA_BIN = COLAB_DIR.parent / "external" / "llama.cpp" / "build" / "bin" / ("llama-completion.exe" if os.name == "nt" else "llama-completion")


def retrieve_repo_context(repo_dir: Path, query: str, top_k: int = 3, max_chars: int = 1600) -> str:
    """Retrieve exact code snippets via Code-BM25 + HippoRAG-2 symbol graph PPR + Hopfield refine."""
    docs = collect_documents([repo_dir])
    chunks: list[str] = []
    for d in docs:
        chunks.extend(chunk_text(d["text"], max_chars=900, overlap_chars=120))
    if not chunks:
        return ""

    bm25 = CodeBM25Index(chunks)
    sym_graph = SymbolGraphIndex(chunks)
    bm25_ids, _ = bm25.search(query, top_k=64)
    if not bm25_ids:
        return ""

    rrf: dict[int, float] = {cid: 1.0 / (60.0 + r) for r, cid in enumerate(bm25_ids, 1)}
    for g_id, g_sc in sym_graph.ppr_boost(bm25_ids[:12]).items():
        rrf[g_id] = rrf.get(g_id, 0.0) + 0.5 * g_sc
    ranked = sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)[:top_k]

    # Simple bag-of-symbol cosine refinement via Hopfield
    vocab: dict[str, int] = {}
    for cid, _ in ranked:
        for tok in sym_graph.chunk_refs[cid]:
            vocab.setdefault(tok, len(vocab))
    if vocab:
        q_vec = torch.zeros(len(vocab))
        for tok in query.split():
            if tok in vocab:
                q_vec[vocab[tok]] = 1.0
        if q_vec.norm() > 0:
            keys = torch.zeros((len(ranked), len(vocab)))
            for row_i, (cid, _) in enumerate(ranked):
                for tok in sym_graph.chunk_refs[cid]:
                    keys[row_i, vocab[tok]] = 1.0
            _, probs = hopfield_refine(q_vec, keys, rrf_scores=torch.tensor([sc for _, sc in ranked]))
            order = torch.argsort(probs, descending=True).tolist()
            ranked = [ranked[i] for i in order]

    out = []
    total = 0
    for cid, _ in ranked:
        txt = chunks[cid]
        if total + len(txt) > max_chars and out:
            break
        out.append(txt)
        total += len(txt)
    return "\n---\n".join(out)


def run_best_of_n(
    llama_bin: Path,
    model_gguf: Path,
    prompt: str,
    n_candidates: int = 1,
    verify_cmd: str | None = None,
    ngl: int = 99,
) -> str:
    """Run local Dory GGUF inference (Q8_0 KV, flash-attn, ubatch=1024) with optional test-time verification."""
    best = ""
    for i in range(n_candidates):
        res = subprocess.run(
            [
                str(llama_bin), "-m", str(model_gguf),
                "-p", prompt, "-n", "512", "-ngl", str(ngl),
                "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "1024",
                "--temp", "0.2" if n_candidates == 1 else "0.6", "--seed", str(42 + i),
                "--no-display-prompt",
            ],
            capture_output=True, text=True, check=True,
        )
        best = res.stdout.strip()
        if not verify_cmd:
            return best
        chk = subprocess.run(verify_cmd, shell=True)
        if chk.returncode == 0:
            return best
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--model", type=Path, required=True, help="Path to exported Dory GGUF (e.g. Q5_K_M)")
    parser.add_argument("--llama-bin", type=Path, default=DEFAULT_LLAMA_BIN)
    parser.add_argument("--query", required=True)
    parser.add_argument("--best-of", type=int, default=1)
    parser.add_argument("--verify-cmd", help="Optional test command for test-time verification")
    args = parser.parse_args()

    ctx = retrieve_repo_context(args.repo, args.query)
    prompt = f"<|im_start|>system\nYou are Dory, a precise coding assistant.<|im_end|>\n<|ctx_text|>\n{ctx}\n<|/ctx_text|>\n<|im_start|>user\n{args.query}<|im_end|>\n<|im_start|>assistant\n"
    ans = run_best_of_n(args.llama_bin, args.model, prompt, n_candidates=args.best_of, verify_cmd=args.verify_cmd)
    print(ans)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
