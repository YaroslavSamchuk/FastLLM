#!/usr/bin/env python3
"""Build validated Dory Hopfield JSONL triplets + vector_pool.npy from local/HF corpora (0 CCU)."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
COLAB_DIR = SCRIPT_DIR.parent
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from dory_hopfield import hopfield_refine  # noqa: E402
from validate_triplets import validate as validate_triplet_row  # noqa: E402

CODE_EXTS = {".py", ".ts", ".tsx", ".js", ".jsx", ".cpp", ".c", ".h", ".hpp", ".rs", ".go", ".java", ".cs"}
DOC_EXTS = {".md", ".txt", ".rst"}
_IDENT_RE = re.compile(r"[A-Za-z0-9_]+|[\u0400-\u04FF'-]+", re.UNICODE)
_CAMEL_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")


def tokenize_code_bm25(text: str) -> list[str]:
    """Code-aware BM25 tokenizer per Spec Section 3.1 (camelCase/snake_case split + full identifier)."""
    tokens: list[str] = []
    for raw in _IDENT_RE.findall(text):
        low = raw.lower()
        tokens.append(low)
        for under_part in raw.split("_"):
            if not under_part:
                continue
            for sub in _CAMEL_RE.split(under_part):
                sub_low = sub.lower()
                if sub_low and sub_low != low:
                    tokens.append(sub_low)
    return tokens


class CodeBM25Index:
    """Lightweight in-memory Okapi BM25 index for 250k-500k corpus pool prep."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n_docs = len(docs)
        self.doc_tf: list[Counter[str]] = []
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = {}
        df: Counter[str] = Counter()

        for doc_id, text in enumerate(docs):
            toks = tokenize_code_bm25(text)
            tf = Counter(toks)
            self.doc_tf.append(tf)
            self.doc_len.append(len(toks))
            for term, freq in tf.items():
                self.postings.setdefault(term, []).append((doc_id, freq))
                df[term] += 1

        self.avgdl = sum(self.doc_len) / max(1, self.n_docs)
        self.idf = {
            term: math.log(1.0 + (self.n_docs - n_q + 0.5) / (n_q + 0.5))
            for term, n_q in df.items()
        }

    def search(self, query: str, top_k: int = 128) -> tuple[list[int], float]:
        """Return (top_k doc IDs, top1_idf_coverage)."""
        q_terms = set(tokenize_code_bm25(query))
        if not q_terms or self.n_docs == 0:
            return [], 0.0
        scores: dict[int, float] = {}
        total_q_idf = sum(self.idf.get(t, 0.0) for t in q_terms)
        for term in q_terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_id, tf in self.postings.get(term, ()):
                dl = self.doc_len[doc_id]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / max(1.0, self.avgdl))
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * (tf * (self.k1 + 1.0)) / denom
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        top_ids = [doc_id for doc_id, _ in ranked]
        top1_cov = 0.0
        if top_ids and total_q_idf > 0:
            top1_terms = self.doc_tf[top_ids[0]]
            top1_cov = sum(self.idf.get(t, 0.0) for t in q_terms if t in top1_terms) / total_q_idf
        return top_ids, top1_cov


def chunk_text(text: str, max_chars: int = 1200, overlap_chars: int = 200) -> list[str]:
    """Split text on line boundaries keeping chunks under ~350 tokens."""
    lines = text.splitlines(keepends=True)
    if not lines:
        return []
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for line in lines:
        if cur and cur_len + len(line) > max_chars:
            chunk = "".join(cur).strip()
            if chunk:
                chunks.append(chunk)
            # Keep trailing overlap lines
            overlap: list[str] = []
            ov_len = 0
            for prev in reversed(cur):
                if ov_len + len(prev) > overlap_chars and overlap:
                    break
                overlap.insert(0, prev)
                ov_len += len(prev)
            cur = overlap
            cur_len = ov_len
        cur.append(line)
        cur_len += len(line)
    tail = "".join(cur).strip()
    if tail:
        chunks.append(tail)
    return chunks


def collect_documents(input_paths: Iterable[Path]) -> list[dict[str, str]]:
    """Collect documents from local repos, folders, or JSONL files ({text, source_repo, source_document})."""
    docs: list[dict[str, str]] = []
    skip_dirs = {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv", "venv", "dist", "build"}
    for inp in input_paths:
        if inp.is_file() and inp.suffix == ".jsonl":
            with inp.open(encoding="utf-8") as handle:
                for idx, raw in enumerate(handle, 1):
                    if not raw.strip():
                        continue
                    row = json.loads(raw)
                    txt = row.get("text") or row.get("content") or ""
                    if not txt.strip():
                        continue
                    docs.append({
                        "text": txt,
                        "source_repo": str(row.get("source_repo", inp.stem)),
                        "source_document": str(row.get("source_document", f"{inp.name}:{idx}")),
                        "lang": str(row.get("lang", "uk" if _CYRILLIC_RE.search(txt) else "en")),
                        "question": str(row.get("user_query", "")),
                        "answer": str(row.get("assistant_target", "")),
                    })
        elif inp.is_dir():
            repo_name = inp.name
            for f in sorted(inp.rglob("*")):
                if any(part in skip_dirs for part in f.parts):
                    continue
                if not f.is_file() or f.suffix.lower() not in (CODE_EXTS | DOC_EXTS):
                    continue
                try:
                    txt = f.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                if len(txt.strip()) < 40:
                    continue
                rel = f.relative_to(inp).as_posix()
                docs.append({
                    "text": f"# file: {rel}\n{txt}" if f.suffix.lower() in CODE_EXTS else txt,
                    "source_repo": repo_name,
                    "source_document": f"{repo_name}/{rel}",
                    "lang": "uk" if _CYRILLIC_RE.search(txt) else "en",
                    "question": "",
                    "answer": "",
                })
    return docs


def split_documents(docs: list[dict[str, str]], val_ratio: float = 0.1, seed: int = 42) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Split strictly by source_document (or source_repo when multiple repos exist) before chunking."""
    rng = np.random.default_rng(seed)
    group_keys = sorted({d["source_document"] for d in docs})
    perm = rng.permutation(len(group_keys))
    n_val = max(1, int(round(len(group_keys) * val_ratio))) if len(group_keys) > 1 else 0
    val_groups = {group_keys[i] for i in perm[:n_val]}
    train_docs = [d for d in docs if d["source_document"] not in val_groups]
    val_docs = [d for d in docs if d["source_document"] in val_groups]
    return train_docs, val_docs


class EmbedderBackend:
    """Embed texts into L2-normalized d_enc vectors (HF AutoModel, SentenceTransformer, or hashing fallback)."""

    def __init__(self, model_name: str, d_enc: int = 384, device: str = "cpu", allow_hash_fallback: bool = False):
        self.d_enc = d_enc
        self.mode = "hash"
        self.model = None
        self.tokenizer = None
        self.device = device

        if model_name == "hash":
            return
        try:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(model_name, device=device, trust_remote_code=True)
            self.mode = "sentence_transformers"
            return
        except Exception:
            pass
        try:
            from transformers import AutoModel, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True).to(device).eval()
            self.mode = "transformers"
            return
        except Exception as exc:
            if not allow_hash_fallback:
                raise RuntimeError(f"Failed to load embedder {model_name!r}: {exc}") from exc

    @torch.inference_mode()
    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.d_enc), dtype=np.float32)
        if self.mode == "sentence_transformers":
            emb = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=False, show_progress_bar=False)
            arr = np.asarray(emb, dtype=np.float32)[:, : self.d_enc]
        elif self.mode == "transformers":
            outs = []
            for start in range(0, len(texts), batch_size):
                batch = self.tokenizer(
                    texts[start : start + batch_size], padding=True, truncation=True, max_length=512, return_tensors="pt"
                ).to(self.device)
                hidden = self.model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                outs.append(pooled[:, : self.d_enc].cpu().numpy().astype(np.float32))
            arr = np.concatenate(outs, axis=0)
        else:
            # Deterministic n-gram hashing fallback for zero-dependency CPU unit tests
            arr = np.zeros((len(texts), self.d_enc), dtype=np.float32)
            for row_i, txt in enumerate(texts):
                for tok in tokenize_code_bm25(txt):
                    h = hash(tok)
                    arr[row_i, h % self.d_enc] += 1.0 if (h & 1) == 0 else -1.0
        norms = np.maximum(1e-6, np.linalg.norm(arr, axis=-1, keepdims=True))
        return (arr / norms).astype(np.float32)


def _derive_qa_from_chunk(chunk: str, source_doc: str, lang: str) -> tuple[str, str]:
    """Derive a grounded query/target pair from a code or doc chunk when explicit Q/A is absent."""
    lines = [ln.strip() for ln in chunk.splitlines() if ln.strip() and not ln.strip().startswith("# file:")]
    head = lines[0] if lines else source_doc
    fn_match = re.search(r"(?:def|class|function|fn)\s+([A-Za-z_][A-Za-z0-9_]*)", chunk)
    target = "\n".join(lines[:6])[:900]
    if fn_match:
        sym = fn_match.group(1)
        q = (
            f"Поясни призначення та реалізацію `{sym}` у `{source_doc}`."
            if lang == "uk"
            else f"Explain the implementation and behavior of `{sym}` in `{source_doc}`."
        )
    else:
        q = (
            f"Підсумуй ключові деталі з `{source_doc}` щодо: {head[:80]}"
            if lang == "uk"
            else f"Summarize the key details from `{source_doc}` about: {head[:80]}"
        )
    return q, target


def build_split_triplets(
    split_name: str,
    docs: list[dict[str, str]],
    embedder: EmbedderBackend,
    pool_offset: int,
    seed: int = 42,
) -> tuple[list[dict], np.ndarray]:
    """Chunk split docs, build BM25+Dense+RRF+Hopfield candidates, and return validated triplet rows + vectors."""
    rng = np.random.default_rng(seed)
    chunk_records: list[dict] = []
    for doc in docs:
        for ch_idx, ch_txt in enumerate(chunk_text(doc["text"])):
            chunk_records.append({
                "text": ch_txt,
                "source_repo": doc["source_repo"],
                "source_document": doc["source_document"],
                "source_chunk_id": f"{doc['source_document']}#{ch_idx}",
                "lang": "uk" if _CYRILLIC_RE.search(ch_txt) else doc["lang"],
                "question": doc.get("question", ""),
                "answer": doc.get("answer", ""),
            })

    if not chunk_records:
        return [], np.zeros((0, embedder.d_enc), dtype=np.float32)

    texts = [c["text"] for c in chunk_records]
    chunk_vecs = embedder.encode(texts)
    bm25 = CodeBM25Index(texts)

    # Derive queries & query vectors inside the split (no cross-split leakage)
    queries_raw = []
    answers_raw = []
    for c in chunk_records:
        q_raw = c["question"].strip()
        a_raw = c["answer"].strip()
        if not q_raw or not a_raw:
            q_raw, a_raw = _derive_qa_from_chunk(c["text"], c["source_document"], c["lang"])
        queries_raw.append(q_raw)
        answers_raw.append(a_raw)
    query_vecs = embedder.encode(queries_raw)

    # Vector pool contains [chunk_vecs..., query_vecs...] for this split
    n_chunks = len(chunk_records)
    split_pool = np.concatenate([chunk_vecs, query_vecs], axis=0).astype(np.float32)

    modes = ["dual", "dual", "dual", "dual", "dual", "dual", "dual",  # 35%
             "vec_only", "vec_only", "vec_only", "vec_only", "vec_only",  # 25%
             "text_replay", "text_replay", "text_replay", "text_replay", "text_replay",  # 25%
             "null_distractor", "null_distractor", "null_distractor"]  # 15%
    loop_choices = [1, 2, 4]
    loop_probs = [0.20, 0.50, 0.30]

    chunk_vecs_t = torch.from_numpy(chunk_vecs)
    rows: list[dict] = []

    for idx, rec in enumerate(chunk_records):
        mode = modes[idx % len(modes)]
        k_loops = int(rng.choice(loop_choices, p=loop_probs))
        qv_np = query_vecs[idx]
        qv_t = torch.from_numpy(qv_np)

        # Stage 1 Dense + BM25 + Strict RRF
        sims = (chunk_vecs_t @ qv_t).numpy()
        dense_top = np.argsort(-sims)[:256].tolist()
        bm25_top, top1_idf_cov = bm25.search(queries_raw[idx], top_k=128)

        rrf_map: dict[int, float] = {}
        for r, doc_id in enumerate(dense_top, 1):
            rrf_map[doc_id] = rrf_map.get(doc_id, 0.0) + 1.0 / (60.0 + r)
        for r, doc_id in enumerate(bm25_top, 1):
            rrf_map[doc_id] = rrf_map.get(doc_id, 0.0) + 1.0 / (60.0 + r)
        m_cands = sorted(rrf_map.items(), key=lambda kv: kv[1], reverse=True)[:150]
        cand_local_ids = [doc_id for doc_id, _ in m_cands]
        rrf_vals = [score for _, score in m_cands]

        if mode == "null_distractor":
            # Keep only hard negatives from DIFFERENT source_documents (never gold source chunk!)
            hard_neg = [(cid, sc) for cid, sc in zip(cand_local_ids, rrf_vals) if chunk_records[cid]["source_document"] != rec["source_document"]]
            cand_local_ids = [cid for cid, _ in hard_neg]
            rrf_vals = [sc for _, sc in hard_neg]

        is_empty = False
        if mode == "null_distractor" and (not cand_local_ids or (idx % 3 == 0)):
            is_empty = True

        if is_empty or not cand_local_ids:
            is_empty = True
            cand_vectors_idx = [pool_offset] * 30
            cand_mask = [False] * 30
            hopfield_probs = [0.0] * 30
            top_local_ids = []
        else:
            keys_t = chunk_vecs_t[cand_local_ids]
            rrf_t = torch.tensor(rrf_vals, dtype=torch.float32)
            _, p_final = hopfield_refine(qv_t, keys_t, rrf_scores=rrf_t)
            order = torch.argsort(p_final, descending=True).tolist()
            kept = [i for i in order if p_final[i].item() > 0.0][:30]
            if not kept:
                is_empty = True
                cand_vectors_idx = [pool_offset] * 30
                cand_mask = [False] * 30
                hopfield_probs = [0.0] * 30
                top_local_ids = []
            else:
                sel_probs = [float(p_final[i].item()) for i in kept]
                p_sum = max(1e-8, sum(sel_probs))
                sel_probs = [p / p_sum for p in sel_probs]
                top_local_ids = [cand_local_ids[i] for i in kept]
                pad_n = 30 - len(top_local_ids)
                cand_vectors_idx = [pool_offset + lid for lid in top_local_ids] + [pool_offset] * pad_n
                cand_mask = [True] * len(top_local_ids) + [False] * pad_n
                hopfield_probs = sel_probs + [0.0] * pad_n
                # Exact sum=1.0 within float tolerance
                hopfield_probs[0] += 1.0 - sum(hopfield_probs[: len(top_local_ids)])

        # Channel A selection (pin Top-1 BM25 hit when IDF coverage >= 0.55)
        channel_a = ""
        if mode in {"dual", "null_distractor"}:
            selected_a: list[int] = []
            if mode == "dual" and bm25_top and top1_idf_cov >= 0.55:
                selected_a.append(bm25_top[0])
            for lid in top_local_ids:
                if lid not in selected_a and len(selected_a) < 2:
                    selected_a.append(lid)
            if not selected_a and mode == "dual":
                selected_a.append(idx)
            if selected_a:
                joined = "\n---\n".join(chunk_records[lid]["text"][:700] for lid in selected_a)
                channel_a = f"<|ctx_text|>\n{joined}\n<|/ctx_text|>\n"
            elif mode == "dual":
                channel_a = f"<|ctx_text|>\n{rec['text'][:700]}\n<|/ctx_text|>\n"

        include_mem = mode != "text_replay"
        row = {
            "id": f"{split_name}_{idx:06d}",
            "mode": mode,
            "num_loops_target": k_loops,
            "lang": rec["lang"],
            "prefix_text": "<|im_start|>system\nYou are Dory, a precise coding and knowledge assistant.<|im_end|>\n",
            "channel_a_text": channel_a,
            "user_query": f"<|im_start|>user\n{queries_raw[idx]}<|im_end|>\n<|im_start|>assistant\n",
            "assistant_target": answers_raw[idx],
            "teacher_full_text": rec["text"][:1000] if mode in {"dual", "vec_only"} else "",
            "cand_vectors_idx": cand_vectors_idx,
            "cand_mask": cand_mask,
            "hopfield_probs": hopfield_probs,
            "query_vec_idx": pool_offset + n_chunks + idx,
            "is_empty": is_empty,
            "include_mem": include_mem,
            "source_repo": rec["source_repo"],
            "source_document": rec["source_document"],
            "source_chunk_id": rec["source_chunk_id"],
            "split_group": split_name,
        }
        errs = validate_triplet_row(row, idx + 1)
        assert not errs, f"Row validation error: {errs}"
        rows.append(row)

    return rows, split_pool


def build_dataset(
    inputs: list[Path],
    out_dir: Path,
    embedder_name: str = "Qwen/Qwen3-Embedding-0.6B",
    d_enc: int = 384,
    val_ratio: float = 0.1,
    device: str = "cpu",
    allow_hash_fallback: bool = False,
) -> dict:
    docs = collect_documents(inputs)
    if not docs:
        raise ValueError(f"No documents found in {inputs}")
    train_docs, val_docs = split_documents(docs, val_ratio=val_ratio)
    embedder = EmbedderBackend(embedder_name, d_enc=d_enc, device=device, allow_hash_fallback=allow_hash_fallback)

    train_rows, train_pool = build_split_triplets("train", train_docs, embedder, pool_offset=0)
    val_rows, val_pool = build_split_triplets("val", val_docs, embedder, pool_offset=int(train_pool.shape[0]))
    full_pool = np.concatenate([train_pool, val_pool], axis=0).astype(np.float16)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_triplets.jsonl"
    val_path = out_dir / "val_triplets.jsonl"
    pool_path = out_dir / "vector_pool.npy"

    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + ("\n" if val_rows else ""), encoding="utf-8")
    np.save(pool_path, full_pool)

    return {
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "pool_shape": list(full_pool.shape),
        "train_jsonl": str(train_path),
        "val_jsonl": str(val_path),
        "vector_pool": str(pool_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Local repos/dirs or JSONL corpora")
    parser.add_argument("--out-dir", type=Path, default=Path("dataset_out"))
    parser.add_argument("--embedder", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--d-enc", type=int, default=384)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-hash-fallback", action="store_true")
    args = parser.parse_args()

    summary = build_dataset(
        args.input,
        args.out_dir,
        embedder_name=args.embedder,
        d_enc=args.d_enc,
        val_ratio=args.val_ratio,
        device=args.device,
        allow_hash_fallback=args.allow_hash_fallback,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
