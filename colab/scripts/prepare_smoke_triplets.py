#!/usr/bin/env python3
"""Generate schema-valid synthetic smoke triplets and vector pool for Gate 0 / dry-run verification."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from validate_triplets import validate as validate_triplet_row  # noqa: E402


def generate_smoke_dataset(out_dir: Path, n_train: int = 32, n_val: int = 12, d_enc: int = 384, seed: int = 42) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    pool_size = 256
    pool = rng.standard_normal((pool_size, d_enc), dtype=np.float32)
    pool /= np.maximum(1e-6, np.linalg.norm(pool, axis=-1, keepdims=True))
    pool_path = out_dir / "smoke_pool.npy"
    np.save(pool_path, pool)

    modes = ["dual", "vec_only", "null_distractor", "text_replay"]
    loops = [1, 2, 4]

    def _build_rows(prefix: str, count: int) -> list[dict]:
        rows: list[dict] = []
        for idx in range(count):
            mode = modes[idx % len(modes)]
            lang = "uk" if idx % 2 == 0 else "en"
            k = loops[idx % len(loops)]
            is_empty = mode == "null_distractor" and (idx // len(modes)) % 2 == 0
            include_mem = mode != "text_replay"

            cand_ids = [(idx * 7 + j) % pool_size for j in range(30)]
            if is_empty:
                cand_mask = [False] * 30
                probs = [0.0] * 30
            else:
                valid_cnt = 10
                cand_mask = [True] * valid_cnt + [False] * (30 - valid_cnt)
                raw_p = np.linspace(1.0, 0.2, valid_cnt)
                raw_p = raw_p / raw_p.sum()
                probs = [round(float(x), 6) for x in raw_p] + [0.0] * (30 - valid_cnt)
                probs[0] += round(1.0 - sum(probs[:valid_cnt]), 6)

            gold_passage = (
                "def evict_tail(cache, pos_ephem): cache.seq_rm(0, pos_ephem, -1)"
                if lang == "en"
                else "Функція evict_tail видаляє хвіст KV-кешу починаючи з pos_ephem через seq_rm."
            )
            channel_a = f"<|ctx_text|>\n{gold_passage}\n<|/ctx_text|>\n" if mode in {"dual", "null_distractor"} else ""

            row = {
                "id": f"{prefix}_{idx:04d}",
                "mode": mode,
                "num_loops_target": k,
                "lang": lang,
                "prefix_text": "<|im_start|>system\nYou are Dory with Hopfield memory.<|im_end|>\n",
                "channel_a_text": channel_a,
                "user_query": (
                    "<|im_start|>user\nЯк працює evict_tail?<|im_end|>\n<|im_start|>assistant\n"
                    if lang == "uk"
                    else "<|im_start|>user\nHow does evict_tail work?<|im_end|>\n<|im_start|>assistant\n"
                ),
                "assistant_target": (
                    "Вона очищає тимчасовий суфікс KV після pos_ephem без втрати префікса."
                    if lang == "uk"
                    else "It clears the ephemeral KV tail starting at pos_ephem while keeping cached prefix turns."
                ),
                "teacher_full_text": gold_passage if mode in {"dual", "vec_only"} else "",
                "cand_vectors_idx": cand_ids,
                "cand_mask": cand_mask,
                "hopfield_probs": probs,
                "query_vec_idx": (idx * 13 + 3) % pool_size,
                "is_empty": is_empty,
                "include_mem": include_mem,
            }
            errs = validate_triplet_row(row, idx + 1)
            assert not errs, f"Generated invalid smoke row: {errs}"
            rows.append(row)
        return rows

    train_path = out_dir / "smoke_train_triplets.jsonl"
    val_path = out_dir / "smoke_val_triplets.jsonl"
    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in _build_rows("tr", n_train)) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in _build_rows("va", n_val)) + "\n", encoding="utf-8")
    return train_path, val_path, pool_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("smoke_data"))
    parser.add_argument("--n-train", type=int, default=32)
    parser.add_argument("--n-val", type=int, default=12)
    parser.add_argument("--d-enc", type=int, default=384)
    args = parser.parse_args()
    tr, va, pool = generate_smoke_dataset(args.out_dir, n_train=args.n_train, n_val=args.n_val, d_enc=args.d_enc)
    print(f"Generated smoke data: {tr}, {va}, {pool}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
