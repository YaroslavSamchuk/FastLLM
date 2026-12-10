#!/usr/bin/env python3
"""Validate Dory Hopfield JSONL triplets against the architecture data contract."""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path

MODES = {"dual", "vec_only", "null_distractor", "text_replay"}
LOOPS = {1, 2, 4}
LANGS = {"en", "uk"}
COUNT = 30
TOL = 1e-4
REQUIRED = {"id", "mode", "num_loops_target", "lang", "prefix_text", "channel_a_text", "user_query", "assistant_target", "teacher_full_text", "cand_vectors_idx", "cand_mask", "hopfield_probs", "query_vec_idx", "is_empty", "include_mem"}

def uint32(value):
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 4294967295

def validate(row, line):
    errors = []
    where = f"line {line}"
    if not isinstance(row, dict):
        return [f"{where}: expected a JSON object"]
    missing = sorted(REQUIRED - row.keys())
    if missing:
        return [f"{where}: missing fields: {', '.join(missing)}"]

    if not isinstance(row["id"], str) or not row["id"].strip():
        errors.append(f"{where}: id must be a non-empty string")
    mode = row["mode"]
    if not isinstance(mode, str) or mode not in MODES:
        errors.append(f"{where}: invalid mode")
    loops = row["num_loops_target"]
    if not isinstance(loops, int) or isinstance(loops, bool) or loops not in LOOPS:
        errors.append(f"{where}: num_loops_target must be 1, 2, or 4")
    if not isinstance(row["lang"], str) or row["lang"] not in LANGS:
        errors.append(f"{where}: lang must be en or uk")
    for key in ("prefix_text", "channel_a_text", "user_query", "assistant_target", "teacher_full_text"):
        if not isinstance(row[key], str):
            errors.append(f"{where}: {key} must be a string")
    for key in ("user_query", "assistant_target"):
        if isinstance(row[key], str) and not row[key].strip():
            errors.append(f"{where}: {key} must not be empty")

    expected_mem = mode != "text_replay"
    if not isinstance(row["include_mem"], bool) or row["include_mem"] != expected_mem:
        errors.append(f"{where}: include_mem must be {expected_mem} for mode={mode!r}")
    if isinstance(mode, str) and mode in {"vec_only", "text_replay"} and row["channel_a_text"] != "":
        errors.append(f"{where}: channel_a_text must be empty for mode={mode!r}")
    if mode == "dual" and isinstance(row["channel_a_text"], str) and not row["channel_a_text"].strip():
        errors.append(f"{where}: channel_a_text must not be empty for mode='dual'")

    ids, mask, probs = row["cand_vectors_idx"], row["cand_mask"], row["hopfield_probs"]
    if not isinstance(ids, list) or len(ids) != COUNT:
        errors.append(f"{where}: cand_vectors_idx must contain exactly {COUNT} IDs")
    elif any(not uint32(value) for value in ids):
        errors.append(f"{where}: candidate IDs must be uint32 integers")

    mask_ok = isinstance(mask, list) and len(mask) == COUNT and all(isinstance(value, bool) for value in mask)
    if not mask_ok:
        errors.append(f"{where}: cand_mask must contain exactly {COUNT} booleans")
    probs_ok = isinstance(probs, list) and len(probs) == COUNT and all(
        isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0
        for value in probs
    )
    if not probs_ok:
        errors.append(f"{where}: hopfield_probs must contain exactly {COUNT} finite non-negative numbers")
    if not uint32(row["query_vec_idx"]):
        errors.append(f"{where}: query_vec_idx must be uint32")
    if not isinstance(row["is_empty"], bool):
        errors.append(f"{where}: is_empty must be boolean")
    elif mask_ok and not any(mask) and not row["is_empty"]:
        errors.append(f"{where}: is_empty must be true when no candidate is valid")

    if mask_ok and probs_ok:
        total = sum(float(p) for p, valid in zip(probs, mask) if valid)
        if any(float(p) > TOL for p, valid in zip(probs, mask) if not valid):
            errors.append(f"{where}: invalid candidates must have zero probability")
        if row["is_empty"]:
            if any(float(p) > TOL for p in probs):
                errors.append(f"{where}: all probabilities must be zero when is_empty=true")
        elif not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=TOL):
            errors.append(f"{where}: valid probabilities must sum to 1 (got {total:.6f})")
    if mode == "null_distractor" and row["is_empty"] is False and mask_ok and not any(mask):
        errors.append(f"{where}: provide hard-negative candidates or set is_empty=true")
    return errors

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    path = parser.parse_args().jsonl
    if not path.is_file():
        parser.error(f"file not found: {path}")
    errors, seen, count = [], set(), 0
    with path.open(encoding="utf-8") as handle:
        for line, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            count += 1
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"line {line}: invalid JSON at column {exc.colno}: {exc.msg}")
                continue
            errors.extend(validate(row, line))
            if isinstance(row, dict) and isinstance(row.get("id"), str):
                if row["id"] in seen:
                    errors.append(f"line {line}: duplicate id {row['id']!r} in this file")
                seen.add(row["id"])
    print(f"Checked {count} JSONL rows in {path}")
    if errors:
        print(f"Found {len(errors)} issue(s):")
        for error in errors:
            print(f"- {error}")
        print("Manual check still required: source-level split leakage and hard-negative provenance.")
        return 1
    print("Row-level schema, mode, mask and probability rules passed.")
    print("Manual check still required: split by source repo/document before chunking; verify hard negatives.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
