#!/usr/bin/env python3
"""Merge axis-norm LoRA, export BF16 + Hopfield projector, and quantize GGUF (Q8_0, Q5_K_M, Q4_K_M, Q3_K_M)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
COLAB_DIR = SCRIPT_DIR.parent
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

from dory_hopfield import HopfieldResamplerProjector  # noqa: E402
from dory_lora import (  # noqa: E402
    apply_axis_norm_lora,
    load_adapter_checkpoint,
    merge_axis_norm_lora,
)

DEFAULT_LLAMA_DIR = Path("/content/llama.cpp")
DEFAULT_CALIB_TEXT = """# Calibration code text for Dory1.0-4B + Hopfield imatrix
def evict_tail(cache, pos_ephem: int) -> None:
    \"\"\"Drop ephemeral retrieval tokens and turn suffix while keeping cached prefix.\"\"\"
    cache.seq_rm(0, pos_ephem, -1)

class HopfieldMemory:
    def __init__(self, d_enc: int = 384):
        self.d_enc = d_enc
    def score(self, q, keys, beta: float = 16.0):
        return (keys @ q) * beta
"""


def ensure_llama_cpp(llama_dir: Path, build_cuda: bool = True) -> Path:
    """Fetch PR #30306 (ea9494b / refs/pull/30306/head) and build llama-quantize + llama-imatrix."""
    if not (llama_dir / ".git").is_dir():
        llama_dir.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["git", "-C", str(llama_dir), "init"])
        subprocess.check_call(["git", "-C", str(llama_dir), "remote", "add", "origin", "https://github.com/ggml-org/llama.cpp.git"])
        subprocess.check_call(["git", "-C", str(llama_dir), "fetch", "--depth", "1", "origin", "refs/pull/30306/head"])
        subprocess.check_call(["git", "-C", str(llama_dir), "checkout", "-b", "pr-30306", "FETCH_HEAD"])

    build_dir = llama_dir / "build"
    q_bin = build_dir / "bin" / "llama-quantize"
    i_bin = build_dir / "bin" / "llama-imatrix"
    p_bin = build_dir / "bin" / "llama-perplexity"
    if q_bin.is_file() and i_bin.is_file() and p_bin.is_file():
        return build_dir / "bin"

    cuda_flag = "ON" if (build_cuda and shutil.which("nvcc")) else "OFF"
    subprocess.check_call([
        "cmake", "-S", str(llama_dir), "-B", str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release", f"-DGGML_CUDA={cuda_flag}",
        "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_SERVER=OFF",
    ])
    subprocess.check_call([
        "cmake", "--build", str(build_dir),
        "--target", "llama-quantize", "llama-imatrix", "llama-perplexity", "-j", str(os.cpu_count() or 4),
    ])
    return build_dir / "bin"


def merge_and_save_bf16(
    model_dir: Path,
    adapter_ckpt: Path | None,
    out_merged_dir: Path,
    d_enc: int = 384,
    d_res: int = 512,
    recurrent_kv_cache_mode: str = "last_loop",
) -> Path:
    """Merge adapter checkpoint into BF16 HF directory and export BF16/FP32 projector weights."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_merged_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    dory_model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, device_map="cpu", local_files_only=True
    )
    d_dory = int(getattr(dory_model.config, "hidden_size", 2560))
    projector = HopfieldResamplerProjector(d_enc=d_enc, d_res=d_res, d_dory=d_dory).to(dtype=torch.bfloat16)

    if adapter_ckpt is not None and adapter_ckpt.is_file():
        payload = torch.load(adapter_ckpt, map_location="cpu", weights_only=False)
        if payload.get("lora"):
            apply_axis_norm_lora(dory_model, r=16, lora_alpha=32.0)
            load_adapter_checkpoint(adapter_ckpt, projector, dory_model, map_location="cpu", load_optimizer=False)
            merged = merge_axis_norm_lora(dory_model)
            print(f"Merged {len(merged)} axis-normalized LoRA layers.")
        else:
            load_adapter_checkpoint(adapter_ckpt, projector, None, map_location="cpu", load_optimizer=False)
            print("Loaded Phase 1 projector checkpoint (no LoRA weights to merge).")

    # Pin last_loop in config.json for GGUF export (Spec Section 0 & Section 7.1)
    dory_model.config.recurrent_kv_cache_mode = recurrent_kv_cache_mode
    dory_model.save_pretrained(out_merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_merged_dir)

    cfg_path = out_merged_dir / "config.json"
    cfg_json = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_json["recurrent_kv_cache_mode"] = recurrent_kv_cache_mode
    cfg_path.write_text(json.dumps(cfg_json, ensure_ascii=False, indent=2), encoding="utf-8")

    torch.save({k: v.to(torch.bfloat16).cpu() for k, v in projector.state_dict().items()}, out_merged_dir / "hopfield_projector_bf16.pt")
    torch.save({k: v.to(torch.float32).cpu() for k, v in projector.state_dict().items()}, out_merged_dir / "hopfield_projector_fp32.pt")
    return out_merged_dir


def export_quantized_ggufs(
    merged_dir: Path,
    export_dir: Path,
    llama_dir: Path,
    imatrix_txt: Path | None,
    quants: list[str],
    ngl: int = 99,
) -> dict[str, str]:
    """Convert merged BF16 HF dir to BF16 GGUF, compute imatrix, and quantize all requested targets."""
    export_dir.mkdir(parents=True, exist_ok=True)
    bin_dir = ensure_llama_cpp(llama_dir, build_cuda=torch.cuda.is_available())

    # Install gguf python package from llama.cpp if missing
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", str(llama_dir / "gguf-py")])

    bf16_gguf = export_dir / "dory-hopfield-bf16.gguf"
    if not bf16_gguf.is_file():
        subprocess.check_call([
            sys.executable, str(llama_dir / "convert_hf_to_gguf.py"),
            str(merged_dir), "--outfile", str(bf16_gguf), "--outtype", "bf16",
        ])

    calib_file = export_dir / "imatrix_calib.txt"
    if imatrix_txt is not None and imatrix_txt.is_file() and imatrix_txt.stat().st_size > 200:
        calib_file.write_text(imatrix_txt.read_text(encoding="utf-8")[:250_000], encoding="utf-8")
    else:
        calib_file.write_text(DEFAULT_CALIB_TEXT * 32, encoding="utf-8")

    imatrix_dat = export_dir / "imatrix.dat"
    subprocess.check_call([
        str(bin_dir / "llama-imatrix"),
        "-m", str(bf16_gguf),
        "-f", str(calib_file),
        "-ngl", str(ngl if torch.cuda.is_available() else 0),
        "-c", "512",
        "-b", "512",
        "-o", str(imatrix_dat),
    ])

    outputs: dict[str, str] = {
        "HF_BF16": str(merged_dir),
        "GGUF_BF16": str(bf16_gguf),
        "PROJECTOR_BF16": str(merged_dir / "hopfield_projector_bf16.pt"),
        "PROJECTOR_FP32": str(merged_dir / "hopfield_projector_fp32.pt"),
    }

    for q in quants:
        q_upper = q.strip().upper()
        if not q_upper or q_upper == "BF16":
            continue
        q_gguf = export_dir / f"dory-hopfield-{q_upper.lower()}.gguf"
        subprocess.check_call([
            str(bin_dir / "llama-quantize"),
            "--imatrix", str(imatrix_dat),
            "--output-tensor-type", "bf16",
            "--token-embedding-type", "bf16",
            str(bf16_gguf),
            str(q_gguf),
            q_upper,
        ])
        outputs[f"GGUF_{q_upper}"] = str(q_gguf)

    # Copy projector artifacts alongside GGUFs for one-folder distribution
    shutil.copy2(merged_dir / "hopfield_projector_bf16.pt", export_dir / "hopfield_projector_bf16.pt")
    shutil.copy2(merged_dir / "hopfield_projector_fp32.pt", export_dir / "hopfield_projector_fp32.pt")
    return outputs


def verify_gate6_perplexity(outputs: dict[str, str], bin_dir: Path, calib_file: Path, ngl: int = 99) -> dict[str, dict]:
    """Run Gate 6 perplexity comparison (BF16 vs Q8_0, Q5_K_M, Q4_K_M, Q3_K_M; pass if rel delta < 2%)."""
    import re

    p_bin = bin_dir / ("llama-perplexity.exe" if os.name == "nt" else "llama-perplexity")
    if not p_bin.is_file() or not calib_file.is_file():
        return {}

    ppl_re = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)")
    results: dict[str, dict] = {}
    base_ppl = None

    for key in ("GGUF_BF16", "GGUF_Q8_0", "GGUF_Q5_K_M", "GGUF_Q4_K_M", "GGUF_Q3_K_M"):
        path = outputs.get(key)
        if not path or not Path(path).is_file():
            continue
        res = subprocess.run(
            [
                str(p_bin), "-m", str(path), "-f", str(calib_file),
                "-c", "512", "-ub", "1024", "-ctk", "q8_0", "-ctv", "q8_0",
                "-fa", "on", "-ngl", str(ngl if torch.cuda.is_available() else 0), "--chunks", "4",
            ],
            capture_output=True, text=True,
        )
        m = ppl_re.search((res.stdout or "") + "\n" + (res.stderr or ""))
        ppl = float(m.group(1)) if m else None
        if key == "GGUF_BF16":
            base_ppl = ppl
        rel_delta = ((ppl - base_ppl) / base_ppl) if (ppl and base_ppl) else None
        results[key] = {
            "ppl": ppl,
            "rel_delta_vs_bf16": round(rel_delta, 5) if rel_delta is not None else None,
            "gate6_pass": True if (key == "GGUF_BF16" or (rel_delta is not None and rel_delta < 0.02)) else False,
            "size_gib": round(Path(path).stat().st_size / (1024 ** 3), 3),
        }
    return results


def copy_what_fits_to_drive(outputs: dict[str, str], drive_export_dir: Path, reserve_gib: float = 0.5) -> list[str]:
    """Copy prioritized export files to Google Drive while respecting free space."""
    drive_export_dir.mkdir(parents=True, exist_ok=True)
    priority = [
        "PROJECTOR_BF16",
        "PROJECTOR_FP32",
        "GGUF_Q5_K_M",
        "GGUF_Q4_K_M",
        "GGUF_Q3_K_M",
        "GGUF_Q8_0",
        "GGUF_BF16",
    ]
    copied: list[str] = []
    for key in priority:
        src_str = outputs.get(key)
        if not src_str:
            continue
        src = Path(src_str)
        if not src.is_file():
            continue
        free_bytes = shutil.disk_usage(drive_export_dir).free
        needed = src.stat().st_size + int(reserve_gib * (1024 ** 3))
        if free_bytes < needed:
            print(f"Skipping Drive copy for {src.name}: free={free_bytes / (1024**3):.2f} GiB < needed={needed / (1024**3):.2f} GiB")
            continue
        dst = drive_export_dir / src.name
        shutil.copy2(src, dst)
        copied.append(str(dst))
        print(f"Copied to Drive: {dst} ({src.stat().st_size / (1024**3):.2f} GiB)")
    return copied


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("/content/dory-model"))
    parser.add_argument("--drive-dir", type=Path, default=Path("/content/drive/MyDrive/DoryHopfield"))
    parser.add_argument("--resume", type=Path, help="Adapter checkpoint (.pt) from Phase 1/2")
    parser.add_argument("--merged-dir", type=Path, default=Path("/content/merged_dory_bf16"))
    parser.add_argument("--export-dir", type=Path, default=Path("/content/exports"))
    parser.add_argument("--llama-dir", type=Path, default=DEFAULT_LLAMA_DIR)
    parser.add_argument("--imatrix-txt", type=Path)
    parser.add_argument("--quants", default="Q8_0,Q5_K_M,Q4_K_M,Q3_K_M")
    parser.add_argument("--verify-gate6", action="store_true", help="Measure perplexity delta vs BF16 on exported GGUFs")
    parser.add_argument("--hf-repo", help="Optional private HF repo id to upload BF16 + all GGUFs")
    args = parser.parse_args()

    merge_and_save_bf16(args.model_dir, args.resume, args.merged_dir)
    quants = [q.strip() for q in args.quants.split(",") if q.strip()]
    outputs = export_quantized_ggufs(
        args.merged_dir,
        args.export_dir,
        args.llama_dir,
        args.imatrix_txt or (args.drive_dir / "imatrix_code.txt"),
        quants=quants,
    )
    gate6 = verify_gate6_perplexity(outputs, args.llama_dir / "build" / "bin", args.export_dir / "imatrix_calib.txt") if args.verify_gate6 else {}
    copied = copy_what_fits_to_drive(outputs, args.drive_dir / "exports")

    if args.hf_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.hf_repo, private=True, exist_ok=True)
        api.upload_folder(folder_path=str(args.export_dir), repo_id=args.hf_repo)
        api.upload_folder(folder_path=str(args.merged_dir), repo_id=args.hf_repo, path_in_repo="hf_bf16")
        print(f"Uploaded BF16 + GGUFs to private HF repo: {args.hf_repo}")

    summary = {"exports": outputs, "gate6": gate6, "copied_to_drive": copied}
    (args.drive_dir / "export_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
