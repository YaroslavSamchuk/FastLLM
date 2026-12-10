from __future__ import annotations
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
(root / "schemas").mkdir(parents=True, exist_ok=True)
(root / "scripts").mkdir(parents=True, exist_ok=True)

def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)}
def code(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.splitlines(keepends=True)}

cells = [
md("""# Dory + Hopfield — Colab preflight

Цей ноутбук підготує середовище й перевірить базову сумісність моделі. Він не запускає навчання.

1. Вибери **CPU runtime**, запусти всі клітинки й обери етап `1`. Ноутбук перевірить вільне місце на Drive (`>= 10 GiB`), встановить залежності (`transformers>=5.24.0` з підтримкою `dory`), збереже BF16 checkpoint на Google Drive і перевірить українську токенізацію.
2. **Від'єднай runtime**, перемкнися на **L4 або A100** (`T4` не підходить), знову запусти всі клітинки й обери етап `2`. Ноутбук перевірить GPU ще до встановлення пакетів, потім перевірить BF16, входи `inputs_embeds` (Gate 1) і коротку генерацію.

Код у Colab писати чи редагувати не потрібно. Вводити треба лише номер етапу та числа з панелі **Resources**. Загальний бюджет — **200 CCU**, резерв — **40**, стеля витрат — **160**, на весь preflight — максимум **8 CCU**. Ставка змінюється: перевір її перед кожним етапом і **від'єднай runtime одразу після завершення**.

Checkpoint займає близько 8 GB; звільни на Drive щонайменше 10 GB. Якщо модель вимагає доступу на Hugging Face, прийми умови на сторінці [моделі Dory](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16) і додай токен як Colab Secret `HF_TOKEN`. Не вставляй токен у клітинку.
"""),
code(r"""from pathlib import Path
import json, re, shutil, subprocess, sys, time
from datetime import datetime, timezone

TOTAL_CCU = 200.0
RESERVE_CCU = 40.0
SPEND_CAP_CCU = 160.0
PREFLIGHT_CAP_CCU = 8.0
MIN_DRIVE_FREE_GIB = 10.0
MODEL_ID = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
DRIVE_DIR = Path("/content/drive/MyDrive/DoryHopfield")
MODEL_DIR = DRIVE_DIR / "dory-model"
CACHE_DIR = DRIVE_DIR / "hf-cache"
REPORT_PATH = DRIVE_DIR / "preflight_report.json"
STAGE_HOURS = {"1": 0.75, "2": 0.50}

def save_report(report):
    DRIVE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

def load_report():
    try:
        return json.loads(REPORT_PATH.read_text(encoding="utf-8")) if REPORT_PATH.exists() else {}
    except Exception:
        print("Попередній звіт не читається; створюю новий.")
        return {}

def read_hf_token():
    try:
        from google.colab import userdata
        token = userdata.get("HF_TOKEN")
    except Exception:
        token = None
    if token:
        return token
    try:
        from huggingface_hub import get_token
        return get_token()
    except Exception:
        return None

print("200 CCU загалом; резерв 40; ліміт витрат 160; preflight максимум 8 CCU.")
print("Модель:", MODEL_ID)
"""),
code(r"""from google.colab import drive
drive.mount("/content/drive")
DRIVE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
drive_free_gib = shutil.disk_usage(DRIVE_DIR).free / (1024 ** 3)
print(f"Звіт: {REPORT_PATH} | Вільно на Drive: {drive_free_gib:.1f} GiB")
"""),
code(r"""import torch

stage = input("Етап 1 — CPU завантаження; етап 2 — GPU Gate 1. Введи 1 або 2: ").strip()
if stage not in {"1", "2"}:
    raise ValueError("Введи 1 або 2.")
stage_name = "cpu_download" if stage == "1" else "gpu_gate1"

if stage == "1":
    if drive_free_gib < MIN_DRIVE_FREE_GIB:
        raise RuntimeError(f"Зупинено до встановлення: на Drive вільно {drive_free_gib:.1f} GiB, потрібно щонайменше {MIN_DRIVE_FREE_GIB:.0f} GiB.")
    if not read_hf_token():
        print("Попередження: Secret HF_TOKEN не знайдено. Якщо репозиторій gated, завантаження впаде; додай HF_TOKEN у Secrets.")
else:
    if not torch.cuda.is_available():
        raise RuntimeError("Зупинено до встановлення: потрібен GPU runtime (L4 або A100; T4 не підходить).")
    gpu_props = torch.cuda.get_device_properties(0)
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = gpu_props.total_memory / (1024 ** 3)
    bf16 = torch.cuda.is_bf16_supported()
    print(f"Попередня перевірка GPU: {gpu_name}; пам'ять: {gpu_mem:.1f} GiB; BF16: {bf16}")
    if not bf16 or gpu_mem < 20:
        raise RuntimeError("Зупинено до встановлення: потрібен BF16 GPU з щонайменше 20 GiB. T4 не підходить.")
    has_local_model = (MODEL_DIR / "config.json").is_file() and any(MODEL_DIR.glob("*.safetensors"))
    snap_dirs = list((CACHE_DIR / "models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16" / "snapshots").glob("*"))
    if not has_local_model and not snap_dirs:
        raise RuntimeError("Зупинено до встановлення: локальний кеш моделі не знайдено на Drive. Спочатку виконай етап 1 на CPU.")

if shutil.which("colab"):
    try:
        usage = subprocess.run(["colab", "usage"], capture_output=True, text=True, timeout=15)
        print((usage.stdout or usage.stderr or "CLI не повернув дані.")[:2500])
    except Exception as exc:
        print("Colab CLI не повернув баланс:", exc)
else:
    print("Colab CLI недоступний; звір баланс і ставку з панеллю Resources.")

available_ccu = float(input("Поточний баланс CCU: ").strip())
live_rate = float(input("Поточна ставка CCU/год з Resources (0 для безкоштовного runtime): ").strip())
if available_ccu < 0 or live_rate < 0:
    raise ValueError("Баланс і ставка мають бути невід'ємними числами.")

report = load_report()
previous_elapsed = float(report.get("preflight_elapsed_ccu", report.get("preflight_estimated_ccu", 0.0)))
hours = STAGE_HOURS[stage]
projected = live_rate * hours
spent_so_far = max(0.0, TOTAL_CCU - available_ccu)
total_allowance = SPEND_CAP_CCU - spent_so_far
allowance = min(PREFLIGHT_CAP_CCU - previous_elapsed, available_ccu - RESERVE_CCU, total_allowance)
print(f"Оцінка цього етапу: до {projected:.2f} CCU; вже оцінено preflight: {previous_elapsed:.2f}; доступний ліміт: {allowance:.2f}.")
if allowance < 0 or projected > allowance:
    raise RuntimeError("Зупинено до встановлення чи завантаження: оцінка перевищує preflight cap, резерв або загальний бюджет.")

phase_start = time.monotonic()
report.update({
    "started_utc": report.get("started_utc", datetime.now(timezone.utc).isoformat()),
    "model_id": MODEL_ID,
    "budget": {
        "initial_ccu": TOTAL_CCU, "reserve_ccu": RESERVE_CCU,
        "hard_spend_limit_ccu": SPEND_CAP_CCU, "preflight_cap_ccu": PREFLIGHT_CAP_CCU,
        "available_ccu_at_stage_start": available_ccu, "live_rate_ccu_per_hour": live_rate,
        "stage_projection_ccu": projected
    },
    "preflight_elapsed_ccu": previous_elapsed,
    "preflight_estimated_ccu": previous_elapsed + projected,
    "stage": stage_name, "status": "running"
})
save_report(report)
"""),
code(r"""subprocess.check_call([
    sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
    "transformers>=5.24.0,<6", "accelerate>=1.2,<2",
    "huggingface_hub>=1.31.0,<3", "safetensors>=0.8.0,<1", "sentencepiece>=0.2,<1"
])
import transformers
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
if "dory" not in CONFIG_MAPPING_NAMES:
    raise RuntimeError(f"Встановлена версія transformers=={transformers.__version__} не підтримує архітектуру 'dory' (потрібно >=5.24.0).")
print(f"Залежності готові: transformers=={transformers.__version__} (dory підтримується). PyTorch не перевстановлювався.")
"""),
code(r"""import os
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

def fertility(tokenizer):
    sample = "Як безпечно очистити хвіст KV кешу та перевірити функцію evict_tail?"
    words = re.findall(r"[\w'-]+", sample, flags=re.UNICODE)
    count = len(tokenizer(sample, add_special_tokens=False)["input_ids"])
    return {"word_count": len(words), "token_count": count, "tokens_per_word": round(count / max(1, len(words)), 3)}

def finalize_stage_budget(report_obj):
    elapsed_sec = time.monotonic() - phase_start
    elapsed_hours = elapsed_sec / 3600.0
    elapsed_ccu = elapsed_hours * live_rate
    report_obj["stage_elapsed_hours"] = round(elapsed_hours, 6)
    report_obj["stage_elapsed_ccu"] = round(elapsed_ccu, 4)
    report_obj["preflight_elapsed_ccu"] = round(previous_elapsed + elapsed_ccu, 4)
    report_obj["preflight_estimated_ccu"] = report_obj["preflight_elapsed_ccu"]
    return elapsed_ccu

token = read_hf_token()
if stage == "1":
    try:
        # local_dir avoids POSIX symlinks that break on Google Drive FUSE
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        model_path = snapshot_download(repo_id=MODEL_ID, local_dir=str(MODEL_DIR), token=token)
        for sf in sorted(Path(model_path).glob("*.safetensors")):
            with safe_open(str(sf), framework="pt") as handle:
                assert len(handle.keys()) > 0, f"Empty safetensors file: {sf}"
        tokenizer = AutoTokenizer.from_pretrained(model_path, token=token, local_files_only=True)
        fert = fertility(tokenizer)
        elapsed_ccu = finalize_stage_budget(report)
        report.update({
            "model_cache_path": str(model_path), "tokenizer_fertility": fert,
            "status": "cpu_download_complete",
            "stage_completed_utc": datetime.now(timezone.utc).isoformat()
        })
        save_report(report)
        print(f"Українська вибірка: {fert['token_count']} токенів / {fert['word_count']} слів = {fert['tokens_per_word']} токенів на слово.")
        print(f"Витрачено за етап (оцінка за часом): {elapsed_ccu:.3f} CCU")
        print("Checkpoint завантажено. Наступний крок: від'єднати CPU та перемкнутися на L4 або A100.")
    except Exception as exc:
        finalize_stage_budget(report)
        report.update({
            "status": "cpu_download_failed",
            "error": f"{type(exc).__name__}: {exc}",
            "stage_completed_utc": datetime.now(timezone.utc).isoformat()
        })
        save_report(report)
        raise
else:
    gpu = torch.cuda.get_device_properties(0)
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = gpu.total_memory / (1024 ** 3)
    bf16 = torch.cuda.is_bf16_supported()
    report.update({"gpu_name": gpu_name, "gpu_memory_gib": round(gpu_mem, 2), "bf16_supported": bool(bf16), "torch_version": torch.__version__})
    print(f"GPU: {gpu_name}; пам'ять: {gpu_mem:.1f} GiB; BF16: {bf16}")
    if not bf16 or gpu_mem < 20:
        finalize_stage_budget(report)
        report.update({"status": "gpu_gate_failed", "reason": "GPU не проходить BF16 або мінімум 20 GiB."})
        save_report(report)
        raise RuntimeError("Зупинено: потрібен BF16 GPU з щонайменше 20 GiB. T4 не підходить.")
    model = None
    try:
        if (MODEL_DIR / "config.json").is_file() and any(MODEL_DIR.glob("*.safetensors")):
            model_path = str(MODEL_DIR)
        else:
            model_path = snapshot_download(repo_id=MODEL_ID, cache_dir=str(CACHE_DIR), token=token, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(model_path, token=token, local_files_only=True)
        fert = fertility(tokenizer)
        torch.cuda.reset_peak_memory_stats()
        load_start = time.monotonic()
        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map="auto",
            low_cpu_mem_usage=True, token=token, local_files_only=True
        )
        model.eval()
        load_seconds = time.monotonic() - load_start

        prompt = "Як безпечно перевірити функцію Python перед запуском?"
        batch = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=48)
        input_ids = batch["input_ids"].to(model.get_input_embeddings().weight.device)
        attention_mask = batch["attention_mask"].to(input_ids.device)
        with torch.inference_mode():
            logits_ids = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits.float()
            raw_embeds = model.get_input_embeddings()(input_ids)
            embed_norm_dev = float((raw_embeds.float().norm(dim=-1) - 1.0).abs().max().item())
            logits_raw = model(inputs_embeds=raw_embeds.to(dtype=model.dtype), attention_mask=attention_mask, use_cache=False).logits.float()
            norm_embeds = torch.nn.functional.normalize(raw_embeds.float(), p=2, dim=-1, eps=1e-6).to(dtype=model.dtype)
            logits_norm = model(inputs_embeds=norm_embeds, attention_mask=attention_mask, use_cache=False).logits.float()
            max_diff_raw = (logits_ids - logits_raw).abs().max().item()
            max_diff_norm = (logits_ids - logits_norm).abs().max().item()
        gate_pass = max_diff_norm < 1e-3

        gen_start = time.monotonic()
        with torch.inference_mode():
            generated = model.generate(input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=48, do_sample=False, use_cache=True)
        gen_seconds = max(1e-6, time.monotonic() - gen_start)
        new_tokens = int(generated.shape[1] - input_ids.shape[1])
        answer = tokenizer.decode(generated[0][input_ids.shape[1]:], skip_special_tokens=True)
        peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
        tok_per_sec = new_tokens / gen_seconds

        elapsed_ccu = finalize_stage_budget(report)
        report.update({
            "model_cache_path": str(model_path), "tokenizer_fertility": fert,
            "model_load_seconds": round(load_seconds, 2),
            "model_n_recurrent_loops": getattr(model.config, "n_recurrent_loops", None),
            "model_recurrent_kv_cache_mode": getattr(model.config, "recurrent_kv_cache_mode", None),
            "embed_unit_norm_max_dev": embed_norm_dev,
            "gate1_max_logit_abs_diff_raw": max_diff_raw,
            "gate1_max_logit_abs_diff": max_diff_norm, "gate1_threshold": 1e-3,
            "gate1_pass": bool(gate_pass), "smoke_generation_prompt": prompt,
            "smoke_generation_text": answer, "smoke_generation_seconds": round(gen_seconds, 2),
            "smoke_new_tokens": new_tokens, "smoke_tokens_per_sec": round(tok_per_sec, 2),
            "peak_cuda_allocated_gib": round(peak_gib, 2),
            "status": "gate1_pass" if gate_pass else "gate1_failed",
            "stage_completed_utc": datetime.now(timezone.utc).isoformat()
        })
        save_report(report)
        print(f"Embed unit-norm max dev: {embed_norm_dev:.6g}")
        print(f"Gate 1 max |logit diff| (raw): {max_diff_raw:.6g} | (L2-norm): {max_diff_norm:.6g} — {'PASS' if gate_pass else 'FAIL'}; threshold < 1e-3.")
        print(f"Peak allocated VRAM: {peak_gib:.2f} GiB | Smoke speed: {tok_per_sec:.1f} tok/s")
        print("Коротка відповідь:", answer)
        print(f"Оцінена сума preflight (за часом): {report['preflight_elapsed_ccu']:.3f} CCU")
        print("ВАЖЛИВО: зараз же від'єднай GPU runtime (Runtime -> Disconnect and delete runtime), щоб не витрачати CCU!")
        if not gate_pass:
            print("Навчання не запускай; спершу звір нормалізацію embeddings зі специфікацією.")
    except Exception as exc:
        finalize_stage_budget(report)
        report.update({"status": "gpu_check_failed", "error": f"{type(exc).__name__}: {exc}", "stage_completed_utc": datetime.now(timezone.utc).isoformat()})
        save_report(report)
        raise
    finally:
        if model is not None:
            del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
"""),
md("""## Після запуску

Звіт збережений у Google Drive: `MyDrive/DoryHopfield/preflight_report.json`. Перевір його статус та суму CCU. **Одразу від'єднай runtime після завершення**, щоб не палити кредити з ліміту 200 CCU у простої.

Якщо Gate 1 не пройдено, не запускай навчання, доки не буде звірено правило нормалізації embeddings із моделлю. Перед Phase 1 / Phase 2 перерахуй бюджет через `colab/scripts/forecast_ccu.py` за виміряним throughput і живою ставкою CCU/год.
""")
]

notebook = {
    "cells": cells,
    "metadata": {
        "colab": {"name": "DORY_COLAB_PREFLIGHT.ipynb", "provenance": [], "gpuType": "L4"},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}
    },
    "nbformat": 4,
    "nbformat_minor": 5
}
(root.parent / "DORY_COLAB_PREFLIGHT.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")

readme = """# Dory Hopfield — стартовий комплект для Colab

## Готові файли

- ../DORY_COLAB_PREFLIGHT.ipynb — ноутбук для двоетапного preflight без ручного написання коду в Colab.
- config.json — ліміти бюджету (200 CCU, 40 резерв, 160 стеля) й початкові цілі.
- requirements-preflight.txt — залежності перевірки (`transformers>=5.24.0` для `dory`); PyTorch не перевстановлюється.
- dory_hopfield.py — винесена зі специфікації PyTorch-реалізація (`HopfieldResamplerProjector`, `hopfield_refine`, `assemble_dual_channel_batch`, `chunked_ce_and_kd_loss`).
- schemas/triplet.schema.json — JSON Schema для навчальних triplets.
- scripts/validate_triplets.py — локальна перевірка JSONL перед завантаженням на Drive.
- scripts/forecast_ccu.py — перевірка бюджету перед Phase 1 / Phase 2 за виміряним `tok/s` і ставкою CCU/год.
- tests/test_dory_hopfield.py — локальні CPU-тести без витрат CCU.
- ../DORY_HOPFIELD_ARCHITECTURE_SPEC.md — повна архітектурна специфікація.

## Підготовка

1. Відкрий сторінку моделі Dory на Hugging Face, прийми умови, якщо сайт цього вимагає, і створи access token.
2. У Colab додай token як Secret з назвою HF_TOKEN та дозволь ноутбуку його читати. Не вставляй token у клітинку.
3. Завантаж `DORY_COLAB_PREFLIGHT.ipynb` у Colab. Обери **CPU runtime**, запусти всі клітинки, введи `1`, поточний баланс і ставку з **Resources**. Checkpoint буде на Drive; потрібно щонайменше 10 GiB вільного місця.
4. Від'єднай runtime. Зміни тип на L4 або A100, знову відкрий ноутбук, запусти клітинки, введи 2, баланс і ставку. T4 не проходить BF16.
5. Переглянь MyDrive/DoryHopfield/preflight_report.json. Preflight має стелю 8 CCU, резерв — 40, загальні витрати — не більш як 160 із 200.

У Colab вводяться лише прості числа та номер етапу; код писати не потрібно. Ставки змінюються, а перевірка не може від'єднати runtime при зміні ставки. Стеж за Resources і від'єднай runtime після завершення.

## Результат перевірки

Етап 1 перевіряє місце на Drive, завантаження checkpoint, підтримку `dory` у `transformers` та українську токенізацію. Етап 2 перевіряє BF16 GPU з щонайменше 20 GiB, різницю logits для `input_ids` та `inputs_embeds` (Gate 1, поріг менше 1e-3), відхилення норми `embed_tokens` і коротку greedy генерацію.

Після preflight перед запуском навчання перерахуй ліміт через:
`python colab/scripts/forecast_ccu.py --available-ccu <баланс> --rate <CCU/год> --tok-per-sec <виміряні_tok_s>`

## Посилання

- Colab FAQ: https://research.google.com/colaboratory/faq.html
- Transformers Dory: https://huggingface.co/docs/transformers/main/model_doc/dory
- NeMo AutoModel Dory: https://docs.nvidia.com/nemo/automodel/model-coverage/large-language-models/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16
"""
(root / "README.md").write_text(readme, encoding="utf-8")

config = {
    "project": "Dory1.0-4B + Dual-Channel Modern Hopfield Memory",
    "status": "preflight_scaffold_only",
    "compute_budget": {"initial_ccu": 200, "reserve_ccu": 40, "hard_spend_limit_ccu": 160, "phase_0_preflight_cap_ccu": 8},
    "backbone": {"model_id": "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", "dtype": "bfloat16", "min_transformers_version": "5.24.0", "min_gpu_memory_gib": 20, "recommended_gpu": ["L4", "A100"]},
    "training_targets_from_spec": {"phase_1_warmup_tokens": 15000000, "phase_1_ccu_cap": 25, "phase_2_initial_student_tokens": 45000000, "phase_2_expand_only_after_budget_reforecast": 65000000, "phase_2_ccu_cap_including_validation": 100},
    "data": {"train_file": "train_triplets.jsonl", "validation_file": "val_triplets.jsonl", "candidate_count": 30, "supported_modes": ["dual", "vec_only", "null_distractor", "text_replay"], "loop_targets": [1, 2, 4]},
    "notes": ["Targets are planning values, not permission to start training.", "Reforecast from live CCU rate and measured end-to-end throughput.", "Do not embed the 12M-35M laptop index in Colab."]
}
(root / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

schema = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Dory Hopfield training triplet",
    "description": "One JSON object per line. Cross-field mode, mask, probability and is_empty rules are enforced by the companion validator.",
    "type": "object",
    "required": ["id", "mode", "num_loops_target", "lang", "prefix_text", "channel_a_text", "user_query", "assistant_target", "teacher_full_text", "cand_vectors_idx", "cand_mask", "hopfield_probs", "query_vec_idx", "is_empty", "include_mem"],
    "properties": {
        "id": {"type": "string", "minLength": 1},
        "mode": {"enum": ["dual", "vec_only", "null_distractor", "text_replay"]},
        "num_loops_target": {"enum": [1, 2, 4]},
        "lang": {"enum": ["en", "uk"]},
        "prefix_text": {"type": "string"},
        "channel_a_text": {"type": "string"},
        "user_query": {"type": "string", "minLength": 1},
        "assistant_target": {"type": "string", "minLength": 1},
        "teacher_full_text": {"type": "string"},
        "cand_vectors_idx": {"type": "array", "minItems": 30, "maxItems": 30, "items": {"type": "integer", "minimum": 0, "maximum": 4294967295}},
        "cand_mask": {"type": "array", "minItems": 30, "maxItems": 30, "items": {"type": "boolean"}},
        "hopfield_probs": {"type": "array", "minItems": 30, "maxItems": 30, "items": {"type": "number", "minimum": 0, "maximum": 1}},
        "query_vec_idx": {"type": "integer", "minimum": 0, "maximum": 4294967295},
        "is_empty": {"type": "boolean"},
        "include_mem": {"type": "boolean"},
        "source_repo": {"type": "string"},
        "source_document": {"type": "string"},
        "source_chunk_id": {"type": "string"},
        "split_group": {"type": "string"}
    },
    "additionalProperties": True
}
(root / "schemas" / "triplet.schema.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")

validator = r'''#!/usr/bin/env python3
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
'''
(root / "scripts" / "validate_triplets.py").write_text(validator, encoding="utf-8")

(root / "requirements-preflight.txt").write_text("""transformers>=5.24.0,<6
accelerate>=1.2,<2
huggingface_hub>=1.31.0,<3
safetensors>=0.8.0,<1
sentencepiece>=0.2,<1
# PyTorch is supplied by Colab and intentionally is not pinned here.
""", encoding="utf-8")

print("Generated notebook and starter files under", root)
