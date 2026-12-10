#!/usr/bin/env python3
"""Forecast Google Colab CCU spend against the 200-CCU / 40-reserve / 160-cap budget."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.json"


def compute_forecast(
    available_ccu: float,
    live_rate_ccu_per_hour: float,
    measured_tokens_per_sec: float,
    phase1_tokens: int,
    phase2_tokens: int,
    export_ccu: float,
    overhead_factor: float,
    config: dict,
) -> dict:
    budget = config["compute_budget"]
    total_ccu = float(budget["initial_ccu"])
    reserve_ccu = float(budget["reserve_ccu"])
    hard_limit_ccu = float(budget["hard_spend_limit_ccu"])

    if available_ccu < 0 or live_rate_ccu_per_hour < 0 or measured_tokens_per_sec <= 0:
        raise ValueError("available_ccu >= 0, live_rate >= 0, measured_tokens_per_sec > 0 required.")
    if overhead_factor < 1.0:
        raise ValueError("overhead_factor must be >= 1.0.")

    spent_so_far = max(0.0, total_ccu - available_ccu)
    ccu_per_1m_tokens = (live_rate_ccu_per_hour * 1_000_000.0) / (measured_tokens_per_sec * 3600.0)
    ccu_per_1m_effective = ccu_per_1m_tokens * overhead_factor

    phase1_proj = (phase1_tokens / 1_000_000.0) * ccu_per_1m_effective
    phase2_proj = (phase2_tokens / 1_000_000.0) * ccu_per_1m_effective
    total_projected_spend = spent_so_far + phase1_proj + phase2_proj + export_ccu

    safe_remaining_budget = min(hard_limit_ccu - spent_so_far, available_ccu - reserve_ccu)
    remaining_needed = phase1_proj + phase2_proj + export_ccu
    fits_budget = total_projected_spend <= hard_limit_ccu and (available_ccu - remaining_needed) >= reserve_ccu

    max_affordable_tokens = 0
    if ccu_per_1m_effective > 0:
        max_affordable_tokens = int(max(0.0, safe_remaining_budget - export_ccu) / ccu_per_1m_effective * 1_000_000.0)

    return {
        "spent_so_far_ccu": round(spent_so_far, 3),
        "available_ccu": round(available_ccu, 3),
        "reserve_ccu": reserve_ccu,
        "hard_spend_limit_ccu": hard_limit_ccu,
        "live_rate_ccu_per_hour": live_rate_ccu_per_hour,
        "measured_tokens_per_sec": measured_tokens_per_sec,
        "overhead_factor": overhead_factor,
        "ccu_per_1m_tokens_raw": round(ccu_per_1m_tokens, 3),
        "ccu_per_1m_tokens_effective": round(ccu_per_1m_effective, 3),
        "phase1_projected_ccu": round(phase1_proj, 3),
        "phase2_projected_ccu": round(phase2_proj, 3),
        "export_allowance_ccu": round(export_ccu, 3),
        "total_projected_spend_ccu": round(total_projected_spend, 3),
        "projected_remaining_ccu": round(available_ccu - remaining_needed, 3),
        "fits_200_ccu_budget": bool(fits_budget),
        "max_affordable_tokens_within_cap": max_affordable_tokens,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available-ccu", type=float, required=True, help="Current Colab CCU balance from Resources")
    parser.add_argument("--rate", type=float, required=True, help="Live Colab burn rate in CCU/hour")
    parser.add_argument("--tok-per-sec", type=float, required=True, help="Measured end-to-end training tokens/sec")
    parser.add_argument("--phase1-tokens", type=int, default=15_000_000)
    parser.add_argument("--phase2-tokens", type=int, default=45_000_000)
    parser.add_argument("--export-ccu", type=float, default=15.0)
    parser.add_argument("--overhead", type=float, default=1.15, help="Multiplier for validation/checkpoint/warmup")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    result = compute_forecast(
        available_ccu=args.available_ccu,
        live_rate_ccu_per_hour=args.rate,
        measured_tokens_per_sec=args.tok_per_sec,
        phase1_tokens=args.phase1_tokens,
        phase2_tokens=args.phase2_tokens,
        export_ccu=args.export_ccu,
        overhead_factor=args.overhead,
        config=cfg,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["fits_200_ccu_budget"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
