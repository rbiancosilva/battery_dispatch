"""Command-line interface and CSV export for the battery dispatch simulator."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

from battery_dispatch.config import BatteryConfig, SCENARIOS, StrategyConfig
from battery_dispatch.data_loader import load_aligned_data
from battery_dispatch.metrics import SimulationMetrics, compute_metrics, format_metrics_summary
from battery_dispatch.simulator import BatterySimulator, StepRecord


def export_records_csv(records: list[StepRecord], output_path: Path) -> None:
    """Write step-by-step simulation dispatch log to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(asdict(records[0]).keys())
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            row = asdict(rec)
            row["timestamp"] = rec.timestamp.strftime("%Y-%m-%d %H:%M")
            writer.writerow(row)


def export_summary_csv(metrics_list: list[SimulationMetrics], output_path: Path) -> None:
    """Write aggregated scenario KPIs to a comparison CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(asdict(metrics_list[0]).keys())
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for m in metrics_list:
            writer.writerow(asdict(m))


def export_run_config(strategies: list[StrategyConfig], output_path: Path) -> None:
    """Save the exact strategy profile parameters used for reproducibility."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"profiles": [asdict(s) for s in strategies]}
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run causal two-market battery arbitrage dispatch simulations.",
    )
    parser.add_argument(
        "--market1",
        default="data/market_1.csv",
        help="Path to Market 1 half-hourly price CSV.",
    )
    parser.add_argument(
        "--market2",
        default="data/market_2.csv",
        help="Path to Market 2 hourly price CSV.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional directory to export dispatch CSVs, summary.csv, and run_config.json.",
    )

    # Profile selection & profile variable overrides
    parser.add_argument(
        "--scenario",
        default="all",
        choices=[*SCENARIOS.keys(), "all"],
        help="Preset profile to run (default: all).",
    )
    parser.add_argument(
        "--markets",
        nargs="+",
        default=["market_1", "market_2"],
        choices=["market_1", "market_2"],
        help="Active markets to dispatch into (default: market_1 market_2).",
    )
    parser.add_argument("--window-days", type=int, default=None, help="Rolling lookback window (days).")
    parser.add_argument("--buy-percentile", type=float, default=None, help="Buy price percentile (0-100).")
    parser.add_argument("--sell-percentile", type=float, default=None, help="Sell price percentile (0-100).")
    parser.add_argument("--min-margin-pct", type=float, default=None, help="Minimum profit margin (%%).")
    parser.add_argument(
        "--sizing",
        default=None,
        choices=["proportional", "all_in"],
        help="Power sizing mode ('proportional' or 'all_in').",
    )
    parser.add_argument(
        "--min-power-fraction",
        type=float,
        default=None,
        help="Minimum proportional power bite in (0, 1].",
    )
    parser.add_argument(
        "--idle-tolerance-hours",
        type=float,
        default=None,
        help="Hours of idleness before relaxing thresholds.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    steps = load_aligned_data(args.market1, args.market2)
    battery = BatteryConfig()

    scenario_names = list(SCENARIOS.keys()) if args.scenario == "all" else [args.scenario]
    all_metrics: list[SimulationMetrics] = []
    executed_strategies: list[StrategyConfig] = []

    for name in scenario_names:
        overrides: dict[str, object] = {"active_markets": tuple(args.markets)}
        if args.window_days is not None:
            overrides["window_days"] = args.window_days
        if args.buy_percentile is not None:
            overrides["buy_percentile"] = args.buy_percentile
        if args.sell_percentile is not None:
            overrides["sell_percentile"] = args.sell_percentile
        if args.min_margin_pct is not None:
            overrides["min_profit_margin_pct"] = args.min_margin_pct
        if args.sizing is not None:
            overrides["sizing_mode"] = args.sizing
        if args.min_power_fraction is not None:
            overrides["min_power_fraction"] = args.min_power_fraction
        if args.idle_tolerance_hours is not None:
            overrides["idle_tolerance_hours"] = args.idle_tolerance_hours

        strategy = replace(SCENARIOS[name], **overrides)
        executed_strategies.append(strategy)

        sim = BatterySimulator(battery=battery, strategy=strategy)
        records = sim.run(steps)
        metrics = compute_metrics(records, battery, strategy)
        all_metrics.append(metrics)
        print(format_metrics_summary(metrics))
        print()

        if args.output_dir is not None:
            out_dir = Path(args.output_dir)
            export_records_csv(records, out_dir / f"dispatch_{name}.csv")

    if args.output_dir is not None and all_metrics:
        out_dir = Path(args.output_dir)
        export_summary_csv(all_metrics, out_dir / "summary.csv")
        export_run_config(executed_strategies, out_dir / "run_config.json")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
