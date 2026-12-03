"""Causal two-market grid-scale battery arbitrage dispatch simulator."""

from battery_dispatch.config import BatteryConfig, SCENARIOS, StrategyConfig
from battery_dispatch.data_loader import MarketStep, load_aligned_data
from battery_dispatch.metrics import SimulationMetrics, compute_metrics, format_metrics_summary
from battery_dispatch.simulator import BatterySimulator, StepRecord

__all__ = [
    "BatteryConfig",
    "BatterySimulator",
    "MarketStep",
    "SCENARIOS",
    "SimulationMetrics",
    "StepRecord",
    "StrategyConfig",
    "compute_metrics",
    "format_metrics_summary",
    "load_aligned_data",
]
