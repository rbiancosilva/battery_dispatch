"""Configuration dataclasses for battery specifications and dispatch strategies."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BatteryConfig:
    """Physical and financial parameters of the battery asset.

    Default grid-scale battery specifications:
    - 2 MW max charge/discharge power (shared across markets)
    - 4 MWh initial storage volume (TSC_0), starting empty (SO_0 = 0)
    - 5% loss on charge (CE = 0.95) and 5% loss on discharge (DE = 0.95)
    - 0.001% compound storage degradation per equivalent cycle
    - £500,000 capex over 10-year lifetime (£50,000/year annualized)
    - £5,000/year fixed operational cost
    """

    max_charge_mw: float = 2.0
    max_discharge_mw: float = 2.0
    initial_capacity_mwh: float = 4.0
    initial_soc_mwh: float = 0.0
    charge_loss_fraction: float = 0.05
    discharge_loss_fraction: float = 0.05
    degradation_per_cycle_pct: float = 0.001
    capex_gbp: float = 500_000.0
    rated_cycles: float = 5_000.0
    fixed_opex_gbp_per_year: float = 5_000.0
    lifetime_years: float = 10.0

    def __post_init__(self) -> None:
        if self.max_charge_mw <= 0 or self.max_discharge_mw <= 0:
            raise ValueError("Charge and discharge power limits must be positive.")
        if self.initial_capacity_mwh <= 0:
            raise ValueError("Initial storage capacity must be positive.")
        if not (0.0 <= self.initial_soc_mwh <= self.initial_capacity_mwh):
            raise ValueError("Initial SoC must lie between 0 and initial_capacity_mwh.")
        if not (0.0 <= self.charge_loss_fraction < 1.0):
            raise ValueError("charge_loss_fraction must be in [0, 1).")
        if not (0.0 <= self.discharge_loss_fraction < 1.0):
            raise ValueError("discharge_loss_fraction must be in [0, 1).")
        if self.degradation_per_cycle_pct < 0:
            raise ValueError("degradation_per_cycle_pct cannot be negative.")
        if self.rated_cycles <= 0:
            raise ValueError("rated_cycles must be positive.")
        if self.lifetime_years <= 0:
            raise ValueError("lifetime_years must be positive.")

    @property
    def charge_efficiency(self) -> float:
        """Fraction of grid import retained in storage (CE)."""
        return 1.0 - self.charge_loss_fraction

    @property
    def discharge_efficiency(self) -> float:
        """Fraction of stored energy delivered to the grid (DE)."""
        return 1.0 - self.discharge_loss_fraction

    @property
    def degradation_rate(self) -> float:
        """Fractional capacity loss per equivalent cycle (e.g., 0.001% -> 1e-5)."""
        return self.degradation_per_cycle_pct / 100.0

    @property
    def annualized_capex_gbp(self) -> float:
        """Straight-line annualized battery capex (£/year)."""
        return self.capex_gbp / self.lifetime_years


@dataclass(frozen=True)
class StrategyConfig:
    """Configurable parameters for the causal rolling arbitrage strategy."""

    name: str = "moderate"
    window_days: int = 14
    min_warmup_days: int = 1
    buy_percentile: float = 20.0
    sell_percentile: float = 80.0
    min_profit_margin_pct: float = 5.0
    sizing_mode: str = "proportional"  # "proportional" or "all_in"
    min_power_fraction: float = 0.25
    idle_tolerance_hours: float = 24.0
    idle_percentile_relax: float = 10.0
    idle_margin_relax_pct: float = 5.0
    active_markets: tuple[str, ...] = ("market_1", "market_2")
    step_hours: float = 0.5

    def __post_init__(self) -> None:
        if self.window_days < 1:
            raise ValueError("window_days must be at least 1.")
        if self.min_warmup_days < 0:
            raise ValueError("min_warmup_days cannot be negative.")
        if not (0.0 < self.buy_percentile < self.sell_percentile < 100.0):
            raise ValueError("Require 0 < buy_percentile < sell_percentile < 100.")
        if self.sizing_mode not in ("proportional", "all_in"):
            raise ValueError("sizing_mode must be 'proportional' or 'all_in'.")
        if not (0.0 < self.min_power_fraction <= 1.0):
            raise ValueError("min_power_fraction must be in (0, 1].")
        if self.step_hours != 0.5:
            raise ValueError("Base simulation step_hours must be 0.5 (30 minutes).")
        valid_markets = {"market_1", "market_2"}
        if not self.active_markets or not set(self.active_markets).issubset(valid_markets):
            raise ValueError("active_markets must be a non-empty subset of {'market_1', 'market_2'}.")


SCENARIOS: dict[str, StrategyConfig] = {
    "conservative": StrategyConfig(
        name="conservative",
        window_days=21,
        min_warmup_days=2,
        buy_percentile=15.0,
        sell_percentile=85.0,
        min_profit_margin_pct=15.0,
        min_power_fraction=0.25,
        idle_tolerance_hours=48.0,
        idle_percentile_relax=5.0,
        idle_margin_relax_pct=5.0,
    ),
    "moderate": StrategyConfig(
        name="moderate",
        window_days=14,
        min_warmup_days=1,
        buy_percentile=20.0,
        sell_percentile=80.0,
        min_profit_margin_pct=5.0,
        min_power_fraction=0.25,
        idle_tolerance_hours=24.0,
        idle_percentile_relax=10.0,
        idle_margin_relax_pct=5.0,
    ),
    "aggressive": StrategyConfig(
        name="aggressive",
        window_days=7,
        min_warmup_days=1,
        buy_percentile=30.0,
        sell_percentile=70.0,
        min_profit_margin_pct=0.0,
        min_power_fraction=0.40,
        idle_tolerance_hours=12.0,
        idle_percentile_relax=10.0,
        idle_margin_relax_pct=0.0,
    ),
}
