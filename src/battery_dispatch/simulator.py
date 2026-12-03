"""Step-by-step physical and two-market battery dispatch simulator."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from battery_dispatch.config import BatteryConfig, StrategyConfig
from battery_dispatch.data_loader import MarketStep
from battery_dispatch.signals import CausalRollingWindow, MarketSignal, evaluate_market_signal

_EPS = 1e-9


@dataclass(frozen=True)
class StepRecord:
    """Complete physical and financial state logged at each 30-minute step."""

    timestamp: datetime
    price_m1: float
    price_m2: float
    ec_m1_mw: float
    ed_m1_mw: float
    ec_m2_mw: float
    ed_m2_mw: float
    soc_mwh: float
    capacity_mwh: float
    avg_stored_cost_gbp_per_mwh: float
    tp_gbp: float
    cycles_delta: float
    cumulative_cycles: float
    charge_loss_mwh: float
    discharge_loss_mwh: float
    idle_hours: float
    relaxed: bool


class BatterySimulator:
    """Causal two-market battery dispatch engine.

    Enforces:
    - Shared max charge/discharge power limit across Market 1 (0.5h) & Market 2 (1.0h)
    - Mutual exclusivity of charging and discharging at every 30-minute step
    - Market 2 hourly power lock across :00 and :30 with energy reservation at :00
    - Charge/discharge efficiency losses (CE, DE)
    - Compound storage capacity degradation per equivalent cycle
    """

    def __init__(self, battery: BatteryConfig, strategy: StrategyConfig) -> None:
        self.battery = battery
        self.strategy = strategy

        # Dynamic battery state
        self._soc_mwh: float = battery.initial_soc_mwh
        self._capacity_mwh: float = battery.initial_capacity_mwh
        self._avg_stored_cost: float = 0.0  # weighted-average all-in £/MWh stored
        self._cumulative_cycles: float = 0.0
        self._idle_hours: float = 0.0

        # Market 2 hourly commitment carried from :00 to :30
        self._locked_m2_ec_mw: float = 0.0
        self._locked_m2_ed_mw: float = 0.0

        # Strictly causal rolling price windows (48 steps/day for M1, 24 steps/day for M2)
        self._window_m1 = CausalRollingWindow(max_size=strategy.window_days * 48)
        self._window_m2 = CausalRollingWindow(max_size=strategy.window_days * 24)

    def run(self, steps: list[MarketStep]) -> list[StepRecord]:
        """Run the causal simulation over an aligned sequence of 30-minute steps."""
        records: list[StepRecord] = []
        for step in steps:
            records.append(self._step(step))
        return records

    def _effective_thresholds(self) -> tuple[float, float, float, bool]:
        """Return (buy_pct, sell_pct, min_margin_pct, is_relaxed) based on idle time."""
        cfg = self.strategy
        if self._idle_hours >= cfg.idle_tolerance_hours:
            buy_pct = min(49.0, cfg.buy_percentile + cfg.idle_percentile_relax)
            sell_pct = max(51.0, cfg.sell_percentile - cfg.idle_percentile_relax)
            margin_pct = max(0.0, cfg.min_profit_margin_pct - cfg.idle_margin_relax_pct)
            return buy_pct, sell_pct, margin_pct, True
        return cfg.buy_percentile, cfg.sell_percentile, cfg.min_profit_margin_pct, False

    def _breakeven_sell_price(self) -> float:
        """Grid export price (£/MWh) needed to break even after discharge efficiency (DE)."""
        return self._avg_stored_cost / self.battery.discharge_efficiency

    def _min_sell_price(self, eff_margin_pct: float) -> float:
        """Minimum sell price including the required profit margin."""
        breakeven = self._breakeven_sell_price()
        margin = eff_margin_pct / 100.0
        return breakeven + margin * abs(breakeven)

    def _step(self, step: MarketStep) -> StepRecord:
        """Evaluate causal signals, allocate power, update state, and record history."""
        buy_pct, sell_pct, eff_margin_pct, relaxed = self._effective_thresholds()
        min_sell = self._min_sell_price(eff_margin_pct)

        can_buy = (self._capacity_mwh - self._soc_mwh) > _EPS
        can_sell = self._soc_mwh > _EPS

        m1_active = "market_1" in self.strategy.active_markets
        m2_active = "market_2" in self.strategy.active_markets

        sig_m1 = (
            evaluate_market_signal(
                market="market_1",
                price=step.price_m1,
                window=self._window_m1,
                min_samples=self.strategy.min_warmup_days * 48,
                buy_percentile=buy_pct,
                sell_percentile=sell_pct,
                min_sell_price=min_sell,
                can_buy=can_buy,
                can_sell=can_sell,
                sizing_mode=self.strategy.sizing_mode,
                min_power_fraction=self.strategy.min_power_fraction,
            )
            if m1_active
            else MarketSignal("market_1", "HOLD", step.price_m1, 50.0, 0.0)
        )

        if step.is_full_hour:
            sig_m2 = (
                evaluate_market_signal(
                    market="market_2",
                    price=step.price_m2,
                    window=self._window_m2,
                    min_samples=self.strategy.min_warmup_days * 24,
                    buy_percentile=buy_pct,
                    sell_percentile=sell_pct,
                    min_sell_price=min_sell,
                    can_buy=can_buy,
                    can_sell=can_sell,
                    sizing_mode=self.strategy.sizing_mode,
                    min_power_fraction=self.strategy.min_power_fraction,
                )
                if m2_active
                else MarketSignal("market_2", "HOLD", step.price_m2, 50.0, 0.0)
            )
            ec_m1, ed_m1, ec_m2, ed_m2 = self._resolve_full_hour(sig_m1, sig_m2)
            self._locked_m2_ec_mw = ec_m2
            self._locked_m2_ed_mw = ed_m2
        else:
            ec_m1, ed_m1, ec_m2, ed_m2 = self._resolve_half_hour(sig_m1)

        record = self._apply_physics(step, ec_m1, ed_m1, ec_m2, ed_m2, relaxed)

        # Strictly causal update: add current prices AFTER making the dispatch decision
        self._window_m1.add(step.price_m1)
        if step.is_full_hour:
            self._window_m2.add(step.price_m2)

        return record

    def _resolve_full_hour(
        self,
        sig_m1: MarketSignal,
        sig_m2: MarketSignal,
    ) -> tuple[float, float, float, float]:
        """Decide Market 1 (0.5h) and Market 2 (1.0h) power commitments at :00."""
        actions = {s.action for s in (sig_m1, sig_m2) if s.action != "HOLD"}
        if not actions:
            return 0.0, 0.0, 0.0, 0.0

        # Resolve BUY vs. SELL conflict with SoC-based tie-breaker
        if len(actions) == 2:
            soc_ratio = self._soc_mwh / self._capacity_mwh
            chosen_action = "SELL" if soc_ratio > 0.5 else "BUY"
        else:
            chosen_action = next(iter(actions))

        candidates = [s for s in (sig_m1, sig_m2) if s.action == chosen_action]

        # Prioritize cheapest market when buying, highest-priced market when selling
        candidates.sort(key=lambda s: s.price, reverse=(chosen_action == "SELL"))

        ec_m1 = ed_m1 = ec_m2 = ed_m2 = 0.0
        ce = self.battery.charge_efficiency
        de = self.battery.discharge_efficiency

        if chosen_action == "BUY":
            rem_power = self.battery.max_charge_mw
            rem_space = max(0.0, self._capacity_mwh - self._soc_mwh)

            for sig in candidates:
                duration_h = 1.0 if sig.market == "market_2" else 0.5
                target_mw = self.battery.max_charge_mw * sig.power_fraction
                max_by_space = rem_space / (ce * duration_h)
                committed = min(target_mw, rem_power, max_by_space)
                committed = max(0.0, committed)

                if sig.market == "market_1":
                    ec_m1 = committed
                else:
                    ec_m2 = committed

                rem_power -= committed
                rem_space -= committed * duration_h * ce
        else:
            rem_power = self.battery.max_discharge_mw
            rem_soc = max(0.0, self._soc_mwh)

            for sig in candidates:
                duration_h = 1.0 if sig.market == "market_2" else 0.5
                target_mw = self.battery.max_discharge_mw * sig.power_fraction
                max_by_soc = (rem_soc * de) / duration_h
                committed = min(target_mw, rem_power, max_by_soc)
                committed = max(0.0, committed)

                if sig.market == "market_1":
                    ed_m1 = committed
                else:
                    ed_m2 = committed

                rem_power -= committed
                rem_soc -= (committed * duration_h) / de

        return ec_m1, ed_m1, ec_m2, ed_m2

    def _resolve_half_hour(self, sig_m1: MarketSignal) -> tuple[float, float, float, float]:
        """Keep Market 2 locked from :00 and allocate any remaining headroom to Market 1."""
        ec_m2 = self._locked_m2_ec_mw
        ed_m2 = self._locked_m2_ed_mw
        ec_m1 = 0.0
        ed_m1 = 0.0

        dt = self.strategy.step_hours
        ce = self.battery.charge_efficiency
        de = self.battery.discharge_efficiency

        # Enforce mutual exclusivity with Market 2's active commitment
        if ec_m2 > _EPS:
            if sig_m1.action == "BUY":
                rem_power = max(0.0, self.battery.max_charge_mw - ec_m2)
                rem_space = max(0.0, self._capacity_mwh - self._soc_mwh - ec_m2 * dt * ce)
                target_mw = self.battery.max_charge_mw * sig_m1.power_fraction
                ec_m1 = max(0.0, min(target_mw, rem_power, rem_space / (ce * dt)))
        elif ed_m2 > _EPS:
            if sig_m1.action == "SELL":
                rem_power = max(0.0, self.battery.max_discharge_mw - ed_m2)
                rem_soc = max(0.0, self._soc_mwh - (ed_m2 * dt) / de)
                target_mw = self.battery.max_discharge_mw * sig_m1.power_fraction
                ed_m1 = max(0.0, min(target_mw, rem_power, (rem_soc * de) / dt))
        else:
            if sig_m1.action == "BUY":
                rem_space = max(0.0, self._capacity_mwh - self._soc_mwh)
                target_mw = self.battery.max_charge_mw * sig_m1.power_fraction
                ec_m1 = max(0.0, min(target_mw, self.battery.max_charge_mw, rem_space / (ce * dt)))
            elif sig_m1.action == "SELL":
                target_mw = self.battery.max_discharge_mw * sig_m1.power_fraction
                ed_m1 = max(0.0, min(target_mw, self.battery.max_discharge_mw, (self._soc_mwh * de) / dt))

        return ec_m1, ed_m1, ec_m2, ed_m2

    def _apply_physics(
        self,
        step: MarketStep,
        ec_m1: float,
        ed_m1: float,
        ec_m2: float,
        ed_m2: float,
        relaxed: bool,
    ) -> StepRecord:
        """Apply state-of-charge, cash flow, cycle wear, and compound degradation equations."""
        dt = self.strategy.step_hours
        ce = self.battery.charge_efficiency
        de = self.battery.discharge_efficiency
        tsc_prev = self._capacity_mwh
        soc_prev = self._soc_mwh

        # Grid-side energies (MWh)
        e_chg_m1 = ec_m1 * dt
        e_chg_m2 = ec_m2 * dt
        e_chg_total = e_chg_m1 + e_chg_m2

        e_dis_m1 = ed_m1 * dt
        e_dis_m2 = ed_m2 * dt
        e_dis_total = e_dis_m1 + e_dis_m2

        # Efficiency losses (MWh)
        stored_added = e_chg_total * ce
        charge_loss = e_chg_total - stored_added

        stored_drawn = e_dis_total / de
        discharge_loss = stored_drawn - e_dis_total

        # State of charge transition: SO_t = SO_{t-1} + E_chg * CE - E_dis / DE
        soc_new = soc_prev + stored_added - stored_drawn
        if abs(soc_new) < _EPS:
            soc_new = 0.0

        # Raw transaction cash flow: TP_t
        tp_gbp = -(e_chg_m1 * step.price_m1 + e_chg_m2 * step.price_m2) + (
            e_dis_m1 * step.price_m1 + e_dis_m2 * step.price_m2
        )

        # Equivalent cycles: (E_chg + E_dis) / (2 * TSC)
        cycles_delta = (e_chg_total + e_dis_total) / (2.0 * tsc_prev)

        # Update weighted-average stored energy cost (£/MWh stored)
        if stored_added > _EPS:
            grid_buy_cost = e_chg_m1 * step.price_m1 + e_chg_m2 * step.price_m2
            self._avg_stored_cost = (soc_prev * self._avg_stored_cost + grid_buy_cost) / (
                soc_prev + stored_added
            )
        elif soc_new <= _EPS:
            self._avg_stored_cost = 0.0

        # Compound storage volume degradation: TSC_t = TSC_{t-1} * (1 - r)^(delta_cycles)
        tsc_new = tsc_prev * ((1.0 - self.battery.degradation_rate) ** cycles_delta)
        soc_new = min(max(0.0, soc_new), tsc_new)

        self._soc_mwh = soc_new
        self._capacity_mwh = tsc_new
        self._cumulative_cycles += cycles_delta

        # Idle timer update
        if (e_chg_total + e_dis_total) > _EPS:
            self._idle_hours = 0.0
        else:
            self._idle_hours += dt

        return StepRecord(
            timestamp=step.timestamp,
            price_m1=step.price_m1,
            price_m2=step.price_m2,
            ec_m1_mw=ec_m1,
            ed_m1_mw=ed_m1,
            ec_m2_mw=ec_m2,
            ed_m2_mw=ed_m2,
            soc_mwh=self._soc_mwh,
            capacity_mwh=self._capacity_mwh,
            avg_stored_cost_gbp_per_mwh=self._avg_stored_cost,
            tp_gbp=tp_gbp,
            cycles_delta=cycles_delta,
            cumulative_cycles=self._cumulative_cycles,
            charge_loss_mwh=charge_loss,
            discharge_loss_mwh=discharge_loss,
            idle_hours=self._idle_hours,
            relaxed=relaxed,
        )
