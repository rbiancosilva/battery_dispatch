"""Unit tests verifying physical, market, causal, and financial invariants."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta

from battery_dispatch.config import BatteryConfig, StrategyConfig
from battery_dispatch.data_loader import MarketStep, repair_dst_timestamps
from battery_dispatch.metrics import compute_metrics
from battery_dispatch.signals import CausalRollingWindow, evaluate_market_signal
from battery_dispatch.simulator import BatterySimulator


def _make_steps(
    prices_m1: list[float],
    prices_m2: list[float] | None = None,
    start: datetime = datetime(2020, 1, 1, 0, 0),
) -> list[MarketStep]:
    """Helper to build an aligned 30-minute MarketStep sequence for testing."""
    if prices_m2 is None:
        prices_m2 = list(prices_m1)
    steps: list[MarketStep] = []
    for i, p1 in enumerate(prices_m1):
        ts = start + timedelta(minutes=30 * i)
        # Keep Market 2 constant across :00 and :30 of each hour
        p2 = prices_m2[i - (i % 2)]
        steps.append(MarketStep(ts, ts.minute == 0, p1, p2))
    return steps


class TestBatterySimulator(unittest.TestCase):
    def test_warmup_holds_until_min_samples_collected(self) -> None:
        battery = BatteryConfig()
        strategy = StrategyConfig(
            window_days=2,
            min_warmup_days=1,
            buy_percentile=30.0,
            sell_percentile=70.0,
        )
        # 48 steps = 1 day of alternating extreme prices
        prices = [10.0 if i % 2 == 0 else 200.0 for i in range(60)]
        records = BatterySimulator(battery, strategy).run(_make_steps(prices))

        # First 48 steps (index 0..47) must stay idle during 1-day warm-up
        for rec in records[:48]:
            self.assertEqual(rec.ec_m1_mw, 0.0)
            self.assertEqual(rec.ed_m1_mw, 0.0)
            self.assertEqual(rec.ec_m2_mw, 0.0)
            self.assertEqual(rec.ed_m2_mw, 0.0)

        # After warm-up, at least one trade should occur
        traded_after = any(
            (r.ec_m1_mw + r.ed_m1_mw + r.ec_m2_mw + r.ed_m2_mw) > 0 for r in records[48:]
        )
        self.assertTrue(traded_after)

    def test_exact_physics_equations_and_compound_degradation(self) -> None:
        """Verify SO_t, TP_t, cycles, and compound TSC_t against hand math."""
        battery = BatteryConfig(
            max_charge_mw=2.0,
            max_discharge_mw=2.0,
            initial_capacity_mwh=4.0,
            initial_soc_mwh=0.0,
            charge_loss_fraction=0.05,
            discharge_loss_fraction=0.05,
            degradation_per_cycle_pct=0.001,
            capex_gbp=500_000.0,
            rated_cycles=5_000.0,
        )
        strategy = StrategyConfig(
            window_days=1,
            min_warmup_days=0,
            buy_percentile=20.0,
            sell_percentile=80.0,
            min_profit_margin_pct=0.0,
            sizing_mode="all_in",
            active_markets=("market_1",),
        )
        sim = BatterySimulator(battery, strategy)
        # Seed window with 10 neutral prices at £50/MWh
        for _ in range(10):
            sim._window_m1.add(50.0)

        # Step 1: deep low price £10/MWh -> full 2 MW charge for 0.5h (= 1.0 MWh grid)
        # Step 2: high price £100/MWh -> discharge remaining energy
        steps = _make_steps([10.0, 100.0], [50.0, 50.0])
        rec_buy, rec_sell = sim.run(steps)

        # Check buy step hand calculations:
        # E_grid = 2.0 MW * 0.5h = 1.0 MWh
        # SO_1 = 1.0 * 0.95 = 0.95 MWh
        # TP_1 = -1.0 * 10.0 = -£10.00
        # delta_cycles = 1.0 / (2 * 4.0) = 0.125
        # TSC_1 = 4.0 * (1 - 1e-5)^0.125
        self.assertAlmostEqual(rec_buy.ec_m1_mw, 2.0, places=9)
        self.assertAlmostEqual(rec_buy.soc_mwh, 0.95, places=9)
        self.assertAlmostEqual(rec_buy.tp_gbp, -10.0, places=9)
        self.assertAlmostEqual(rec_buy.cycles_delta, 0.125, places=9)
        expected_tsc1 = 4.0 * ((1.0 - 1e-5) ** 0.125)
        self.assertAlmostEqual(rec_buy.capacity_mwh, expected_tsc1, places=12)

        # Check sell step: 0.95 MWh stored -> max export = 0.95 * 0.95 = 0.9025 MWh
        # Over 0.5h, power ED = 0.9025 / 0.5 = 1.805 MW
        self.assertAlmostEqual(rec_sell.ed_m1_mw, 1.805, places=9)
        self.assertAlmostEqual(rec_sell.soc_mwh, 0.0, places=9)
        self.assertAlmostEqual(rec_sell.tp_gbp, 0.9025 * 100.0, places=9)
        expected_dc2 = 0.9025 / (2.0 * expected_tsc1)
        expected_tsc2 = expected_tsc1 * ((1.0 - 1e-5) ** expected_dc2)
        self.assertAlmostEqual(rec_sell.capacity_mwh, expected_tsc2, places=12)

    def test_efficiency_and_margin_hurdle_blocks_unprofitable_spread(self) -> None:
        """Battery must not sell if spread fails to beat round-trip efficiency + margin."""
        battery = BatteryConfig(initial_soc_mwh=0.0)
        strategy = StrategyConfig(
            window_days=1,
            min_warmup_days=0,
            buy_percentile=20.0,
            sell_percentile=80.0,
            min_profit_margin_pct=5.0,
            sizing_mode="all_in",
            active_markets=("market_1",),
        )
        sim = BatterySimulator(battery, strategy)
        for p in [40.5, 41.0, 41.5, 42.0, 42.5, 43.0, 43.5, 44.0]:
            sim._window_m1.add(p)

        # Buy at £40.0 -> stored cost = 40/0.95 = £42.105, breakeven sell = £44.321.
        # With 5% margin: min_sell = £46.537.
        # £45.0 is above 80th pct but below £46.54 -> rejected; £50.0 -> accepted.
        rec_buy, rec_reject, rec_sell = sim.run(_make_steps([40.0, 45.0, 50.0]))
        self.assertGreater(rec_buy.ec_m1_mw, 0.0)
        self.assertEqual(rec_reject.ed_m1_mw, 0.0)
        self.assertGreater(rec_sell.ed_m1_mw, 0.0)

    def test_market2_hourly_lock_power_cap_and_mutual_exclusivity(self) -> None:
        """Verify all physical & two-market constraints over a volatile multi-day trace."""
        battery = BatteryConfig()
        strategy = StrategyConfig(
            window_days=2,
            min_warmup_days=1,
            buy_percentile=25.0,
            sell_percentile=75.0,
            min_profit_margin_pct=0.0,
            sizing_mode="proportional",
            active_markets=("market_1", "market_2"),
        )
        # 5 days of oscillating prices with distinct M1/M2 behavior
        n = 48 * 5
        prices_m1 = [10.0 + (i % 12) * 15.0 for i in range(n)]
        prices_m2 = [15.0 + ((i + 3) % 12) * 14.0 for i in range(n)]
        records = BatterySimulator(battery, strategy).run(_make_steps(prices_m1, prices_m2))

        for i, rec in enumerate(records):
            total_ec = rec.ec_m1_mw + rec.ec_m2_mw
            total_ed = rec.ed_m1_mw + rec.ed_m2_mw

            # Shared 2 MW power cap
            self.assertLessEqual(total_ec, battery.max_charge_mw + 1e-9)
            self.assertLessEqual(total_ed, battery.max_discharge_mw + 1e-9)

            # Mutual exclusivity of charging and discharging
            self.assertTrue(total_ec <= 1e-9 or total_ed <= 1e-9)

            # Storage bounds
            self.assertGreaterEqual(rec.soc_mwh, -1e-9)
            self.assertLessEqual(rec.soc_mwh, rec.capacity_mwh + 1e-9)

            # Market 2 hourly lock (:30 must equal :00)
            if rec.timestamp.minute == 30:
                prev = records[i - 1]
                self.assertAlmostEqual(rec.ec_m2_mw, prev.ec_m2_mw, places=9)
                self.assertAlmostEqual(rec.ed_m2_mw, prev.ed_m2_mw, places=9)

        # Ensure metrics compute cleanly
        metrics = compute_metrics(records, battery, strategy)
        self.assertGreater(metrics.equivalent_cycles, 0.0)

    def test_strict_causality_future_prices_do_not_affect_past(self) -> None:
        battery = BatteryConfig()
        strategy = StrategyConfig(window_days=2, min_warmup_days=1)

        base_m1 = [20.0 + (i % 24) * 5.0 for i in range(120)]
        base_m2 = [25.0 + (i % 24) * 4.5 for i in range(120)]

        perturbed_m1 = list(base_m1)
        perturbed_m2 = list(base_m2)
        for i in range(80, 120):
            perturbed_m1[i] = 999.0 if i % 2 == 0 else -100.0
            perturbed_m2[i] = -50.0 if i % 4 == 0 else 800.0

        rec_a = BatterySimulator(battery, strategy).run(_make_steps(base_m1, base_m2))
        rec_b = BatterySimulator(battery, strategy).run(_make_steps(perturbed_m1, perturbed_m2))

        # Every step strictly before index 80 must be bit-for-bit identical
        self.assertEqual(rec_a[:80], rec_b[:80])

    def test_proportional_sizing_scales_with_signal_strength(self) -> None:
        window = CausalRollingWindow(max_size=100)
        for p in range(1, 101):
            window.add(float(p))

        # Mild buy (price 18 -> rank ~17.5 <= 20) vs extreme buy (price 0 -> rank 0)
        mild = evaluate_market_signal(
            "market_1", 18.0, window, 10, 20.0, 80.0, 999.0, True, False, "proportional", 0.25
        )
        extreme = evaluate_market_signal(
            "market_1", 0.0, window, 10, 20.0, 80.0, 999.0, True, False, "proportional", 0.25
        )
        self.assertEqual(mild.action, "BUY")
        self.assertEqual(extreme.action, "BUY")
        self.assertLess(mild.power_fraction, extreme.power_fraction)
        self.assertAlmostEqual(extreme.power_fraction, 1.0, places=9)

    def test_soc_based_tie_breaker_on_conflict(self) -> None:
        strategy = StrategyConfig(
            window_days=1,
            min_warmup_days=0,
            buy_percentile=20.0,
            sell_percentile=80.0,
            min_profit_margin_pct=0.0,
        )

        # Low SoC (25% full): M1 signals BUY (£5), M2 signals SELL (£200) -> should BUY
        sim_low = BatterySimulator(BatteryConfig(initial_soc_mwh=1.0), strategy)
        for p in [40.0, 50.0, 60.0, 70.0, 80.0]:
            sim_low._window_m1.add(p)
            sim_low._window_m2.add(p)
        rec_low = sim_low.run(_make_steps([5.0, 50.0], [200.0, 200.0]))[0]
        self.assertGreater(rec_low.ec_m1_mw, 0.0)
        self.assertEqual(rec_low.ed_m2_mw, 0.0)

        # High SoC (75% full): same conflict -> should SELL
        sim_high = BatterySimulator(BatteryConfig(initial_soc_mwh=3.0), strategy)
        for p in [40.0, 50.0, 60.0, 70.0, 80.0]:
            sim_high._window_m1.add(p)
            sim_high._window_m2.add(p)
        rec_high = sim_high.run(_make_steps([5.0, 50.0], [200.0, 200.0]))[0]
        self.assertGreater(rec_high.ed_m2_mw, 0.0)
        self.assertEqual(rec_high.ec_m1_mw, 0.0)

    def test_dst_timestamp_repair(self) -> None:
        raw = [
            (datetime(2018, 3, 25, 0, 30), 61.52),
            (datetime(2018, 3, 25, 2, 0), 55.37),   # mislabeled 01:00
            (datetime(2018, 3, 25, 2, 30), 55.37),  # mislabeled 01:30
            (datetime(2018, 3, 25, 2, 0), 46.77),   # actual 02:00
            (datetime(2018, 3, 25, 2, 30), 45.00),  # actual 02:30
        ]
        repaired = repair_dst_timestamps(raw, step_minutes=30)
        expected_ts = [
            datetime(2018, 3, 25, 0, 30),
            datetime(2018, 3, 25, 1, 0),
            datetime(2018, 3, 25, 1, 30),
            datetime(2018, 3, 25, 2, 0),
            datetime(2018, 3, 25, 2, 30),
        ]
        self.assertEqual([ts for ts, _ in repaired], expected_ts)


if __name__ == "__main__":
    unittest.main()
