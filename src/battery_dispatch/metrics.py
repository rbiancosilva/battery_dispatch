"""Financial, energy, efficiency, and degradation KPI computation."""

from __future__ import annotations

from dataclasses import dataclass

from battery_dispatch.config import BatteryConfig, StrategyConfig
from battery_dispatch.simulator import StepRecord


@dataclass(frozen=True)
class SimulationMetrics:
    """Aggregated KPIs for a completed battery dispatch simulation."""

    scenario_name: str
    num_steps: int
    simulation_years: float

    # Financial KPIs (£)
    total_revenue_gbp: float
    total_charge_cost_gbp: float
    gross_trading_profit_tp_gbp: float
    fixed_opex_gbp: float
    operating_cash_flow_gbp: float
    annualized_capex_gbp: float
    net_lifecycle_profit_gbp: float
    annualized_gross_profit_gbp: float
    annualized_operating_cash_flow_gbp: float
    annualized_net_profit_gbp: float

    # Market breakdown (£ and MWh)
    m1_charged_mwh: float
    m1_discharged_mwh: float
    m1_tp_gbp: float
    m2_charged_mwh: float
    m2_discharged_mwh: float
    m2_tp_gbp: float

    # Energy & efficiency KPIs
    total_charged_mwh: float
    total_discharged_mwh: float
    total_charge_loss_mwh: float
    total_discharge_loss_mwh: float
    final_soc_mwh: float

    # Asset & degradation KPIs
    equivalent_cycles: float
    cycles_per_year: float
    initial_capacity_mwh: float
    final_capacity_mwh: float
    capacity_lost_mwh: float
    capacity_lost_pct: float
    active_step_pct: float
    relaxed_step_pct: float


def compute_metrics(
    records: list[StepRecord],
    battery: BatteryConfig,
    strategy: StrategyConfig,
) -> SimulationMetrics:
    """Compute summary financial, energy, and degradation KPIs from step records."""
    if not records:
        raise ValueError("Cannot compute metrics on an empty record list.")

    dt = strategy.step_hours
    num_steps = len(records)
    sim_years = (num_steps * dt) / (24.0 * 365.25)

    total_rev = 0.0
    total_chg_cost = 0.0
    total_tp = 0.0

    m1_chg = m1_dis = m1_tp = 0.0
    m2_chg = m2_dis = m2_tp = 0.0
    chg_loss = dis_loss = 0.0
    active_steps = 0
    relaxed_steps = 0

    for rec in records:
        e_c1 = rec.ec_m1_mw * dt
        e_d1 = rec.ed_m1_mw * dt
        e_c2 = rec.ec_m2_mw * dt
        e_d2 = rec.ed_m2_mw * dt

        m1_chg += e_c1
        m1_dis += e_d1
        m1_tp += e_d1 * rec.price_m1 - e_c1 * rec.price_m1

        m2_chg += e_c2
        m2_dis += e_d2
        m2_tp += e_d2 * rec.price_m2 - e_c2 * rec.price_m2

        total_rev += e_d1 * rec.price_m1 + e_d2 * rec.price_m2
        total_chg_cost += e_c1 * rec.price_m1 + e_c2 * rec.price_m2
        total_tp += rec.tp_gbp

        chg_loss += rec.charge_loss_mwh
        dis_loss += rec.discharge_loss_mwh

        if (e_c1 + e_d1 + e_c2 + e_d2) > 1e-9:
            active_steps += 1
        if rec.relaxed:
            relaxed_steps += 1

    last = records[-1]
    fixed_opex = battery.fixed_opex_gbp_per_year * sim_years
    operating_cf = total_tp - fixed_opex
    capex_cost = battery.annualized_capex_gbp * sim_years
    net_lifecycle = operating_cf - capex_cost

    cap_lost = battery.initial_capacity_mwh - last.capacity_mwh
    cap_lost_pct = (cap_lost / battery.initial_capacity_mwh) * 100.0

    return SimulationMetrics(
        scenario_name=strategy.name,
        num_steps=num_steps,
        simulation_years=sim_years,
        total_revenue_gbp=total_rev,
        total_charge_cost_gbp=total_chg_cost,
        gross_trading_profit_tp_gbp=total_tp,
        fixed_opex_gbp=fixed_opex,
        operating_cash_flow_gbp=operating_cf,
        annualized_capex_gbp=capex_cost,
        net_lifecycle_profit_gbp=net_lifecycle,
        annualized_gross_profit_gbp=total_tp / sim_years if sim_years > 0 else 0.0,
        annualized_operating_cash_flow_gbp=operating_cf / sim_years if sim_years > 0 else 0.0,
        annualized_net_profit_gbp=net_lifecycle / sim_years if sim_years > 0 else 0.0,
        m1_charged_mwh=m1_chg,
        m1_discharged_mwh=m1_dis,
        m1_tp_gbp=m1_tp,
        m2_charged_mwh=m2_chg,
        m2_discharged_mwh=m2_dis,
        m2_tp_gbp=m2_tp,
        total_charged_mwh=m1_chg + m2_chg,
        total_discharged_mwh=m1_dis + m2_dis,
        total_charge_loss_mwh=chg_loss,
        total_discharge_loss_mwh=dis_loss,
        final_soc_mwh=last.soc_mwh,
        equivalent_cycles=last.cumulative_cycles,
        cycles_per_year=last.cumulative_cycles / sim_years if sim_years > 0 else 0.0,
        initial_capacity_mwh=battery.initial_capacity_mwh,
        final_capacity_mwh=last.capacity_mwh,
        capacity_lost_mwh=cap_lost,
        capacity_lost_pct=cap_lost_pct,
        active_step_pct=(active_steps / num_steps) * 100.0,
        relaxed_step_pct=(relaxed_steps / num_steps) * 100.0,
    )


def format_metrics_summary(m: SimulationMetrics) -> str:
    """Format simulation KPIs into a readable multi-line report."""
    lines = [
        f"=== Scenario: {m.scenario_name} ({m.simulation_years:.2f} yrs, {m.num_steps:,} steps) ===",
        f"  Gross Trading Profit (sum TP_t):  £{m.gross_trading_profit_tp_gbp:>12,.2f}  "
        f"(£{m.annualized_gross_profit_gbp:,.2f}/yr)",
        f"  Fixed OpEx (£5,000/yr):           £{m.fixed_opex_gbp:>12,.2f}",
        f"  Operating Cash Flow (EBITDA):     £{m.operating_cash_flow_gbp:>12,.2f}  "
        f"(£{m.annualized_operating_cash_flow_gbp:,.2f}/yr)",
        f"  Annualized Capex (£50,000/yr):    £{m.annualized_capex_gbp:>12,.2f}",
        f"  Net Lifecycle Profit:             £{m.net_lifecycle_profit_gbp:>12,.2f}  "
        f"(£{m.annualized_net_profit_gbp:,.2f}/yr)",
        f"  Market 1 (0.5h): chg {m.m1_charged_mwh:,.1f} MWh | dis {m.m1_discharged_mwh:,.1f} MWh | TP £{m.m1_tp_gbp:,.2f}",
        f"  Market 2 (1.0h): chg {m.m2_charged_mwh:,.1f} MWh | dis {m.m2_discharged_mwh:,.1f} MWh | TP £{m.m2_tp_gbp:,.2f}",
        f"  Losses: charge {m.total_charge_loss_mwh:,.1f} MWh | discharge {m.total_discharge_loss_mwh:,.1f} MWh | final SoC {m.final_soc_mwh:.2f} MWh",
        f"  Cycles: {m.equivalent_cycles:,.1f} ({m.cycles_per_year:,.1f}/yr) | "
        f"Capacity: {m.initial_capacity_mwh:.4f} -> {m.final_capacity_mwh:.4f} MWh (-{m.capacity_lost_pct:.3f}%)",
        f"  Utilization: active {m.active_step_pct:.1f}% of steps | idle-relaxed {m.relaxed_step_pct:.1f}% of steps",
    ]
    return "\n".join(lines)
