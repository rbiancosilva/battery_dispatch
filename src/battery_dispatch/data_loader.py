"""CSV parsing and temporal alignment for Market 1 (30m) and Market 2 (1h)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path


@dataclass(frozen=True)
class MarketStep:
    """Aligned half-hourly market price observation."""

    timestamp: datetime
    is_full_hour: bool
    price_m1: float
    price_m2: float


def load_market_csv(path: str | Path) -> list[tuple[datetime, float]]:
    """Load a semicolon-delimited market price CSV with comma decimals.

    Skips trailing blank rows if present in the input CSV.
    """
    file_path = Path(path)
    rows: list[tuple[datetime, float]] = []

    with file_path.open("r", encoding="latin-1", newline="") as handle:
        reader = csv.reader(handle, delimiter=";")
        next(reader, None)  # skip header row
        for raw_row in reader:
            if not raw_row or not raw_row[0].strip():
                continue
            ts = datetime.strptime(raw_row[0].strip(), "%d/%m/%Y %H:%M")
            price = float(raw_row[1].strip().replace(",", "."))
            rows.append((ts, price))

    return rows


def repair_dst_timestamps(
    rows: list[tuple[datetime, float]],
    step_minutes: int = 30,
) -> list[tuple[datetime, float]]:
    """Repair UK spring-forward DST timestamp glitches on a fixed-step series.

    In the raw half-hourly Market 1 dataset, the three spring clock-change days
    label 01:00/01:30 as 02:00/02:30, causing a +90m jump followed by a -30m jump.
    Re-anchoring strictly sequential rows restores monotonic 30-minute alignment
    with Market 2 without dropping any price observations.
    """
    if len(rows) < 2:
        return list(rows)

    step = timedelta(minutes=step_minutes)
    repaired: list[tuple[datetime, float]] = [rows[0]]

    for idx in range(1, len(rows)):
        ts, price = rows[idx]
        expected_ts = repaired[-1][0] + step
        if ts != expected_ts:
            # Repair only the known 1-hour forward-shift artifact (01:00/01:30 labeled 02:00/02:30)
            if ts == expected_ts + timedelta(hours=1):
                ts = expected_ts
        repaired.append((ts, price))

    return repaired


def load_aligned_data(
    market1_path: str | Path,
    market2_path: str | Path,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
) -> list[MarketStep]:
    """Load and align Market 1 (0.5h) and Market 2 (1.0h) prices onto a 30m grid."""
    m1_rows = repair_dst_timestamps(load_market_csv(market1_path), step_minutes=30)
    m2_rows = load_market_csv(market2_path)
    m2_by_hour: dict[datetime, float] = {ts: price for ts, price in m2_rows}

    steps: list[MarketStep] = []
    for ts, price_m1 in m1_rows:
        if start_date is not None and ts < start_date:
            continue
        if end_date is not None and ts > end_date:
            continue

        hour_ts = ts.replace(minute=0, second=0, microsecond=0)
        if hour_ts not in m2_by_hour:
            raise ValueError(f"Missing Market 2 price for hour {hour_ts.isoformat()}.")

        steps.append(
            MarketStep(
                timestamp=ts,
                is_full_hour=(ts.minute == 0),
                price_m1=price_m1,
                price_m2=m2_by_hour[hour_ts],
            )
        )

    return steps
