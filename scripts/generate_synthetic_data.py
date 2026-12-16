#!/usr/bin/env python3
"""Generate 100% synthetic industrial turbine/generator telemetry data.

Produces realistic hourly time-series readings for 3 generic industrial units
with controlled thermal spikes (to test alarm/trip guardrails) and simulated
PLC sensor-fault artifacts (e.g. 32768) to verify outlier filtering.

Usage:
    python3 scripts/generate_synthetic_data.py
"""

import csv
import json
import math
from datetime import datetime, timedelta
from pathlib import Path
import random

OUTPUT_JSON = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "synthetic_telemetry.json"
OUTPUT_CSV = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "synthetic_telemetry.csv"

UNITS = (1, 2, 3)

UNIT_CHANNELS = [
    "Thrust Bearing Temp",
    "Guide Bearing Temp",
    "Stator Winding A",
    "Cooling Air Outlet",
    "Active Power (MW)",
    "Reactive Power (MVAR)",
    "Flow Rate (m3/s)",
    "Excitation Current",
    "Frequency (Hz)",
]


def generate_dataset(num_hours: int = 72, seed: int = 42) -> dict:
    rng = random.Random(seed)
    headers = ["Timestamp"]
    for u in UNITS:
        for ch in UNIT_CHANNELS:
            headers.append(f"Unit {u} {ch}")

    start_dt = datetime(2026, 3, 1, 0, 0, 0)
    rows = []

    # Unit efficiency profiles (Unit 2 most efficient, Unit 1 has a deliberate thermal spike)
    base_flow_per_mw = {1: 1.18, 2: 1.05, 3: 1.12}

    for h in range(num_hours):
        ts = (start_dt + timedelta(hours=h)).strftime("%d/%m/%Y %H:%M:%S")
        diurnal = math.sin((h % 24) / 24.0 * 2 * math.pi)
        row = [ts]

        for u in UNITS:
            mw = round(85.0 + 15.0 * diurnal + rng.uniform(-3.0, 3.0) + (u - 2) * 4.0, 2)
            mvar = round(12.0 + rng.uniform(-2.5, 2.5), 2)
            flow = round(mw * base_flow_per_mw[u] + rng.uniform(-1.5, 1.5), 2)

            thrust_temp = round(64.0 + 0.08 * mw + rng.uniform(-1.2, 1.2), 2)
            guide_temp = round(58.0 + 0.06 * mw + rng.uniform(-1.0, 1.0), 2)
            winding_a = round(88.0 + 0.18 * mw + rng.uniform(-2.0, 2.0), 2)
            cool_air = round(48.0 + 0.09 * mw + rng.uniform(-1.0, 1.0), 2)
            exc_curr = round(480.0 + 1.1 * mw + rng.uniform(-8.0, 8.0), 2)
            freq = round(50.0 + rng.uniform(-0.08, 0.08), 3)

            # Inject controlled thermal anomaly on Unit 1 at hour 38 (exceeds 75°C alarm)
            if u == 1 and h == 38:
                thrust_temp = 79.4
            # Inject simulated PLC sensor overflow fault on Unit 3 at hour 20 (filtered out by engine)
            if u == 3 and h == 20:
                thrust_temp = 32768.0

            row.extend([
                thrust_temp,
                guide_temp,
                winding_a,
                cool_air,
                mw,
                mvar,
                flow,
                exc_curr,
                freq,
            ])

        rows.append(row)

    return {"headers": headers, "rows": rows}


def main() -> None:
    dataset = generate_dataset()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_JSON.open("w", encoding="utf-8") as fh:
        json.dump(dataset, fh, indent=2)

    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(dataset["headers"])
        writer.writerows(dataset["rows"])

    print(f"Generated synthetic telemetry: {len(dataset['rows'])} rows x {len(dataset['headers'])} columns")
    print(f"  JSON: {OUTPUT_JSON}")
    print(f"  CSV : {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
