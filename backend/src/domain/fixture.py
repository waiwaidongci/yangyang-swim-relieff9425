"""Simulated sync and video measurements with entire relay crews held out."""
from random import Random


def sample_rows():
    rng = Random(9537)
    rows = []
    for index in range(180):
        crew, phase = index // 15, index % 3 - 1
        rows.append({
            "id": f"relay-{index + 1:03d}", "squad": f"R{crew + 1:02d}",
            "lead_sync_ms": round(42 * phase + rng.gauss(0, 8) + (crew % 4 - 1.5) * 2, 2),
            "stance_drift_cm": round(-5 * phase + rng.gauss(0, 3), 2),
            "arm_timing_ms": round(19 * phase + 8 * (phase == 0) + rng.gauss(0, 10), 2),
            "body_angle_deg": round(40 + 1.3 * phase + rng.gauss(0, 4), 2),
            "light_index": round(rng.uniform(30, 90), 2), "splash_area": round(rng.uniform(0, 68), 2),
            "approach_speed_mps": round(rng.uniform(0.9, 2.3), 3),
            "outcome": ("early", "on_time", "late")[phase + 1],
        })
    return rows
