"""
Generates fake but structurally realistic Statcast data so we can smoke-test
the pipeline (features.py, train_model.py) without needing real network
access to Baseball Savant. NOT for real analysis.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

N_PITCHERS = 150
N_PITCHES = 60_000

pitch_type_profiles = {
    # pitch_type: (velo_mean, velo_sd, pfx_x_mean, pfx_z_mean, spin_mean, spin_sd, base_run_value_mean)
    "FF": (94.0, 2.5, 6.0, 14.0, 2300, 150, -0.005),
    "SI": (93.5, 2.3, 12.0, 6.0, 2150, 140, -0.003),
    "SL": (85.0, 2.8, -4.0, 2.0, 2450, 200, -0.010),
    "CH": (85.5, 2.4, 10.0, 4.0, 1750, 180, -0.007),
    "CU": (79.0, 3.0, -8.0, -6.0, 2600, 220, -0.012),
    "FC": (89.0, 2.2, -2.0, 8.0, 2400, 170, -0.006),
}

pitchers = np.arange(1, N_PITCHERS + 1)
pitcher_skill = rng.normal(0, 1, N_PITCHERS)  # latent "true stuff" per pitcher
pitcher_skill_map = dict(zip(pitchers, pitcher_skill))
pitcher_throws = dict(zip(pitchers, rng.choice(["R", "L"], N_PITCHERS, p=[0.7, 0.3])))

rows = []
pitch_types = list(pitch_type_profiles.keys())

for _ in range(N_PITCHES):
    pitcher = rng.choice(pitchers)
    skill = pitcher_skill_map[pitcher]
    throws = pitcher_throws[pitcher]
    pt = rng.choice(pitch_types, p=[0.35, 0.15, 0.20, 0.12, 0.10, 0.08])
    velo_m, velo_sd, pfx_x_m, pfx_z_m, spin_m, spin_sd, base_rv = pitch_type_profiles[pt]

    # skill shifts velo/movement/spin slightly, and directly affects outcome
    release_speed = rng.normal(velo_m + skill * 0.8, velo_sd)
    pfx_x = rng.normal(pfx_x_m + skill * 1.0, 2.0)
    pfx_z = rng.normal(pfx_z_m + skill * 0.8, 2.0)
    spin = rng.normal(spin_m + skill * 40, spin_sd)
    extension = rng.normal(6.4, 0.3)

    if throws == "L":
        pfx_x = -pfx_x

    stand = rng.choice(["R", "L"], p=[0.6, 0.4])

    delta_run_exp = -(base_rv + skill * 0.015) + rng.normal(0, 0.06)  # noisy per-pitch outcome

    rows.append(dict(
        pitcher=pitcher,
        p_throws=throws,
        stand=stand,
        pitch_type=pt,
        release_speed=release_speed,
        release_spin_rate=spin,
        spin_axis=rng.uniform(0, 360),
        pfx_x=pfx_x,
        pfx_z=pfx_z,
        release_pos_x=rng.normal(-1.5 if throws == "R" else 1.5, 0.3),
        release_pos_y=rng.normal(54.0, 0.5),
        release_pos_z=rng.normal(5.9, 0.3),
        release_extension=extension,
        vx0=rng.normal(0, 3),
        vy0=rng.normal(-130, 3),
        vz0=rng.normal(-5, 2),
        ax=rng.normal(0, 5),
        ay=rng.normal(25, 3),
        az=rng.normal(-16, 3),
        delta_run_exp=delta_run_exp,
    ))

df = pd.DataFrame(rows)
df.to_parquet("raw_pitches_synthetic.parquet", index=False)
print(f"Wrote {len(df):,} synthetic pitches to raw_pitches_synthetic.parquet")
print(df.head())
