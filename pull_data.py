"""
Pull raw Statcast pitch-level data for a date range using pybaseball.

NOTE: This requires internet access to baseballsavant.com. Run this locally
(not inside a restricted sandbox). pybaseball caches results so re-runs are
fast after the first pull.

Usage:
    python pull_data.py --start 2023-04-01 --end 2023-10-01 --out raw_pitches.parquet
"""
import argparse
import pandas as pd
from pybaseball import statcast, cache

cache.enable()  # avoids re-downloading identical date ranges


def pull(start: str, end: str) -> pd.DataFrame:
    print(f"Pulling Statcast data from {start} to {end}...")
    df = statcast(start_dt=start, end_dt=end)
    print(f"Pulled {len(df):,} rows.")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True, help="YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="YYYY-MM-DD")
    parser.add_argument("--out", default="raw_pitches.parquet")
    args = parser.parse_args()

    df = pull(args.start, args.end)

    # Keep only columns we actually need downstream — Statcast's full pull
    # has 90+ columns and most are irrelevant to Stuff+.
    keep_cols = [
        # identifiers
        "game_date", "pitcher", "pitcher_name" if "pitcher_name" in df.columns else "player_name",
        "batter", "p_throws", "stand", "pitch_type", "pitch_name",
        # physical characteristics (the actual "stuff" features)
        "release_speed", "release_spin_rate", "spin_axis",
        "pfx_x", "pfx_z",  # horizontal/vertical movement (induced)
        "release_pos_x", "release_pos_y", "release_pos_z",
        "release_extension",
        "vx0", "vy0", "vz0", "ax", "ay", "az",  # trajectory components
        # outcome fields (for building the target)
        "description", "type", "events", "zone",
        "plate_x", "plate_z",  # kept only for filtering/QA, NOT used as model features
        "woba_value", "woba_denom", "delta_run_exp",
        "balls", "strikes",
        # game context (excluded from model features, useful for splits/QA)
        "game_pk", "at_bat_number", "pitch_number", "inning", "inning_topbot",
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols]

    df.to_parquet(args.out, index=False)
    print(f"Saved {len(df):,} rows to {args.out}")


if __name__ == "__main__":
    main()
