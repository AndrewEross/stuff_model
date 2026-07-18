"""
Feature engineering for Stuff+.

Key design decision: features here describe ONLY the physical characteristics
of the pitch (velo, movement, spin, release point, extension) plus handedness
and pitch type. We deliberately EXCLUDE plate location (px, pz, zone) and
count/situation, since those belong to Location+/sequencing models, not
Stuff+. Mixing them in would let the model "cheat" by learning location
tendencies instead of pure pitch quality.

Target: delta_run_exp from Statcast (change in run expectancy from this
pitch, pitcher's perspective is negative-is-good). We flip sign so higher
= better for the pitcher, which is more intuitive to model directly.
"""
import numpy as np
import pandas as pd

PHYSICAL_FEATURES = [
    "release_speed",
    "release_spin_rate",
    "spin_axis",
    "pfx_x",
    "pfx_z",
    "release_pos_x",
    "release_pos_y",
    "release_pos_z",
    "release_extension",
    "vx0", "vy0", "vz0", "ax", "ay", "az",
]

CATEGORICAL_FEATURES = ["p_throws", "stand", "pitch_type"]

ENGINEERED_FEATURES = [
    "velo_diff_vs_fb",     # velo relative to pitcher's own fastball (separation)
    "movement_diff_vs_fb", # movement relative to pitcher's own fastball
    "pfx_x_signed",        # horizontal break normalized to "glove side / arm side"
]


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that can't be used: missing physical data, non-pitch events,
    pitchouts, etc."""
    df = df.copy()

    required = ["release_speed", "pfx_x", "pfx_z", "release_spin_rate", "pitch_type"]
    df = df.dropna(subset=[c for c in required if c in df.columns])

    if "pitch_type" in df.columns:
        df = df[~df["pitch_type"].isin(["PO", "IN", "EP", "SC", "FA", "UN"])]

    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add pitcher-relative features. These matter a lot in real Stuff+
    models: e.g. a slider's value depends heavily on how much it differs
    from that pitcher's fastball, not just its raw movement."""
    df = df.copy()

    # normalize horizontal break to arm-side (+) / glove-side (-) regardless
    # of pitcher handedness, so LHP and RHP pitches are comparable
    df["pfx_x_signed"] = np.where(df["p_throws"] == "L", -df["pfx_x"], df["pfx_x"])

    fb_types = {"FF", "SI", "FT", "FC"}  # four-seam, sinker, two-seam, cutter
    is_fb = df["pitch_type"].isin(fb_types)

    fb_stats = (
        df[is_fb]
        .groupby("pitcher")
        .agg(fb_velo=("release_speed", "mean"),
             fb_pfx_x=("pfx_x_signed", "mean"),
             fb_pfx_z=("pfx_z", "mean"))
        .reset_index()
    )

    df = df.merge(fb_stats, on="pitcher", how="left")
    df["velo_diff_vs_fb"] = df["release_speed"] - df["fb_velo"]
    df["movement_diff_vs_fb"] = (
        np.sqrt((df["pfx_x_signed"] - df["fb_pfx_x"]) ** 2 +
                (df["pfx_z"] - df["fb_pfx_z"]) ** 2)
    )
    # for the fastball rows themselves, diff should be 0 not NaN
    df["velo_diff_vs_fb"] = df["velo_diff_vs_fb"].fillna(0)
    df["movement_diff_vs_fb"] = df["movement_diff_vs_fb"].fillna(0)

    df = df.drop(columns=["fb_velo", "fb_pfx_x", "fb_pfx_z"])
    return df


def build_target(df: pd.DataFrame) -> pd.DataFrame:
    """Build the run-value target. Positive = good outcome for the PITCHER
    (we flip delta_run_exp's sign since Statcast defines it from the
    batting team's perspective)."""
    df = df.copy()
    df = df.dropna(subset=["delta_run_exp"])
    df["pitcher_run_value"] = -df["delta_run_exp"]
    return df


def prepare_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = clean_raw(df)
    df = add_engineered_features(df)
    df = build_target(df)
    return df


def get_feature_columns() -> list:
    return PHYSICAL_FEATURES + CATEGORICAL_FEATURES + ENGINEERED_FEATURES
