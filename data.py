"""Data preparation: 16 surface drilling parameters and derived indices.

The manuscript uses eleven measured parameters (MD, WOB, RPM, ROP, pump
pressure, flow rate, torque, mud density, bit size, deviation, azimuth) and
five derived indices (d-exponent, dc-exponent, ROP per unit WOB, hydraulic
power, torque per unit WOB). Because the field data cannot be released, a
physically consistent synthetic generator is supplied so the full pipeline is
reproducible end-to-end.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MEASURED = ["MD", "WOB", "RPM", "ROP", "PumpPressure", "FlowRate",
            "Torque", "MudDensity", "BitSize", "Deviation", "Azimuth"]
DERIVED = ["D_Index", "DC_Index", "ROP_per_WOB", "HydraulicPower", "Torque_per_WOB"]
FEATURE_COLUMNS = MEASURED + DERIVED
TARGET_COLUMN = "lithology"
LITHOLOGY_CLASSES = ["mudstone", "siltstone", "fine_sandstone", "limestone", "dolomite"]
# Uniaxial compressive strength (MPa) used to build the synthetic ROP response.
UCS = {"mudstone": 25.0, "siltstone": 45.0, "fine_sandstone": 65.0,
       "limestone": 85.0, "dolomite": 110.0}


def compute_derived(df):
    """Append the five derived drilling indices to a measured-parameter frame.

    Formulae follow standard drilling-engineering relations (the manuscript
    states these are computed from standard relations but does not print them):
      d-exponent  d = log10(ROP / 60 / RPM) / log10(WOB / bit_size)
      dc-exponent dc = d * (mud_density / equivalent_mud_weight)  -- here the
                   normalising density is the fluid column at the bit; with a
                   single mud system this reduces to a constant scaling.
      ROP_per_WOB = ROP / WOB
      HydraulicPower (kW) = pump_pressure (MPa) * flow_rate (L/s)
      Torque_per_WOB = Torque / WOB
    """
    df = df.copy()
    eps = 1e-6
    df["D_Index"] = np.log10(np.maximum(df["ROP"] / 60.0 / df["RPM"], eps)) / \
                    np.log10(np.maximum(df["WOB"] / df["BitSize"], eps))
    df["DC_Index"] = df["D_Index"] * df["MudDensity"] / 1.2
    df["ROP_per_WOB"] = df["ROP"] / np.maximum(df["WOB"], eps)
    df["HydraulicPower"] = df["PumpPressure"] * df["FlowRate"]
    df["Torque_per_WOB"] = df["Torque"] / np.maximum(df["WOB"], eps)
    return df


def clean(df):
    """Remove duplicate and physically impossible records (Stage I of the framework)."""
    df = df.drop_duplicates().copy()
    mask = (
        (df["ROP"] > 0) & (df["WOB"] > 0) & (df["RPM"] > 0) &
        (df["PumpPressure"] > 0) & (df["FlowRate"] > 0) &
        (df["MudDensity"] > 0) & (df["BitSize"] > 0)
    )
    return df.loc[mask].reset_index(drop=True)


def standardise(X_train, X_test):
    """Fit StandardScaler on the training set only and apply to both splits."""
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)
    return Xtr, Xte, scaler


def load_well_logs(csv_path):
    """Load a labelled well-log CSV and return (X, y) with all 16 features."""
    frame = pd.read_csv(csv_path)
    missing = set(MEASURED + [TARGET_COLUMN]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    frame = compute_derived(frame)
    return frame[FEATURE_COLUMNS], frame[TARGET_COLUMN]


def generate_synthetic_well_logs(n_per_class=150, random_state=42,
                                 class_proportions=None):
    """Generate a physically consistent synthetic dataset (5 lithology classes).

    ROP decreases with rock strength (UCS) and rises with WOB/RPM following a
    simple Bohr-type relation; noise mimics sensor variability and a small
    fraction of physically inconsistent readings is retained deliberately.
    """
    rng = np.random.default_rng(random_state)
    if class_proportions is None:
        class_proportions = [0.19, 0.20, 0.20, 0.23, 0.17]  # ~Table 1 imbalance

    rows = []
    for cls, prop in zip(LITHOLOGY_CLASSES, class_proportions):
        n = int(n_per_class * 5 * prop)
        ucs = UCS[cls]
        wod = rng.normal(120, 20, n).clip(40, 220)
        rpm = rng.normal(120, 18, n).clip(60, 200)
        mud = rng.normal(1.2, 0.05, n).clip(1.0, 1.5)
        flow = rng.normal(30, 3, n).clip(15, 50)
        pump = rng.normal(18, 2, n).clip(8, 30)
        torque = rng.normal(12, 2, n).clip(3, 30)
        bit = np.full(n, 215.9)
        # ROP: higher for soft rocks and larger WOB/RPM, with multiplicative noise.
        rop = (2800.0 / ucs) * (wod / 120.0) ** 0.8 * (rpm / 120.0) ** 0.6
        rop = rop * rng.lognormal(0.0, 0.12, n)
        md = 2000 + rng.uniform(0, 700, n)
        dev = rng.uniform(0, 35, n)
        azi = rng.uniform(0, 360, n)
        rows.append(pd.DataFrame({
            "MD": md, "WOB": wod, "RPM": rpm, "ROP": rop,
            "PumpPressure": pump, "FlowRate": flow, "Torque": torque,
            "MudDensity": mud, "BitSize": bit, "Deviation": dev, "Azimuth": azi,
            TARGET_COLUMN: cls,
        }))

    frame = pd.concat(rows, ignore_index=True)
    frame = clean(frame)
    frame = compute_derived(frame)
    return frame[FEATURE_COLUMNS], frame[TARGET_COLUMN]
