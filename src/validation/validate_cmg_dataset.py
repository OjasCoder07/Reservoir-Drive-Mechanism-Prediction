from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CMG_RESULTS_DIR = PROJECT_ROOT / "data" / "cmg_results"
DATASET_CSV = PROJECT_ROOT / "data" / "processed" / "cmg_jamalbayli_dataset.csv"

CASES = {
    "Water Drive": ("water_drive", "Water_Heterogeneous"),
    "Gas Cap Drive": ("gas_cap_drive", "GasCap_Heterogeneous"),
    "Solution Gas Drive": ("solution_gas_drive", "SolutionGas_Heterogenous"),
    "Combination Drive": ("combination_drive", "Combination_Heterogeneous"),
}

RAW_SUFFIXES = {
    "pressure": "AvgReservoirPressure",
    "oil": "OilRate",
    "gas": "GasRate",
    "gor": "GOR",
}

EXPECTED_COLUMNS = [
    "Date",
    "Time_day",
    "Drive_Mechanism",
    "Reservoir_Pressure_kPa",
    "Oil_Rate_m3_day",
    "Gas_Rate_m3_day",
    "Cumulative_Oil_m3",
    "Cumulative_Gas_m3",
]

results = []


def record(case, name, passed, detail=""):
    results.append((case, name, bool(passed), detail))


def read_raw(folder, prefix, key):
    path = CMG_RESULTS_DIR / folder / f"{prefix}_{RAW_SUFFIXES[key]}.xlsx"
    df = pd.read_excel(path, header=2)
    df = df.dropna(how="all").dropna(axis=1, how="all")
    out = pd.DataFrame({
        "t": pd.to_numeric(df.iloc[:, 0], errors="coerce"),
        "date": pd.to_datetime(df.iloc[:, 1], errors="coerce"),
        "v": pd.to_numeric(df.iloc[:, 2], errors="coerce"),
    })
    return out.dropna(subset=["t", "v"]).reset_index(drop=True)


def row_at(group, t):
    idx = np.where(np.isclose(group["Time_day"].to_numpy(), t, atol=1e-9, rtol=0))[0]
    return None if len(idx) != 1 else group.iloc[idx[0]]


def value_at(group, t, column):
    row = row_at(group, t)
    return np.nan if row is None else row[column]


def independent_cumulative(t, q):
    t = np.asarray(t, dtype=float)
    q = np.asarray(q, dtype=float)
    cum = np.zeros(len(t))
    first_step = q[0] * (t[0] - 0.0)
    cum[0] = first_step
    for i in range(1, len(t)):
        cum[i] = cum[i - 1] + 0.5 * (q[i] + q[i - 1]) * (t[i] - t[i - 1])
    return cum


def validate_case(case, group, folder, prefix):
    raw = {key: read_raw(folder, prefix, key) for key in RAW_SUFFIXES}

    record(case, "no missing numeric values",
           not group.drop(columns=["Date"]).select_dtypes("number").isna().any().any())
    record(case, "no duplicate times", not group["Time_day"].duplicated().any())
    record(case, "time strictly increasing", group["Time_day"].is_monotonic_increasing)
    record(case, "starts at t = 0", np.isclose(group["Time_day"].iloc[0], 0.0))

    raw_times = np.unique(np.concatenate([raw[k]["t"].to_numpy() for k in ("pressure", "oil", "gas")]))
    record(case, "time grid = union of raw export times",
           len(raw_times) == len(group) and np.allclose(raw_times, group["Time_day"].to_numpy(), atol=1e-9))

    record(case, "pressure > 0", (group["Reservoir_Pressure_kPa"] > 0).all())
    record(case, "pressure in plausible kPa range (1e3-1e5)",
           group["Reservoir_Pressure_kPa"].between(1e3, 1e5).all())
    record(case, "rates >= 0",
           (group[["Oil_Rate_m3_day", "Gas_Rate_m3_day"]] >= 0).all().all())

    p_raw = raw["pressure"]
    p_err = max(abs(value_at(group, t, "Reservoir_Pressure_kPa") - v) for t, v in zip(p_raw["t"], p_raw["v"]))
    record(case, "pressure equals raw at every raw pressure time", p_err < 1e-6, f"max abs err {p_err:.2e} kPa")
    record(case, "initial pressure equals raw t=0 value",
           np.isclose(group["Reservoir_Pressure_kPa"].iloc[0], p_raw["v"].iloc[0], atol=1e-6),
           f"{group['Reservoir_Pressure_kPa'].iloc[0]:.4f} vs {p_raw['v'].iloc[0]:.4f} kPa")

    for key, col in (("oil", "Oil_Rate_m3_day"), ("gas", "Gas_Rate_m3_day")):
        r = raw[key]
        err = max(abs(value_at(group, t, col) - v) / max(abs(v), 1e-12) for t, v in zip(r["t"], r["v"]))
        record(case, f"{key} rate equals raw at every raw time", err < 1e-9, f"max rel err {err:.2e}")

    oil_raw = raw["oil"]
    gas_raw = raw["gas"]
    gor_raw = raw["gor"]
    same_grid = np.allclose(oil_raw["t"], gas_raw["t"]) and np.allclose(oil_raw["t"], gor_raw["t"])
    gor_err = np.max(np.abs(gas_raw["v"] / oil_raw["v"] - gor_raw["v"]) / gor_raw["v"]) if same_grid else np.inf
    record(case, "gas rate / oil rate equals CMG GOR export (rate-unit consistency)",
           gor_err < 1e-5, f"max rel err {gor_err:.2e}")

    date_errs = []
    for key in ("pressure", "oil", "gas", "gor"):
        r = raw[key].dropna(subset=["date"])
        for t, d in zip(r["t"], r["date"]):
            row = row_at(group, t)
            if row is None:
                date_errs.append(pd.Timedelta(days=9999))
            else:
                date_errs.append(abs(pd.Timestamp(row["Date"]) - d))
    max_date_err = max(date_errs) if date_errs else pd.Timedelta(days=9999)
    record(case, "Date equals raw CMG Date at every raw time (<=1 s)",
           max_date_err <= pd.Timedelta(seconds=1), f"max err {max_date_err}")
    record(case, "Date between 2020 and 2025 (no 1970 epoch artefact)",
           group["Date"].min().year >= 2020 and group["Date"].max().year <= 2025,
           f"{group['Date'].min()} to {group['Date'].max()}")
    record(case, "Date monotonic increasing", group["Date"].is_monotonic_increasing)

    for key, col, cum_col in (("oil", "Oil_Rate_m3_day", "Cumulative_Oil_m3"),
                              ("gas", "Gas_Rate_m3_day", "Cumulative_Gas_m3")):
        r = raw[key]
        ref = independent_cumulative(r["t"], r["v"])
        got = np.array([value_at(group, t, cum_col) for t in r["t"]])
        rel = np.max(np.abs(got - ref) / np.maximum(ref, 1.0))
        record(case, f"cumulative {key} matches independent trapezoid integration", rel < 1e-9, f"max rel err {rel:.2e}")
        record(case, f"cumulative {key} starts at 0 and is non-decreasing",
               group[cum_col].iloc[0] == 0 and (np.diff(group[cum_col]) >= -1e-9).all())
        step_total = float(np.sum(r["v"].to_numpy() * np.diff(np.concatenate([[0.0], r["t"].to_numpy()]))))
        diff = 100 * (ref[-1] - step_total) / step_total
        record(case, f"INFO cumulative {key}: trapezoid vs end-of-step rectangle total", True, f"{diff:+.2f} %")

    interp_share = 1 - len(p_raw) / len(group)
    record(case, "INFO share of rows with interpolated pressure", True, f"{100 * interp_share:.1f} %")

    first_gor = gor_raw["v"].iloc[0]
    record(case, "INFO first producing GOR (m3/m3)", True, f"{first_gor:.1f}")
    bhp_hint = group["Reservoir_Pressure_kPa"].min()
    record(case, "INFO minimum average pressure (kPa)", True, f"{bhp_hint:.1f}")


def main():
    df = pd.read_csv(DATASET_CSV, parse_dates=["Date"])

    record("ALL", "column names and order unchanged", list(df.columns) == EXPECTED_COLUMNS)

    for case, (folder, prefix) in CASES.items():
        group = df[df["Drive_Mechanism"] == case].reset_index(drop=True)
        if group.empty:
            record(case, "case present in dataset", False)
            continue
        validate_case(case, group, folder, prefix)

    failures = 0
    current = None
    for case, name, passed, detail in results:
        if case != current:
            print(f"\n[{case}]")
            current = case
        tag = "INFO" if name.startswith("INFO") else ("PASS" if passed else "FAIL")
        if tag == "FAIL":
            failures += 1
        print(f"  {tag}  {name}" + (f"  ({detail})" if detail else ""))

    checks = sum(1 for r in results if not r[1].startswith("INFO"))
    print(f"\n{checks - failures}/{checks} checks passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
