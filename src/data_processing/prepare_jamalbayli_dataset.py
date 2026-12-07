from pathlib import Path
import re

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CMG_RESULTS_DIR = PROJECT_ROOT / "data" / "cmg_results"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_XLSX = PROCESSED_DIR / "cmg_jamalbayli_dataset.xlsx"
OUTPUT_CSV = PROCESSED_DIR / "cmg_jamalbayli_dataset.csv"

CASES = {
    "water_drive": {
        "label": "Water Drive",
        "folder": "water_drive",
        "prefix": "Water_Heterogeneous",
    },
    "gas_cap_drive": {
        "label": "Gas Cap Drive",
        "folder": "gas_cap_drive",
        "prefix": "GasCap_Heterogeneous",
    },
    "solution_gas_drive": {
        "label": "Solution Gas Drive",
        "folder": "solution_gas_drive",
        "prefix": "SolutionGas_Heterogenous",
    },
    "combination_drive": {
        "label": "Combination Drive",
        "folder": "combination_drive",
        "prefix": "Combination_Heterogeneous",
    },
}


def normalize(text):
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def find_excel_file(case_folder, prefix, required_tokens):
    if not case_folder.exists():
        raise FileNotFoundError(f"Folder not found: {case_folder}")

    matches = []

    for path in case_folder.rglob("*"):
        if path.suffix.lower() not in {".xlsx", ".xls"}:
            continue

        filename = normalize(path.stem)

        if not filename.startswith(normalize(prefix)):
            continue

        if all(token in filename for token in required_tokens):
            matches.append(path)

    if not matches:
        raise FileNotFoundError(
            f"No matching file found in {case_folder}\n"
            f"Prefix: {prefix}\n"
            f"Required tokens: {required_tokens}"
        )

    if len(matches) > 1:
        raise ValueError(
            f"Multiple matching files found:\n"
            + "\n".join(str(path) for path in matches)
        )

    return matches[0]


def read_cmg_export(path):
    df = pd.read_excel(path, header=2)
    df = df.dropna(how="all").dropna(axis=1, how="all")
    df.columns = [str(column).strip() for column in df.columns]

    if df.empty:
        raise ValueError(f"No data found in {path}")

    return df


def find_time_column(df):
    for column in df.columns:
        if normalize(column) in {"timeday", "timeindays", "time"}:
            return column

    raise ValueError(f"Time column not found. Columns: {list(df.columns)}")


def find_date_column(df):
    for column in df.columns:
        if normalize(column) == "date":
            return column

    return None


def find_value_column(df, variable_type):
    candidates = []

    for column in df.columns:
        name = normalize(column)

        if name in {"timeday", "timeindays", "time", "date"}:
            continue

        if variable_type == "pressure":
            if "avepres" in name or "averagepressure" in name or "avgpressure" in name:
                candidates.append(column)

        elif variable_type == "oil_rate":
            if "oilrate" in name:
                candidates.append(column)

        elif variable_type == "gas_rate":
            if "gasrate" in name:
                candidates.append(column)

    if len(candidates) != 1:
        raise ValueError(
            f"Expected one {variable_type} column, found {candidates}. "
            f"Available columns: {list(df.columns)}"
        )

    return candidates[0]


DATE_ORIGIN_TOLERANCE = pd.Timedelta(seconds=2)
INTEGRATION_METHOD = "trapezoid"


def extract_timeseries(path, variable_type, output_name):
    df = read_cmg_export(path)

    time_column = find_time_column(df)
    value_column = find_value_column(df, variable_type)

    result = pd.DataFrame({
        "Time_day": pd.to_numeric(df[time_column], errors="coerce"),
        output_name: pd.to_numeric(df[value_column], errors="coerce"),
    })

    date_column = find_date_column(df)

    if date_column is not None:
        result["Date"] = pd.to_datetime(
            df[date_column], errors="coerce"
        )

    result = result.dropna(subset=["Time_day", output_name])
    result = result.sort_values("Time_day")
    result = result.drop_duplicates(subset=["Time_day"], keep="last")
    result = result.reset_index(drop=True)

    if result.empty:
        raise ValueError(f"No valid data found in {path}")

    return result


def derive_date_origin(series_list, label):
    origins = []

    for series in series_list:
        if "Date" not in series.columns:
            continue

        valid = series.dropna(subset=["Date"])

        if valid.empty:
            continue

        origins.append(
            valid["Date"] - pd.to_timedelta(valid["Time_day"], unit="D")
        )

    if not origins:
        print(f"WARNING: no valid dates in CMG exports for {label}")
        return pd.NaT

    origins = pd.concat(origins)
    spread = origins.max() - origins.min()

    if spread > DATE_ORIGIN_TOLERANCE:
        raise ValueError(
            f"Dates in CMG exports for {label} are inconsistent with "
            f"simulation time (origin spread {spread})."
        )

    return origins.dt.round("s").mode().iloc[0]


def interpolate_to_common_time(
    series, common_time, column, hold_initial_step=False
):
    x = series["Time_day"].to_numpy(dtype=float)
    y = series[column].to_numpy(dtype=float)

    values = np.interp(common_time, x, y)
    values[common_time > x.max()] = np.nan

    before = common_time < x.min()

    if hold_initial_step:
        values[before] = y[0]
    else:
        values[before] = np.nan

    return values


def calculate_cumulative_production(time, rate, method=INTEGRATION_METHOD):
    time = np.asarray(time, dtype=float)
    rate = np.asarray(rate, dtype=float)

    if method not in {"trapezoid", "step"}:
        raise ValueError(f"Unknown integration method: {method}")

    cumulative = np.zeros(len(time), dtype=float)

    for i in range(1, len(time)):
        dt = time[i] - time[i - 1]

        if not np.isfinite(dt) or dt < 0:
            raise ValueError("Invalid simulation time interval.")

        if not np.isfinite(rate[i - 1]) or not np.isfinite(rate[i]):
            cumulative[i] = np.nan
            continue

        if not np.isfinite(cumulative[i - 1]):
            cumulative[i] = np.nan
            continue

        if method == "trapezoid":
            increment = 0.5 * (rate[i - 1] + rate[i]) * dt
        else:
            increment = rate[i] * dt

        cumulative[i] = cumulative[i - 1] + increment

    return cumulative


def process_case(config):
    case_folder = CMG_RESULTS_DIR / config["folder"]
    prefix = config["prefix"]

    pressure_file = find_excel_file(
        case_folder, prefix, ["avgreservoirpressure"]
    )
    oil_file = find_excel_file(
        case_folder, prefix, ["oilrate"]
    )
    gas_file = find_excel_file(
        case_folder, prefix, ["gasrate"]
    )

    print(f"\nProcessing {config['label']}")
    print(f"Pressure: {pressure_file.name}")
    print(f"Oil rate: {oil_file.name}")
    print(f"Gas rate: {gas_file.name}")

    pressure = extract_timeseries(
        pressure_file, "pressure", "Reservoir_Pressure_kPa"
    )
    oil = extract_timeseries(
        oil_file, "oil_rate", "Oil_Rate_m3_day"
    )
    gas = extract_timeseries(
        gas_file, "gas_rate", "Gas_Rate_m3_day"
    )

    common_time = np.unique(
        np.concatenate([
            pressure["Time_day"].to_numpy(dtype=float),
            oil["Time_day"].to_numpy(dtype=float),
            gas["Time_day"].to_numpy(dtype=float),
        ])
    )

    result = pd.DataFrame({
        "Time_day": common_time,
        "Reservoir_Pressure_kPa": interpolate_to_common_time(
            pressure, common_time, "Reservoir_Pressure_kPa"
        ),
        "Oil_Rate_m3_day": interpolate_to_common_time(
            oil, common_time, "Oil_Rate_m3_day", hold_initial_step=True
        ),
        "Gas_Rate_m3_day": interpolate_to_common_time(
            gas, common_time, "Gas_Rate_m3_day", hold_initial_step=True
        ),
    })

    result = result.dropna(
        subset=[
            "Reservoir_Pressure_kPa",
            "Oil_Rate_m3_day",
            "Gas_Rate_m3_day",
        ]
    ).reset_index(drop=True)

    if len(result) < 2:
        raise ValueError(
            f"Insufficient overlapping time data for {config['label']}"
        )

    result["Cumulative_Oil_m3"] = calculate_cumulative_production(
        result["Time_day"], result["Oil_Rate_m3_day"]
    )

    result["Cumulative_Gas_m3"] = calculate_cumulative_production(
        result["Time_day"], result["Gas_Rate_m3_day"]
    )

    origin = derive_date_origin([pressure, oil, gas], config["label"])

    if pd.isna(origin):
        result["Date"] = pd.NaT
    else:
        result["Date"] = (
            origin + pd.to_timedelta(result["Time_day"], unit="D")
        ).dt.round("s")

    result.insert(0, "Drive_Mechanism", config["label"])

    result = result[
        [
            "Date",
            "Time_day",
            "Drive_Mechanism",
            "Reservoir_Pressure_kPa",
            "Oil_Rate_m3_day",
            "Gas_Rate_m3_day",
            "Cumulative_Oil_m3",
            "Cumulative_Gas_m3",
        ]
    ]

    print(f"Rows prepared: {len(result)}")
    print(
        f"Pressure range: "
        f"{result['Reservoir_Pressure_kPa'].min():.2f} to "
        f"{result['Reservoir_Pressure_kPa'].max():.2f} kPa"
    )

    return result


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    all_cases = [
        process_case(config)
        for config in CASES.values()
    ]

    combined = pd.concat(all_cases, ignore_index=True)

    numeric_columns = [
        "Time_day",
        "Reservoir_Pressure_kPa",
        "Oil_Rate_m3_day",
        "Gas_Rate_m3_day",
        "Cumulative_Oil_m3",
        "Cumulative_Gas_m3",
    ]

    if combined[numeric_columns].isna().any().any():
        raise ValueError("Missing numeric values in the final dataset.")

    if (combined["Reservoir_Pressure_kPa"] <= 0).any():
        raise ValueError("Non-positive reservoir pressure detected.")

    if (combined[["Oil_Rate_m3_day", "Gas_Rate_m3_day"]] < 0).any().any():
        raise ValueError(
            "Negative production rates detected. Check CMG rate signs."
        )

    summary = (
        combined.groupby("Drive_Mechanism")
        .agg(
            Number_of_Rows=("Time_day", "count"),
            Initial_Pressure_kPa=("Reservoir_Pressure_kPa", "first"),
            Final_Pressure_kPa=("Reservoir_Pressure_kPa", "last"),
            Final_Cumulative_Oil_m3=("Cumulative_Oil_m3", "last"),
            Final_Cumulative_Gas_m3=("Cumulative_Gas_m3", "last"),
        )
        .reset_index()
    )

    combined.to_csv(OUTPUT_CSV, index=False)

    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        combined.to_excel(
            writer, sheet_name="Combined_Data", index=False
        )
        summary.to_excel(
            writer, sheet_name="Summary", index=False
        )

        for mechanism, group in combined.groupby("Drive_Mechanism"):
            group.to_excel(
                writer,
                sheet_name=mechanism.replace(" ", "_")[:31],
                index=False,
            )

    print("\nDataset preparation complete.")
    print(f"Excel: {OUTPUT_XLSX}")
    print(f"CSV: {OUTPUT_CSV}")
    print(f"Combined dataset shape: {combined.shape}")
    print("\nSummary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()