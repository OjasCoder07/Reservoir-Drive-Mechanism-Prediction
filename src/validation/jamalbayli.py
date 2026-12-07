from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_CSV = PROJECT_ROOT / "data" / "processed" / "cmg_jamalbayli_dataset.csv"
INPUTS_JSON = PROJECT_ROOT / "data" / "inputs" / "jamalbayli_inputs.json"
RESULTS_CSV = PROJECT_ROOT / "data" / "processed" / "jamalbayli_results.csv"
STATUS_CSV = PROJECT_ROOT / "data" / "processed" / "jamalbayli_case_status.csv"
REQUIREMENTS_REPORT = PROJECT_ROOT / "data" / "processed" / "jamalbayli_requirements_report.txt"

UNITY_TOLERANCE = 1e-2
INITIAL_GOR_TOLERANCE = 0.15

PVT_REQUIRED_COLUMNS = ["Pressure_kPa", "Bo_rm3_sm3", "Rs_sm3_sm3", "Bg_rm3_sm3"]
PVT_VOLATILE_COLUMNS = ["Rv_sm3_sm3", "Evaporation_Factor"]

HOW_TO_OBTAIN = {
    "inputs_file": (
        "Create data/inputs/jamalbayli_inputs.json from "
        "data/inputs/jamalbayli_inputs.template.json."
    ),
    "pvt_table_csv": (
        "Export the black-oil PVT table used by the CMG model (IMEX *PVT / "
        "Builder Component > PVT table) with columns "
        "Pressure_kPa, Bo_rm3_sm3, Rs_sm3_sm3, Bg_rm3_sm3. The table must "
        "cover the full pressure range of the dataset."
    ),
    "bubble_point_kPa": (
        "Bubble-point pressure of the model fluid (IMEX *PBT or the PVT table "
        "saturation point)."
    ),
    "volatile_oil": (
        "true only if the model fluid contains vaporized oil in the gas phase "
        "(e.g. GEM/IMEX *PVTG with Rv); false for conventional black oil."
    ),
    "initial_free_gas": (
        "true if the case starts with a gas cap or free gas (initial gas "
        "saturation > 0 anywhere in the oil zone); check *SO/*SG initial "
        "conditions in the .dat file."
    ),
    "initial_volume": (
        "Provide either initial_oil_in_place_sm3 (CMG Results: Entire Field - "
        "Oil In Place SC at t = 0) or initial_hcpv_rm3 (Pore Volume HC at "
        "t = 0), for the oil zone being analysed."
    ),
    "rock_compressibility_1_per_kPa": (
        "Formation compressibility from the CMG rock data (*CPOR, *PRPOR or "
        "*CROCKTYPE). Required only for the compaction-normalised index "
        "and for drive classification."
    ),
}


class MissingInputsError(Exception):
    def __init__(self, items):
        self.items = list(items)
        super().__init__("; ".join(self.items))


class ApplicabilityError(Exception):
    pass


class PVT:
    def __init__(self, table, volatile_oil=False):
        required = list(PVT_REQUIRED_COLUMNS)
        if volatile_oil:
            required += PVT_VOLATILE_COLUMNS

        missing = [c for c in required if c not in table.columns]
        if missing:
            raise MissingInputsError([f"PVT table is missing columns: {missing}"])

        table = table[required].astype(float).sort_values("Pressure_kPa")

        if table["Pressure_kPa"].duplicated().any():
            raise ValueError("PVT table contains duplicate pressures.")
        if len(table) < 2:
            raise ValueError("PVT table needs at least two pressure rows.")
        if table.isna().any().any():
            raise ValueError("PVT table contains missing values.")
        if (table[["Pressure_kPa", "Bo_rm3_sm3", "Bg_rm3_sm3"]] <= 0).any().any():
            raise ValueError("PVT pressure, Bo and Bg must be positive.")
        if (table["Rs_sm3_sm3"] < 0).any():
            raise ValueError("PVT Rs must be non-negative.")

        self.table = table.reset_index(drop=True)
        self.volatile_oil = bool(volatile_oil)

    @property
    def pressure_range(self):
        return float(self.table["Pressure_kPa"].iloc[0]), float(self.table["Pressure_kPa"].iloc[-1])

    def interpolate(self, pressure, column):
        pressure = np.atleast_1d(np.asarray(pressure, dtype=float))
        low, high = self.pressure_range

        if pressure.min() < low or pressure.max() > high:
            raise ValueError(
                f"Pressure {pressure.min():.1f}-{pressure.max():.1f} kPa is outside "
                f"the PVT table range {low:.1f}-{high:.1f} kPa; extrapolation refused."
            )

        return np.interp(pressure, self.table["Pressure_kPa"], self.table[column])

    def properties(self, pressure):
        bo = self.interpolate(pressure, "Bo_rm3_sm3")
        rs = self.interpolate(pressure, "Rs_sm3_sm3")
        bg = self.interpolate(pressure, "Bg_rm3_sm3")

        if self.volatile_oil:
            rv = self.interpolate(pressure, "Rv_sm3_sm3")
            evaporation = self.interpolate(pressure, "Evaporation_Factor")
        else:
            rv = np.zeros_like(bo)
            evaporation = np.zeros_like(bo)

        return {
            "B": bo,
            "Ro": rs,
            "alpha_p": (1.0 - evaporation) / bg,
            "alpha_star": rv / bg,
        }


def gas_fvf_from_z(pressure_kpa, z_factor, temperature_k, standard_pressure_kpa, standard_temperature_k):
    pressure_kpa = np.asarray(pressure_kpa, dtype=float)
    z_factor = np.asarray(z_factor, dtype=float)
    return (
        z_factor * temperature_k * standard_pressure_kpa
        / (pressure_kpa * standard_temperature_k)
    )


def pore_volume_ratio(cum_oil_bar, cum_gas_bar, props, props0):
    cum_oil_bar = np.asarray(cum_oil_bar, dtype=float)
    cum_gas_bar = np.asarray(cum_gas_bar, dtype=float)

    b, ro = props["B"], props["Ro"]
    ap, ast = props["alpha_p"], props["alpha_star"]
    b0, ro0 = props0["B"], props0["Ro"]

    numerator = (
        (ro - ap * b) * (1.0 / b0 - cum_oil_bar)
        - (ro0 / b0 - cum_gas_bar) * (1.0 - ast * b)
    )
    denominator = ast * ro - ap

    if np.any(np.abs(denominator) < 1e-12):
        raise ValueError("Degenerate denominator (alpha_star * Ro - alpha_p) in Eq. 12.")

    return numerator / denominator


def jamalbayli_indexes(pressure, p0, cum_oil, cum_gas, initial_pore_volume, pvt, rock_compressibility=None):
    pressure = np.asarray(pressure, dtype=float)
    cum_oil = np.asarray(cum_oil, dtype=float)
    cum_gas = np.asarray(cum_gas, dtype=float)

    if initial_pore_volume <= 0:
        raise ValueError("Initial oil-saturated pore volume must be positive.")

    props = pvt.properties(pressure)
    props0 = {k: float(v[0]) for k, v in pvt.properties(np.array([p0])).items()}

    omega = pore_volume_ratio(
        cum_oil / initial_pore_volume,
        cum_gas / initial_pore_volume,
        props,
        props0,
    )

    relative_pressure = pressure / p0
    omega_p = omega / relative_pressure

    if rock_compressibility is None:
        porosity_ratio = np.full_like(omega, np.nan)
        omega_m = np.full_like(omega, np.nan)
    else:
        porosity_ratio = np.exp(rock_compressibility * (pressure - p0))
        omega_m = omega / porosity_ratio

    return {
        "Relative_Pressure": relative_pressure,
        "Omega_bar": omega,
        "Omega_p_bar": omega_p,
        "Porosity_Ratio": porosity_ratio,
        "Omega_m_bar": omega_m,
    }


def compare_to_unity(value, tolerance=UNITY_TOLERANCE):
    if not np.isfinite(value):
        return None
    if value > 1.0 + tolerance:
        return ">1"
    if value < 1.0 - tolerance:
        return "<1"
    return "=1"


def classify_drive(omega_p, omega_m, tolerance=UNITY_TOLERANCE):
    p_state = compare_to_unity(omega_p, tolerance)
    m_state = compare_to_unity(omega_m, tolerance)

    if p_state is None or m_state is None:
        return "Not classified (index unavailable)"

    p_states = (
        ["=1"] if omega_p == 1.0
        else ([">1", "=1", "<1"] if p_state == "=1" else [p_state])
    )

    m_states = [m_state]

    possible_classifications = set()

    for p in p_states:
        for m in m_states:
            if p == ">1" and m == "=1":
                possible_classifications.add("Depletion")
            elif p == ">1" and m == "<1":
                possible_classifications.add("Partial waterdrive")
            elif p == "<1" and m == "<1":
                possible_classifications.add("Active waterdrive")

    if len(possible_classifications) == 1:
        return possible_classifications.pop()

    if len(possible_classifications) > 1:
        return "Inconclusive (multiple classifications possible)"

    return "Not classified (outside Table 2)"

def load_inputs(path=None):
    path = INPUTS_JSON if path is None else Path(path)

    if not path.exists():
        raise MissingInputsError([
            f"inputs_file: {HOW_TO_OBTAIN['inputs_file']}"
        ])

    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)

def resolve_pvt(inputs, project_root=PROJECT_ROOT):
    volatile = inputs.get("volatile_oil")
    pvt_path = inputs.get("pvt_table_csv")

    if volatile is None:
        raise MissingInputsError([f"volatile_oil: {HOW_TO_OBTAIN['volatile_oil']}"])
    if not pvt_path:
        raise MissingInputsError([f"pvt_table_csv: {HOW_TO_OBTAIN['pvt_table_csv']}"])

    pvt_path = Path(pvt_path)
    if not pvt_path.is_absolute():
        pvt_path = Path(project_root) / pvt_path
    if not pvt_path.exists():
        raise MissingInputsError([f"pvt_table_csv: file not found at {pvt_path}"])

    return PVT(pd.read_csv(pvt_path), volatile_oil=bool(volatile))


def collect_missing_inputs(inputs, case_names):
    missing = []

    for key in ("pvt_table_csv", "bubble_point_kPa", "volatile_oil"):
        if inputs.get(key) is None:
            missing.append(f"{key}: {HOW_TO_OBTAIN[key]}")

    if inputs.get("rock_compressibility_1_per_kPa") is None:
        missing.append(
            "rock_compressibility_1_per_kPa: " + HOW_TO_OBTAIN["rock_compressibility_1_per_kPa"]
        )

    cases = inputs.get("cases", {})
    for name in case_names:
        cfg = cases.get(name, {})
        if cfg.get("initial_free_gas") is None:
            missing.append(f"cases.{name}.initial_free_gas: {HOW_TO_OBTAIN['initial_free_gas']}")
        if cfg.get("initial_oil_in_place_sm3") is None and cfg.get("initial_hcpv_rm3") is None:
            missing.append(f"cases.{name}.initial_volume: {HOW_TO_OBTAIN['initial_volume']}")

    return missing


def initial_pore_volume(cfg, pvt, p0):
    if cfg.get("initial_hcpv_rm3") is not None:
        return float(cfg["initial_hcpv_rm3"])
    bo0 = float(pvt.interpolate(np.array([p0]), "Bo_rm3_sm3")[0])
    return float(cfg["initial_oil_in_place_sm3"]) * bo0


def check_applicability(group, cfg, inputs, pvt):
    if not np.isclose(group["Time_day"].iloc[0], 0.0):
        raise ApplicabilityError("Dataset does not start at t = 0, so p0 is not the initial pressure.")

    p0 = float(group["Reservoir_Pressure_kPa"].iloc[0])

    if cfg.get("initial_free_gas"):
        raise ApplicabilityError(
            "Case has initial free gas; the paper's formulation (Eqs. 5-12) assumes "
            "p0 above bubble point and initial oil saturation of 1."
        )

    if p0 <= float(inputs["bubble_point_kPa"]):
        raise ApplicabilityError(
            f"Initial pressure {p0:.1f} kPa is not above the bubble point "
            f"{float(inputs['bubble_point_kPa']):.1f} kPa."
        )

    oil0 = float(group["Oil_Rate_m3_day"].iloc[0])
    gas0 = float(group["Gas_Rate_m3_day"].iloc[0])
    if oil0 > 0:
        rs0 = float(pvt.interpolate(np.array([p0]), "Rs_sm3_sm3")[0])
        gor0 = gas0 / oil0
        if abs(gor0 - rs0) / rs0 > INITIAL_GOR_TOLERANCE:
            raise ApplicabilityError(
                f"Initial producing GOR {gor0:.1f} m3/m3 differs from Rs(p0) = {rs0:.1f} "
                f"m3/m3 by more than {100 * INITIAL_GOR_TOLERANCE:.0f}%, which indicates "
                "free gas production or a PVT mismatch."
            )

    return p0


def analyse_case(group, cfg, inputs, pvt):
    group = group.sort_values("Time_day").reset_index(drop=True)
    p0 = check_applicability(group, cfg, inputs, pvt)
    omega0 = initial_pore_volume(cfg, pvt, p0)

    cf = inputs.get("rock_compressibility_1_per_kPa")
    indexes = jamalbayli_indexes(
        group["Reservoir_Pressure_kPa"].to_numpy(),
        p0,
        group["Cumulative_Oil_m3"].to_numpy(),
        group["Cumulative_Gas_m3"].to_numpy(),
        omega0,
        pvt,
        None if cf is None else float(cf),
    )

    out = group[["Drive_Mechanism", "Date", "Time_day", "Reservoir_Pressure_kPa"]].copy()
    for name, values in indexes.items():
        out[name] = values

    labels = []
    for pbar, op, om in zip(out["Relative_Pressure"], out["Omega_p_bar"], out["Omega_m_bar"]):
        if abs(1.0 - pbar) < 1e-9:
            labels.append("Initial state")
        else:
            labels.append(classify_drive(op, om))
    out["Classification"] = labels

    return out


def write_requirements_report(missing, path=None):
    path = REQUIREMENTS_REPORT if path is None else path
    lines = ["Jamalbayli index calculation could not be performed.", "", "Missing inputs:"]
    lines += [f"  - {item}" for item in missing]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "\n".join(lines)


def main():
    df = pd.read_csv(DATASET_CSV, parse_dates=["Date"])
    case_names = list(df["Drive_Mechanism"].unique())

    try:
        inputs = load_inputs()
    except MissingInputsError as error:
        print(write_requirements_report(error.items + collect_missing_inputs({}, case_names)))
        return 2

    missing = collect_missing_inputs(inputs, case_names)
    hard_missing = [m for m in missing if not m.startswith("rock_compressibility")]
    if hard_missing:
        print(write_requirements_report(missing))
        return 2

    try:
        pvt = resolve_pvt(inputs)
    except MissingInputsError as error:
        print(write_requirements_report(error.items))
        return 2

    results = []
    status = []

    for name in case_names:
        group = df[df["Drive_Mechanism"] == name]
        cfg = inputs["cases"][name]
        try:
            result = analyse_case(group, cfg, inputs, pvt)
        except ApplicabilityError as error:
            status.append({"Drive_Mechanism": name, "Status": "Not applicable", "Detail": str(error)})
            continue

        results.append(result)
        final = result.iloc[-1]
        status.append({
            "Drive_Mechanism": name,
            "Status": "Calculated",
            "Detail": f"final Omega_p_bar={final['Omega_p_bar']:.4f}, "
                      f"Omega_m_bar={final['Omega_m_bar']:.4f}, {final['Classification']}",
        })

    STATUS_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(status).to_csv(STATUS_CSV, index=False)
    print(pd.DataFrame(status).to_string(index=False))

    if missing:
        print("\nNote: " + "; ".join(missing))

    if not results:
        return 3

    pd.concat(results, ignore_index=True).to_csv(RESULTS_CSV, index=False)
    print(f"\nResults written to {RESULTS_CSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
