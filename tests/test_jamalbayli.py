import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.validation import jamalbayli as jb

DATASET = PROJECT_ROOT / "data" / "processed" / "cmg_jamalbayli_dataset.csv"


def synthetic_pvt_table(volatile=False):
    p = np.linspace(10000.0, 30000.0, 41)
    table = pd.DataFrame({
        "Pressure_kPa": p,
        "Bo_rm3_sm3": 1.20 + 4.0e-6 * (30000.0 - p),
        "Rs_sm3_sm3": 95.8 * np.clip(p / 20000.0, 0.0, 1.0),
        "Bg_rm3_sm3": 60.0 / p,
    })
    table.loc[p > 20000.0, "Rs_sm3_sm3"] = 95.8
    if volatile:
        table["Rv_sm3_sm3"] = 2.0e-4 * (p / 30000.0)
        table["Evaporation_Factor"] = 1.0e-3 * (p / 30000.0)
    return table


def forward_cumulatives(omega_bar, s_o, props, props0):
    qo = 1.0 / props0["B"] - (s_o / props["B"] + (1.0 - s_o) * props["alpha_star"]) * omega_bar
    qg = props0["Ro"] / props0["B"] - (
        (1.0 - s_o) * props["alpha_p"] + s_o * props["Ro"] / props["B"]
    ) * omega_bar
    return qo, qg


@pytest.mark.parametrize("volatile", [False, True])
def test_round_trip_recovers_true_pore_volume_ratio(volatile):
    pvt = jb.PVT(synthetic_pvt_table(volatile), volatile_oil=volatile)
    p0 = 28000.0
    pressure = np.linspace(p0, 14000.0, 15)
    omega_true = np.linspace(1.0, 0.82, 15)
    s_o = np.linspace(1.0, 0.70, 15)

    props = pvt.properties(pressure)
    props0 = {k: float(v[0]) for k, v in pvt.properties(np.array([p0])).items()}
    qo_bar, qg_bar = forward_cumulatives(omega_true, s_o, props, props0)

    omega0 = 3.0e7
    result = jb.jamalbayli_indexes(pressure, p0, qo_bar * omega0, qg_bar * omega0, omega0, pvt, 5.0e-7)

    assert np.allclose(result["Omega_bar"], omega_true, rtol=1e-10, atol=1e-10)
    assert np.allclose(result["Omega_p_bar"], omega_true * p0 / pressure, rtol=1e-10)
    phi = np.exp(5.0e-7 * (pressure - p0))
    assert np.allclose(result["Omega_m_bar"], omega_true / phi, rtol=1e-10)


def test_paper_eq12_literal_positive_production_sign_is_wrong():
    pvt = jb.PVT(synthetic_pvt_table(False))
    p0, p = 28000.0, np.array([22000.0])
    props = pvt.properties(p)
    props0 = {k: float(v[0]) for k, v in pvt.properties(np.array([p0])).items()}
    omega_true = np.array([0.97])
    qo, qg = forward_cumulatives(omega_true, np.array([0.85]), props, props0)

    b, ro, ap, ast = props["B"], props["Ro"], props["alpha_p"], props["alpha_star"]
    b0, ro0 = props0["B"], props0["Ro"]
    literal = ((ro - ap * b) * (qo + 1 / b0) - (qg + ro0 / b0) * (1 - ast * b)) / (ast * ro - ap)
    literal_negated = ((ro - ap * b) * (-qo + 1 / b0) - (-qg + ro0 / b0) * (1 - ast * b)) / (ast * ro - ap)

    assert abs(literal[0] - 0.97) > 0.05
    assert literal_negated[0] == pytest.approx(0.97, rel=1e-10)
    assert jb.pore_volume_ratio(qo, qg, props, props0)[0] == pytest.approx(0.97, rel=1e-10)


def test_no_production_gives_unit_pore_volume_ratio():
    pvt = jb.PVT(synthetic_pvt_table(False))
    props0 = {k: float(v[0]) for k, v in pvt.properties(np.array([28000.0])).items()}
    assert jb.pore_volume_ratio(0.0, 0.0, props0, props0) == pytest.approx(1.0, abs=1e-12)


def test_black_oil_alpha_p_equals_inverse_bg_and_matches_paper_form():
    p = np.array([25000.0])
    z, t_res, p_sc, t_sc = 0.92, 360.0, 101.325, 288.15
    bg = jb.gas_fvf_from_z(p, z, t_res, p_sc, t_sc)
    beta = t_sc / t_res
    paper_alpha_p = p * beta / (z * p_sc)
    assert (1.0 / bg)[0] == pytest.approx(paper_alpha_p[0], rel=1e-12)


def test_pvt_extrapolation_is_refused():
    pvt = jb.PVT(synthetic_pvt_table(False))
    with pytest.raises(ValueError, match="extrapolation refused"):
        pvt.properties(np.array([9000.0]))


def test_pvt_missing_columns_reported():
    table = synthetic_pvt_table(False).drop(columns=["Bg_rm3_sm3"])
    with pytest.raises(jb.MissingInputsError):
        jb.PVT(table)


def test_volatile_oil_requires_volatile_columns():
    with pytest.raises(jb.MissingInputsError):
        jb.PVT(synthetic_pvt_table(False), volatile_oil=True)


@pytest.mark.parametrize(
    "p_bar, expected",
    [(0.914, 1.094), (0.833, 1.200), (0.760, 1.315), (0.695, 1.439), (0.580, 1.723)],
)
def test_paper_table1_incompressible_depletion_gives_inverse_relative_pressure(p_bar, expected):
    assert 1.0 / p_bar == pytest.approx(expected, abs=1.5e-3)


@pytest.mark.parametrize(
    "omega_p, omega_m, expected",
    [
        (1.094, 1.000, "Depletion"),
        (1.315, 1.000, "Depletion"),
        (1.031, 1.000, "Depletion"),
        (1.091, 0.999, "Depletion"),
        (1.009, 0.986, "Inconclusive (multiple classifications possible)"),
        (1.073, 0.978, "Partial waterdrive"),
        (0.926, 0.860, "Active waterdrive"),
        (0.998, 0.978, "Inconclusive (multiple classifications possible)"),
        (0.851, 0.719, "Active waterdrive"),
        (0.885, 0.790, "Active waterdrive"),
        (0.95, 1.05, "Not classified (outside Table 2)"),
        (1.0, 1.0, "Not classified (outside Table 2)"),
        (np.nan, 1.0, "Not classified (index unavailable)"),
    ],
)
def test_classification_follows_paper_table2(omega_p, omega_m, expected):
    assert jb.classify_drive(omega_p, omega_m) == expected


def test_missing_inputs_are_reported_and_nothing_is_fabricated(tmp_path, monkeypatch):
    monkeypatch.setattr(jb, "INPUTS_JSON", tmp_path / "absent.json")
    monkeypatch.setattr(jb, "RESULTS_CSV", tmp_path / "results.csv")
    monkeypatch.setattr(jb, "STATUS_CSV", tmp_path / "status.csv")
    monkeypatch.setattr(jb, "REQUIREMENTS_REPORT", tmp_path / "report.txt")

    code = jb.main()

    assert code == 2
    assert not (tmp_path / "results.csv").exists()
    report = (tmp_path / "report.txt").read_text()
    for needle in ("pvt_table_csv", "bubble_point_kPa", "volatile_oil", "Water Drive.initial_free_gas",
                   "Gas Cap Drive.initial_volume"):
        assert needle in report


@pytest.fixture(scope="module")
def project_data():
    return pd.read_csv(DATASET, parse_dates=["Date"])


def synthetic_inputs(tmp_path):
    synthetic_pvt_table(False).to_csv(tmp_path / "pvt.csv", index=False)
    cases = {
        name: {"initial_free_gas": False, "initial_oil_in_place_sm3": 1.0e7}
        for name in ("Water Drive", "Gas Cap Drive", "Solution Gas Drive", "Combination Drive")
    }
    return {
        "pvt_table_csv": str(tmp_path / "pvt.csv"),
        "bubble_point_kPa": 20000.0,
        "volatile_oil": False,
        "rock_compressibility_1_per_kPa": 5.0e-7,
        "cases": cases,
    }


def test_applicability_guard_on_real_project_data_flags_free_gas_cases(project_data, tmp_path):
    inputs = synthetic_inputs(tmp_path)
    pvt = jb.resolve_pvt(inputs)

    for name in ("Water Drive", "Solution Gas Drive"):
        group = project_data[project_data["Drive_Mechanism"] == name]
        assert jb.check_applicability(group, inputs["cases"][name], inputs, pvt) == pytest.approx(24078.486328)

    for name in ("Gas Cap Drive", "Combination Drive"):
        group = project_data[project_data["Drive_Mechanism"] == name]
        with pytest.raises(jb.ApplicabilityError, match="GOR"):
            jb.check_applicability(group, inputs["cases"][name], inputs, pvt)


def test_declared_initial_free_gas_is_rejected(project_data, tmp_path):
    inputs = synthetic_inputs(tmp_path)
    inputs["cases"]["Water Drive"]["initial_free_gas"] = True
    pvt = jb.resolve_pvt(inputs)
    group = project_data[project_data["Drive_Mechanism"] == "Water Drive"]
    with pytest.raises(jb.ApplicabilityError, match="free gas"):
        jb.check_applicability(group, inputs["cases"]["Water Drive"], inputs, pvt)


def test_pipeline_mechanics_on_real_dataset_with_synthetic_inputs_only(tmp_path, monkeypatch):
    inputs = synthetic_inputs(tmp_path)
    inputs_path = tmp_path / "inputs.json"
    inputs_path.write_text(json.dumps(inputs))

    monkeypatch.setattr(jb, "INPUTS_JSON", inputs_path)
    monkeypatch.setattr(jb, "RESULTS_CSV", tmp_path / "results.csv")
    monkeypatch.setattr(jb, "STATUS_CSV", tmp_path / "status.csv")
    monkeypatch.setattr(jb, "REQUIREMENTS_REPORT", tmp_path / "report.txt")

    assert jb.main() == 0

    status = pd.read_csv(tmp_path / "status.csv").set_index("Drive_Mechanism")["Status"]
    assert status["Water Drive"] == "Calculated"
    assert status["Solution Gas Drive"] == "Calculated"
    assert status["Gas Cap Drive"] == "Not applicable"
    assert status["Combination Drive"] == "Not applicable"

    results = pd.read_csv(tmp_path / "results.csv")
    assert set(results["Drive_Mechanism"]) == {"Water Drive", "Solution Gas Drive"}
    first = results.groupby("Drive_Mechanism").first()
    assert np.allclose(first["Omega_bar"], 1.0) and np.allclose(first["Omega_p_bar"], 1.0)
    assert (first["Classification"] == "Initial state").all()
    assert np.isfinite(results[["Omega_bar", "Omega_p_bar", "Omega_m_bar"]].to_numpy()).all()


REGRESSION_DATA_DIR = Path(__file__).resolve().parent / "data"


def test_regression_synthetic_water_drive_case():
    production = pd.read_csv(REGRESSION_DATA_DIR / "Production_History_Test.csv")
    pvt = jb.PVT(pd.read_csv(REGRESSION_DATA_DIR / "PVT_Test.csv"), volatile_oil=False)

    assert production["Time_day"].iloc[0] == 0
    p0 = float(production["Reservoir_Pressure_kPa"].iloc[0])
    assert p0 > 15000.0  # above bubble point

    initial_pv = jb.initial_pore_volume(
        {"initial_oil_in_place_sm3": 8_000_000.0, "initial_hcpv_rm3": None}, pvt, p0
    )
    assert initial_pv == pytest.approx(10_568_080.0, rel=1e-6)

    results = jb.jamalbayli_indexes(
        pressure=production["Reservoir_Pressure_kPa"].to_numpy(),
        p0=p0,
        cum_oil=production["Cumulative_Oil_m3"].to_numpy(),
        cum_gas=production["Cumulative_Gas_m3"].to_numpy(),
        initial_pore_volume=initial_pv,
        pvt=pvt,
        rock_compressibility=4.5e-7,
    )

    final_omega_p = float(results["Omega_p_bar"][-1])
    final_omega_m = float(results["Omega_m_bar"][-1])

    assert final_omega_p == pytest.approx(0.9174, abs=1e-3)
    assert final_omega_m == pytest.approx(0.7644, abs=1e-3)
    assert jb.classify_drive(final_omega_p, final_omega_m) == "Active waterdrive"

