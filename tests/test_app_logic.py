"""Tests for app/app.py logic that does not need a running Streamlit.

The functions are pulled out of app.py with `ast` and executed against a tiny
stub of `streamlit` (only session_state is used by the callbacks). This checks
the analysis/comparison code path and the slider <-> number-box sync logic.
It does NOT render any widget: use streamlit.testing.v1.AppTest for that.
"""
import ast
import io
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.validation import jamalbayli as jb
from src.validation import production_diagnostic as pdg
import app.ui_helpers as ui
import test_production_diagnostic as tpd

DATA = Path(__file__).resolve().parent / "data"
WANTED_FUNCS = {
    "read_uploaded_csv", "_not_applicable_outcome", "run_jamalbayli_analysis",
    "find_first_unity_crossing", "pressure_axis_range",
    "compare_rf_with_jamalbayli", "compare_rf_with_diagnostic",
    "missing_jamalbayli_inputs",
    "_num_key", "_slider_key", "_on_number_change", "_on_slider_change",
    "_load_example", "_clear_all", "_autofill_oil",
}
WANTED_ASSIGNS = {
    "PRODUCTION_REQUIRED_COLUMNS", "VOLUME_OIL_IN_PLACE", "VOLUME_HCPV",
    "FREE_GAS_NOT_APPLICABLE", "SATURATED_NOT_APPLICABLE", "DIAGNOSTIC_NEEDS_FILES",
}


class _State(dict):
    pass


@pytest.fixture(scope="module")
def app():
    tree = ast.parse((ROOT / "app" / "app.py").read_text(encoding="utf-8"))
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in WANTED_FUNCS:
            node.decorator_list = []
            body.append(node)
        elif isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in WANTED_ASSIGNS:
            body.append(node)
    module = ast.Module(body=body, type_ignores=[])
    st = types.SimpleNamespace(session_state=_State())
    ns = {"st": st, "pd": pd, "np": np, "jb": jb, "pdg": pdg, "ui": ui}
    exec(compile(module, "app_extract", "exec"), ns)
    ns["_st"] = st
    return types.SimpleNamespace(**ns)


def upload(path_or_df):
    if isinstance(path_or_df, pd.DataFrame):
        return io.BytesIO(path_or_df.to_csv(index=False).encode())
    return io.BytesIO(Path(path_or_df).read_bytes())


def run(app, production, free_gas=False, m=None, pvt=None, **over):
    args = dict(
        production_file=upload(production),
        pvt_file=upload(pvt if pvt is not None else DATA / "PVT_Test.csv"),
        bubble_point=15000.0, initial_free_gas=free_gas, volatile_oil=False,
        rock_compressibility=4.5e-7, volume_type=app.VOLUME_OIL_IN_PLACE,
        initial_volume=8.0e6, gas_cap_ratio=m,
    )
    args.update(over)
    return app.run_jamalbayli_analysis(**args)


WATER = DATA / "Production_History_Test.csv"


# ---------------- analysis path (expected numbers from the brief) -------------
def test_water_case_numbers(app):
    out = run(app, WATER)
    assert out["status"] == "ok"
    final = out["result_df"].iloc[-1]
    assert round(final["Omega_p_bar"], 4) == 0.9174
    assert round(final["Omega_bar"], 4) == 0.7629
    assert round(final["Omega_m_bar"], 4) == 0.7644
    assert final["Classification"] == "Active waterdrive"
    assert out["p0"] == 25000.0 and len(out["result_df"]) == 131
    cross = app.find_first_unity_crossing(
        out["result_df"]["Time_day"], out["result_df"]["Omega_p_bar"], out["result_df"]["Date"])
    assert cross["found"] and round(cross["time_day"]) == 2919
    assert cross["date"].strftime("%Y-%m-%d") == "2022-12-28"


def test_water_with_free_gas_is_not_applicable_and_inconclusive(app):
    out = run(app, WATER, free_gas=True)
    assert out["status"] == "not_applicable"
    assert out["diagnostic"]["result"] == pdg.INCONCLUSIVE


@pytest.fixture(scope="module")
def cases():
    return {k: tpd.make_case(k) for k in ("water", "solution", "gascap", "combo")}


def test_gas_cap_cases(app, cases):
    d = run(app, cases["gascap"], free_gas=True)["diagnostic"]
    assert (d["result"], d["confidence"]) == (pdg.GAS_CAP_OR_COMBINATION, "High")
    d = run(app, cases["gascap"], free_gas=True, m=0.5)["diagnostic"]
    assert (d["result"], d["confidence"]) == (pdg.GAS_CAP, "Low")
    d = run(app, cases["combo"], free_gas=True, m=0.3)["diagnostic"]
    assert (d["result"], d["confidence"]) == (pdg.COMBINATION, "Low")


def test_solution_gas_is_depletion_in_jamalbayli(app, cases):
    out = run(app, cases["solution"])
    assert out["status"] == "ok"
    assert out["result_df"]["Classification"].iloc[-1] == "Depletion"
    assert out["diagnostic"] is None


def test_water_synthetic_is_active_waterdrive(app, cases):
    out = run(app, cases["water"])
    assert out["result_df"]["Classification"].iloc[-1] == "Active waterdrive"


# ---------------- edge cases ---------------------------------------------------
def test_no_files(app):
    with pytest.raises(ValueError, match="upload both"):
        app.run_jamalbayli_analysis(None, None, 15000.0, False, False, 4.5e-7,
                                    app.VOLUME_OIL_IN_PLACE, 8e6)
    out = app.run_jamalbayli_analysis(None, None, 15000.0, True, False, 4.5e-7,
                                      app.VOLUME_OIL_IN_PLACE, 8e6)
    assert out["status"] == "not_applicable" and out["diagnostic"] is None


def test_bubble_point_above_p0_goes_to_diagnostic(app):
    out = run(app, WATER, bubble_point=26000.0)
    assert out["status"] == "not_applicable" and out["diagnostic"] is not None


def test_zero_rock_compressibility_errors(app):
    with pytest.raises(ValueError, match="positive rock compressibility"):
        run(app, WATER, rock_compressibility=0.0)


def test_volatile_without_columns_names_them(app):
    with pytest.raises(jb.MissingInputsError, match="Rv_sm3_sm3"):
        run(app, WATER, volatile_oil=True)


def test_narrow_pvt_refuses_extrapolation(app):
    narrow = pd.read_csv(DATA / "PVT_Test.csv").query("Pressure_kPa >= 20000")
    with pytest.raises(ValueError, match="extrapolation refused"):
        run(app, WATER, pvt=narrow)


@pytest.mark.parametrize("bad", [
    pd.read_csv(WATER).drop(columns=["Cumulative_Gas_m3"]),
    pd.DataFrame({"a": ["x", "y"]}),
    pd.DataFrame(),
])
def test_bad_production_files_give_clear_errors(app, bad):
    with pytest.raises(ValueError):
        run(app, bad)


def test_few_records_with_free_gas_notes_diagnostic_failure(app):
    out = run(app, pd.read_csv(WATER).iloc[:6], free_gas=True)
    assert out["status"] == "not_applicable" and out["diagnostic"] is None
    assert "could not be completed" in out["diagnostic_note"]


# ---------------- comparison wording ------------------------------------------
def test_comparison_never_calls_rf_wrong_and_accepts_missing_inputs(app):
    txt, verdict, expl = app.compare_rf_with_jamalbayli(
        "Water Drive", {"status": "missing_inputs", "message": "x"})
    assert verdict == "cannot_compare" and txt == "Not calculated"
    out = run(app, WATER)
    assert app.compare_rf_with_jamalbayli("Water Drive", out)[1] == "agree"
    assert app.compare_rf_with_jamalbayli("Solution Gas Drive", out)[1] == "disagree"
    assert app.compare_rf_with_jamalbayli("Gas Cap Drive", out)[1] == "cannot_compare"


# ---------------- missing Jamalbayli inputs -----------------------------------
def test_missing_jamalbayli_inputs(app):
    blank = dict(bubble_point=None, rock_compressibility=None, volume_type=None, initial_volume=None)
    assert app.missing_jamalbayli_inputs(blank) == [
        "Bubble Point Pressure (kPa)", "Rock Compressibility (1/kPa)",
        "Initial reservoir volume information"]
    part = dict(blank, bubble_point=1.0, rock_compressibility=1e-7, volume_type=app.VOLUME_HCPV)
    assert app.missing_jamalbayli_inputs(part) == [app.VOLUME_HCPV]


# ---------------- slider <-> number sync callbacks ----------------------------
def test_sync_callbacks(app):
    s = app._st.session_state
    s.clear()
    s["ml_porosity"] = 0.22
    app._on_number_change("porosity")
    assert s["ml_porosity_slider"] == 0.22
    s["ml_porosity_slider"] = 0.305
    app._on_slider_change("porosity")
    assert s["ml_porosity"] == 0.305
    s["ml_rock_comp"] = 3.1e-6
    app._on_number_change("rock_comp")
    assert s["ml_rock_comp_slider"] == pytest.approx(3.1e-6)


def test_load_example_clear_and_autofill(app):
    s = app._st.session_state
    s.clear()
    app._load_example("gas_cap")
    assert all(s[f"ml_{f['name']}"] is not None for f in ui.ML_FIELDS)
    assert s["ml_pressure"] == 4453.0 and s["ml_gas_sat"] == 0.396
    app._clear_all()
    assert all(s[f"ml_{f['name']}"] is None for f in ui.ML_FIELDS)
    s["ml_water_sat"], s["ml_gas_sat"] = 0.30, 0.20
    app._autofill_oil()
    assert s["ml_oil_sat"] == 0.5 and s["ml_oil_sat_slider"] == 0.5
    s["ml_water_sat"], s["ml_gas_sat"] = 0.60, 0.55   # sum > 1: cannot come from the widgets, guards the callback
    app._autofill_oil()
    assert "outside" in s["ml_autofill_msg"]