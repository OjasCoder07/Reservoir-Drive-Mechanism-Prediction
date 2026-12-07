"""Tests for the production-trend diagnostic (src/validation/production_diagnostic.py).

Cases are generated from the material-balance equation with the PVT table in
tests/data, so each mechanism has a physically consistent production history.
These are synthetic cases: they show the logic behaves as designed, not that
the thresholds are calibrated on field data.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.validation import jamalbayli as jb
from src.validation import production_diagnostic as pdg

DATA = Path(__file__).resolve().parent / "data"
PB, CF, CW, SWC, N_OIL = 15000.0, 4.5e-7, 4.5e-7, 0.20, 8.0e6

PVT = jb.PVT(pd.read_csv(DATA / "PVT_Test.csv"))
_BASE = pd.read_csv(DATA / "Production_History_Test.csv")
_T = _BASE["Time_day"].to_numpy(dtype=float)
_NP_BASE = _BASE["Cumulative_Oil_m3"].to_numpy(dtype=float)


def _bo(p): return float(PVT.interpolate(p, "Bo_rm3_sm3")[0])
def _rs(p): return float(PVT.interpolate(p, "Rs_sm3_sm3")[0])
def _bg(p): return float(PVT.interpolate(p, "Bg_rm3_sm3")[0])


def make_case(kind, aquifer="auto"):
    p0 = {"water": 25000.0, "solution": 25000.0, "gascap": 15000.0, "combo": 15000.0}[kind]
    scale = {"water": 1.0, "solution": 0.55, "gascap": 0.8, "combo": 0.9}[kind]
    m = {"water": 0.0, "solution": 0.0, "gascap": 0.5, "combo": 0.3}[kind]
    if aquifer == "auto":
        aquifer = {"water": (4e8, 0.13), "solution": None, "gascap": None, "combo": (4e8, 0.08)}[kind]
    np_cum = _NP_BASE * scale
    boi, rsi, bgi = _bo(p0), _rs(p0), _bg(p0)

    def producing_gor(p, rf):
        if kind == "water":
            return rsi
        if kind == "solution":
            return _rs(p) if p >= PB else min(_rs(p) * (1 + 14 * ((PB - p) / PB) ** 1.3), 8 * rsi)
        if kind == "gascap":
            return rsi * (1.35 + 5.0 * rf)
        return rsi * (1.30 + 3.0 * rf)

    n = len(_T)
    pressure = np.zeros(n); gp = np.zeros(n); pressure[0] = p0
    influx, p_aq = 0.0, p0
    for i in range(1, n):
        dt, d_oil, rf = _T[i] - _T[i - 1], np_cum[i] - np_cum[i - 1], np_cum[i] / N_OIL

        def residual(p):
            g = gp[i - 1] + d_oil * producing_gor(p, rf)
            voidage = np_cum[i] * _bo(p) + (g - np_cum[i] * _rs(p)) * _bg(p)
            oil = N_OIL * ((_bo(p) - boi) + (rsi - _rs(p)) * _bg(p))
            cap = N_OIL * m * boi * (_bg(p) / bgi - 1)
            rock = N_OIL * boi * (CW * SWC + CF) / (1 - SWC) * (p0 - p)
            water = 0.0
            if aquifer:
                w_ei, j = aquifer
                water = influx + (w_ei / p0) * (p_aq - 0.5 * (pressure[i - 1] + p)) * (1 - np.exp(-j * p0 * dt / w_ei))
            return oil + cap + rock + water - voidage

        p_new = brentq(residual, 5000.0, p0 + 300.0)
        if aquifer:
            w_ei, j = aquifer
            influx += (w_ei / p0) * (p_aq - 0.5 * (pressure[i - 1] + p_new)) * (1 - np.exp(-j * p0 * dt / w_ei))
            p_aq = p0 * (1 - influx / w_ei)
        pressure[i] = p_new
        gp[i] = gp[i - 1] + d_oil * producing_gor(p_new, rf)

    return pd.DataFrame({
        "Time_day": _T,
        "Reservoir_Pressure_kPa": np.round(pressure, 1),
        "Cumulative_Oil_m3": np.round(np_cum, 1),
        "Cumulative_Gas_m3": np.round(gp, 1),
    })


def diagnose(df, **kwargs):
    args = dict(production=df, pvt=PVT, bubble_point=PB, rock_compressibility=CF,
                initial_oil_in_place_sm3=N_OIL)
    args.update(kwargs)
    return pdg.diagnose_production(**args)


@pytest.fixture(scope="module")
def cases():
    return {k: make_case(k) for k in ("water", "solution", "gascap", "combo")}


def test_water_drive_is_identified(cases):
    r = diagnose(cases["water"])
    assert r["result"] == pdg.WATER and r["confidence"] == "High"


def test_solution_gas_drive_is_identified(cases):
    r = diagnose(cases["solution"])
    assert r["result"] == pdg.SOLUTION_GAS and r["confidence"] == "High"


@pytest.mark.parametrize("kind", ["gascap", "combo"])
def test_gas_cap_bearing_cases_are_narrowed_but_not_split_without_m(cases, kind):
    assert diagnose(cases[kind])["result"] == pdg.GAS_CAP_OR_COMBINATION


def test_known_gas_cap_size_separates_gas_cap_from_combination(cases):
    assert diagnose(cases["gascap"], gas_cap_ratio=0.5)["result"] == pdg.GAS_CAP
    assert diagnose(cases["combo"], gas_cap_ratio=0.3)["result"] == pdg.COMBINATION


def test_split_depends_on_m_so_confidence_is_low(cases):
    r = diagnose(cases["gascap"], gas_cap_ratio=0.5)
    assert r["confidence"] == "Low"
    assert any("gas-cap m" in k for k in r["sensitivity"])


def test_partial_aquifer_is_inconclusive():
    r = diagnose(make_case("water", aquifer=(1e8, 0.02)))
    assert r["result"] == pdg.INCONCLUSIVE and r["confidence"] == "n/a"


def test_declared_gas_cap_not_visible_in_gor_is_inconclusive_not_forced(cases):
    assert diagnose(cases["water"], initial_free_gas=True)["result"] == pdg.INCONCLUSIVE


def test_declared_gas_cap_with_depletion_data_lowers_confidence(cases):
    r = diagnose(cases["solution"], initial_free_gas=True)
    assert r["result"] == pdg.SOLUTION_GAS and r["confidence"] == "Low"


def test_hcpv_input_is_equivalent_to_oil_in_place(cases):
    boi = _bo(25000.0)
    r = diagnose(cases["water"], initial_oil_in_place_sm3=None, initial_hcpv_rm3=N_OIL * boi)
    assert r["result"] == pdg.WATER


def test_wrong_ooip_never_yields_a_confident_wrong_label(cases):
    for factor in (0.7, 1.3):
        r = diagnose(cases["solution"], initial_oil_in_place_sm3=N_OIL * factor)
        assert r["result"] in (pdg.SOLUTION_GAS, pdg.INCONCLUSIVE)


def test_too_little_production_is_inconclusive(cases):
    tiny = cases["water"].copy()
    tiny[["Cumulative_Oil_m3", "Cumulative_Gas_m3"]] *= 0.001
    assert diagnose(tiny)["result"] == pdg.INCONCLUSIVE


def test_too_few_records_is_refused(cases):
    with pytest.raises(pdg.DiagnosticError):
        diagnose(cases["water"].iloc[:6])


def test_pvt_range_too_narrow_is_refused_not_extrapolated(cases):
    narrow = jb.PVT(pd.read_csv(DATA / "PVT_Test.csv").query("Pressure_kPa >= 20000"))
    with pytest.raises(ValueError, match="extrapolation refused"):
        diagnose(cases["water"], pvt=narrow)


def test_missing_volume_is_refused(cases):
    with pytest.raises(pdg.DiagnosticError):
        diagnose(cases["water"], initial_oil_in_place_sm3=None)


def test_result_carries_evidence_and_trend_data(cases):
    r = diagnose(cases["gascap"])
    assert {"Indicator", "Value", "Reading"} <= set(r["evidence"][0])
    assert {"Producing_GOR_sm3_sm3", "Rs_at_pressure_sm3_sm3"} <= set(r["trend_df"].columns)
    assert len(r["trend_df"]) == len(cases["gascap"])
