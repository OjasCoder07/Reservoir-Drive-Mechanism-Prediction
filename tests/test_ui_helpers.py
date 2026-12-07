"""Tests for app/ui_helpers.py (pure helpers, no Streamlit needed)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

import ui_helpers as ui

DATA = Path(__file__).resolve().parent / "data"
PROD = (DATA / "Production_History_Test.csv").read_bytes()
PVT = (DATA / "PVT_Test.csv").read_bytes()


def levels(report):
    return [(lvl, txt) for lvl, txt in report["checks"]]


def test_field_specs_match_brief():
    assert len(ui.ML_FIELDS) == 12
    spec = {f["name"]: (f["min"], f["max"], f["step"]) for f in ui.ML_FIELDS}
    assert spec["porosity"] == (0.05, 0.35, 0.005)
    assert spec["rock_comp"] == (1e-6, 2e-5, 1e-7)
    assert spec["oil_sat"] == (0.0, 1.0, 0.01)
    for f in ui.ML_FIELDS:
        assert "e.g." in f["label"]


def test_examples_are_complete_and_in_range():
    for key, ex in ui.EXAMPLES.items():
        assert set(ex) == {f["name"] for f in ui.ML_FIELDS}
        for f in ui.ML_FIELDS:
            assert f["min"] <= ex[f["name"]] <= f["max"], (key, f["name"])
        total, ok = ui.saturation_total(ex["water_sat"], ex["oil_sat"], ex["gas_sat"])
        assert ok, key


def test_slider_defaults_in_range():
    for f in ui.ML_FIELDS:
        assert f["min"] <= ui.slider_default(f) <= f["max"]


def test_rf_confidence_levels():
    assert ui.rf_confidence_level(0.70) == "High"
    assert ui.rf_confidence_level(0.699) == "Medium"
    assert ui.rf_confidence_level(0.50) == "Medium"
    assert ui.rf_confidence_level(0.499) == "Low"


def test_saturation_total():
    assert ui.saturation_total(None, 0.5, 0.1) == (None, False)
    assert ui.saturation_total(0.3, 0.5, 0.2)[1] is True
    assert ui.saturation_total(0.3, 0.5, 0.1)[1] is False


def test_preflight_good_files():
    r = ui.preflight_checks(PROD, PVT, bubble_point=15000.0)
    assert r["records"] == 131 and r["p0"] == 25000.0
    assert (r["time_min"], r["time_max"]) == (0.0, 3957.0)
    assert not [c for c in r["checks"] if c[0] == "fail"]
    assert any("above the bubble point" in t for _, t in r["checks"])


def test_preflight_bubble_point_above_p0_says_diagnostic_will_be_used():
    r = ui.preflight_checks(PROD, PVT, bubble_point=26000.0)
    assert any("diagnostic will be used" in t for lvl, t in r["checks"] if lvl == "info")


def test_preflight_detects_problems():
    df = pd.read_csv(DATA / "Production_History_Test.csv")
    bad_start = df.copy(); bad_start["Time_day"] += 1
    r = ui.preflight_checks(bad_start.to_csv(index=False).encode(), PVT)
    assert any(l == "fail" and "Time_day = 0" in t for l, t in r["checks"])

    dec = df.copy(); dec.loc[50, "Cumulative_Oil_m3"] = 0.0
    r = ui.preflight_checks(dec.to_csv(index=False).encode(), PVT)
    assert any(l == "fail" and "decreases" in t for l, t in r["checks"])

    dup = pd.concat([df, df.iloc[[5]]])
    r = ui.preflight_checks(dup.to_csv(index=False).encode(), PVT)
    assert any(l == "fail" and "strictly increasing" in t for l, t in r["checks"])

    garbage = df.copy(); garbage["Reservoir_Pressure_kPa"] = garbage["Reservoir_Pressure_kPa"].astype(object)
    garbage.loc[3, "Reservoir_Pressure_kPa"] = "abc"
    r = ui.preflight_checks(garbage.to_csv(index=False).encode(), PVT)
    assert any(l == "fail" and "non-numeric" in t for l, t in r["checks"])

    neg = df.copy(); neg.loc[10, "Reservoir_Pressure_kPa"] = -5.0
    r = ui.preflight_checks(neg.to_csv(index=False).encode(), PVT)
    assert any(l == "fail" and "negative" in t for l, t in r["checks"])

    r = ui.preflight_checks(df.drop(columns=["Time_day"]).to_csv(index=False).encode(), PVT)
    assert any(l == "fail" and "Time_day" in t for l, t in r["checks"])

    r = ui.preflight_checks(b"", PVT)
    assert any(l == "fail" and "could not be read" in t for l, t in r["checks"])


def test_preflight_pvt_checks():
    narrow = pd.read_csv(DATA / "PVT_Test.csv").query("Pressure_kPa >= 20000")
    r = ui.preflight_checks(PROD, narrow.to_csv(index=False).encode())
    assert any(l == "fail" and "does not cover" in t for l, t in r["checks"])

    r = ui.preflight_checks(PROD, PVT, volatile_oil=True)
    assert any(l == "fail" and "Rv_sm3_sm3" in t for l, t in r["checks"])

    r = ui.preflight_checks(None, PVT)
    assert r["records"] is None and r["checks"][0][0] == "ok"


def test_html_is_escaped_and_blockquote_guard():
    assert "<script>" not in ui.card_html("t", "<script>x</script>", "d<b>")
    df = pd.DataFrame({"Ωp": ["> 1", "< 1"]})
    assert ui.markdown_safe_table(df)["Ωp"].tolist() == ["\\> 1", "< 1"]
    assert "Partly consistent" in ui.verdict_chip_html("partial")
