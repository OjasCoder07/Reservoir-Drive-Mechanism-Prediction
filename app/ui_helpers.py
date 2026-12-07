"""Streamlit-free helpers for the Reservoir Drive Mechanism app UI.

Nothing in here does any reservoir-engineering calculation. It holds the
presentation data (field specs, example sets), the upload pre-flight checks
and small HTML builders, so they can be unit-tested without Streamlit.
"""
import html
import io
import re

import pandas as pd

LEVEL_COLORS = {
    "High": "#15803d",
    "Medium": "#b45309",
    "Low": "#b91c1c",
    "n/a": "#6b7280",
}
NEUTRAL = "#1d4e89"

PRIMARY = "#0e7490"      
DEEP = "#0b3c5d"         
LIGHT_BORDER = "#b6d3e2"

VERDICTS = {
    "agree": ("Agree", "#15803d"),
    "partial": ("Partly consistent", "#0e7490"),
    "disagree": ("Disagree", "#b45309"),
    "cannot_compare": ("Cannot be directly compared", "#64748b"),
}
ML_FIELDS = [
    dict(name="porosity", short="Porosity",
         label="Porosity (fraction, e.g., 0.22)",
         min=0.05, max=0.35, step=0.005, fmt="%.5g", slider_fmt="%.3f"),
    dict(name="permeability", short="Permeability (mD)",
         label="Permeability (mD, e.g., 300)",
         min=10.0, max=5000.0, step=10.0, fmt="%.5g", slider_fmt="%.0f"),
    dict(name="pressure", short="Initial Pressure (psi)",
         label="Initial Pressure (psi, e.g., 3626)",
         min=2000.0, max=7000.0, step=10.0, fmt="%.5g", slider_fmt="%.0f"),
    dict(name="temperature", short="Reservoir Temperature (°C)",
         label="Reservoir Temperature (°C, e.g., 100)",
         min=50.0, max=180.0, step=1.0, fmt="%.5g", slider_fmt="%.0f"),
    dict(name="bubble_point", short="Bubble Point Pressure (psi)",
         label="Bubble Point Pressure (psi, e.g., 2176)",
         min=1500.0, max=6000.0, step=10.0, fmt="%.5g", slider_fmt="%.0f"),
    dict(name="water_sat", short="Water Saturation",
         label="Water Saturation (fraction, e.g., 0.25)",
         min=0.10, max=0.60, step=0.01, fmt="%.5g", slider_fmt="%.2f"),
    dict(name="gas_sat", short="Gas Saturation",
         label="Gas Saturation (fraction, e.g., 0.00)",
         min=0.00, max=0.40, step=0.01, fmt="%.5g", slider_fmt="%.2f"),
    dict(name="oil_sat", short="Oil Saturation",
         label="Oil Saturation (fraction, e.g., 0.75)",
         min=0.00, max=1.00, step=0.01, fmt="%.5g", slider_fmt="%.2f"),
    dict(name="oil_viscosity", short="Oil Viscosity (cP)",
         label="Oil Viscosity (cP, e.g., 2.0)",
         min=0.5, max=20.0, step=0.1, fmt="%.5g", slider_fmt="%.1f"),
    dict(name="gor", short="Initial GOR (scf/STB)",
         label="Initial GOR (scf/STB, e.g., 618)",
         min=100.0, max=2000.0, step=10.0, fmt="%.5g", slider_fmt="%.0f"),
    dict(name="bo", short="Oil Formation Volume Factor (rb/STB)",
         label="Oil Formation Volume Factor (rb/STB, e.g., 1.32)",
         min=1.0, max=2.0, step=0.01, fmt="%.5g", slider_fmt="%.2f"),
    dict(name="rock_comp", short="Rock Compressibility (psi⁻¹)",
         label="Rock Compressibility (psi⁻¹, e.g., 3.1e-6)",
         min=1e-6, max=2e-5, step=1e-7, fmt="%.3e", slider_fmt="%.1e"),
]

ML_FIELD_BY_NAME = {f["name"]: f for f in ML_FIELDS}

EXAMPLES = {
    "water": {'porosity': 0.2654, 'permeability': 4937.0, 'pressure': 6773.0, 'temperature': 172.3, 'water_sat': 0.553, 'gas_sat': 0.02075, 'oil_sat': 0.4262, 'oil_viscosity': 8.937, 'gor': 102.2, 'bo': 1.261, 'rock_comp': 4.619e-06, 'bubble_point': 5141.0},
    "solution_gas": {'porosity': 0.2631, 'permeability': 12.16, 'pressure': 3012.0, 'temperature': 62.47, 'water_sat': 0.183, 'gas_sat': 0.05756, 'oil_sat': 0.7595, 'oil_viscosity': 3.417, 'gor': 335.7, 'bo': 1.137, 'rock_comp': 1.497e-05, 'bubble_point': 4101.0},
    "gas_cap": {'porosity': 0.146, 'permeability': 617.0, 'pressure': 4453.0, 'temperature': 110.3, 'water_sat': 0.1426, 'gas_sat': 0.396, 'oil_sat': 0.4615, 'oil_viscosity': 5.396, 'gor': 1571.0, 'bo': 1.336, 'rock_comp': 5.969e-06, 'bubble_point': 2398.0},
    "combination": {'porosity': 0.266, 'permeability': 2276.0, 'pressure': 2751.0, 'temperature': 61.41, 'water_sat': 0.5661, 'gas_sat': 0.3467, 'oil_sat': 0.08722, 'oil_viscosity': 11.9, 'gor': 1799.0, 'bo': 1.9, 'rock_comp': 1.4e-05, 'bubble_point': 4916.0},
}

EXAMPLE_LABELS = {
    "water": "Water",
    "solution_gas": "Solution Gas",
    "gas_cap": "Gas Cap",
    "combination": "Combination",
}


def slider_default(field):
    """Mid-range slider position, snapped to the step grid."""
    lo, hi, step = field["min"], field["max"], field["step"]
    mid = lo + round(((hi - lo) / 2.0) / step) * step
    return float(round(mid, 10))


def example_hint(field):
    """'e.g., 0.22' taken from the field label (used as the input placeholder)."""
    match = re.search(r"e\.g\.,\s*([^)]*)\)", field["label"])
    return "e.g., " + match.group(1) if match else ""


def clamp(value, field):
    return float(round(min(max(value, field["min"]), field["max"]), 10))


def rf_confidence_level(probability):
    """Random Forest badge: High >= 70 %, Medium 50-70 %, Low < 50 %."""
    if probability >= 0.70:
        return "High"
    if probability >= 0.50:
        return "Medium"
    return "Low"


def saturation_total(water, oil, gas, tolerance=0.01):
    """Return (total, ok). total is None until all three are set."""
    if water is None or oil is None or gas is None:
        return None, False
    total = water + oil + gas
    return total, abs(total - 1.0) <= tolerance


# ---------------------------------------------------------------------------
# HTML builders (all dynamic text is escaped)
# ---------------------------------------------------------------------------
def hex_to_rgba(hex_colour, alpha):
    """'#0e7490', 0.1 -> 'rgba(14,116,144,0.1)'."""
    h = str(hex_colour).lstrip("#")
    if len(h) != 6:
        raise ValueError("expected a 6-digit hex colour, got %r" % hex_colour)
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "rgba(%d,%d,%d,%s)" % (r, g, b, alpha)


GLOBAL_CSS = """
.block-container { padding-top: 3.2rem; }
button[data-baseweb="tab"] { font-weight: 600; font-size: 1rem; }
button[data-baseweb="tab"][aria-selected="true"] { color: #0e7490; }
div[data-baseweb="tab-highlight"] { background-color: #0e7490; height: 3px; }
div[data-testid="stHeading"] h2 {
    color: #0b3c5d; border-bottom: 2px solid #b6d3e2; padding-bottom: 0.3rem;
}
div[data-testid="stHeading"] h3 {
    color: #0b3c5d; border-left: 5px solid #0e7490; padding: 0.1rem 0 0.1rem 0.6rem;
    line-height: 1.3;
}
div[data-testid="stMetric"] {
    background: rgba(14,116,144,0.08); border-left: 4px solid #0e7490;
    padding: 0.5rem 0.8rem; border-radius: 8px;
}
div[data-testid="stExpander"] summary { font-weight: 600; color: #0b3c5d; }
section[data-testid="stFileUploaderDropzone"] {
    border: 1.5px dashed #0e7490; background: rgba(14,116,144,0.06);
}
div[data-testid="stAlert"] { border-radius: 10px; }
"""


def header_banner_html(title, subtitle=""):
    """Gradient page banner (all text escaped)."""
    sub = (
        '<div style="font-size:0.95rem;opacity:0.9;margin-top:0.2rem;">%s</div>'
        % html.escape(str(subtitle)) if subtitle else ""
    )
    return (
        '<div style="background:linear-gradient(90deg,#0b3c5d 0%%,#0e7490 100%%);'
        'color:#ffffff;padding:1.1rem 1.4rem;border-radius:14px;margin-bottom:1rem;'
        'box-shadow:0 2px 6px rgba(11,60,93,0.25);">'
        '<div style="font-size:1.7rem;font-weight:700;line-height:1.2;">%s</div>%s</div>'
        % (html.escape(str(title)), sub)
    )


def badge_html(text, colour):
    return (
        '<span style="display:inline-block;padding:0.05rem 0.55rem;'
        'border-radius:999px;font-size:0.75rem;font-weight:600;color:#ffffff;'
        'background:%s;margin-left:0.5rem;vertical-align:middle;">%s</span>'
        % (colour, html.escape(str(text)))
    )


def card_html(title, headline, detail="", accent=NEUTRAL, badge=None):
    """badge = (text, colour) or None."""
    badge_part = badge_html(badge[0], badge[1]) if badge else ""
    detail_part = (
        '<div style="font-size:0.85rem;opacity:0.85;margin-top:0.25rem;">%s</div>'
        % html.escape(str(detail))
        if detail else ""
    )
    return (
        '<div style="background:%s;border:1px solid %s;'
        'border-left:6px solid %s;padding:0.7rem 0.9rem;border-radius:8px;'
        'margin-bottom:0.5rem;">'
        '<div style="font-size:0.78rem;opacity:0.75;">%s</div>'
        '<div style="font-size:1.2rem;font-weight:600;">%s%s</div>'
        '%s</div>'
        % (hex_to_rgba(accent, 0.09), hex_to_rgba(accent, 0.28), accent,
           html.escape(str(title)), html.escape(str(headline)),
           badge_part, detail_part)
    )


def verdict_chip_html(verdict):
    text, colour = VERDICTS.get(verdict, VERDICTS["cannot_compare"])
    return (
        '<span style="display:inline-block;padding:0.2rem 0.8rem;'
        'border-radius:999px;font-weight:600;color:#ffffff;background:%s;">%s</span>'
        % (colour, html.escape(text))
    )


def markdown_safe_table(df):
    """st.table renders cells as Markdown: a cell starting with '>' becomes a
    blockquote and the '>' vanishes. Escape it."""
    safe = df.copy()
    for col in safe.columns:
        if pd.api.types.is_object_dtype(safe[col]) or pd.api.types.is_string_dtype(safe[col]):
            safe[col] = safe[col].map(
                lambda v: "\\" + v if isinstance(v, str) and v.lstrip().startswith(">") else v
            )
    return safe

def preflight_checks(
    production_bytes=None,
    pvt_bytes=None,
    bubble_point=None,
    volatile_oil=False,
    production_required=None,
    pvt_required=None,
    pvt_volatile_required=None,
):
    """Return {"records","time_min","time_max","p0","checks"}.

    checks is a list of (level, text), level in {"ok", "fail", "info"}.
    """
    production_required = production_required or [
        "Time_day", "Reservoir_Pressure_kPa", "Cumulative_Oil_m3", "Cumulative_Gas_m3"
    ]
    pvt_required = pvt_required or [
        "Pressure_kPa", "Bo_rm3_sm3", "Rs_sm3_sm3", "Bg_rm3_sm3"
    ]
    pvt_volatile_required = pvt_volatile_required or ["Rv_sm3_sm3", "Evaporation_Factor"]

    out = {"records": None, "time_min": None, "time_max": None, "p0": None,
           "p_min": None, "p_max": None, "checks": []}
    checks = out["checks"]

    def add(level, text):
        checks.append((level, text))

    prod = None
    if production_bytes is not None:
        try:
            raw = pd.read_csv(io.BytesIO(production_bytes))
        except Exception as exc:
            add("fail", "Production file could not be read as a CSV table (%s)." % exc)
            raw = None

        if raw is not None:
            out["records"] = int(len(raw))
            missing = [c for c in production_required if c not in raw.columns]
            if missing:
                add("fail", "Production file is missing required columns: %s."
                    % ", ".join(missing))
            else:
                add("ok", "Required production columns are present.")
                num = raw[production_required].apply(pd.to_numeric, errors="coerce")
                bad_rows = int(num.isna().any(axis=1).sum())
                if len(num) == 0:
                    add("fail", "Production file contains no records.")
                elif bad_rows:
                    add("fail", "%d row(s) contain missing or non-numeric values." % bad_rows)
                else:
                    add("ok", "No missing or non-numeric values.")
                    prod = num.sort_values("Time_day").reset_index(drop=True)

    if prod is not None:
        t = prod["Time_day"]
        p = prod["Reservoir_Pressure_kPa"]
        out["time_min"], out["time_max"] = float(t.iloc[0]), float(t.iloc[-1])
        out["p0"] = float(p.iloc[0])
        out["p_min"], out["p_max"] = float(p.min()), float(p.max())

        add("ok" if t.iloc[0] == 0 else "fail",
            "Starts at Time_day = 0." if t.iloc[0] == 0
            else "History does not start at Time_day = 0 (first value %g)." % t.iloc[0])
        increasing = bool((t.diff().dropna() > 0).all())
        add("ok" if increasing else "fail",
            "Time is strictly increasing." if increasing
            else "Time is not strictly increasing (duplicates or reversals).")
        mono = bool((prod["Cumulative_Oil_m3"].diff().dropna() >= 0).all()
                    and (prod["Cumulative_Gas_m3"].diff().dropna() >= 0).all())
        add("ok" if mono else "fail",
            "Cumulative oil and gas are non-decreasing." if mono
            else "Cumulative oil or gas decreases somewhere.")
        positive = bool((p > 0).all())
        add("ok" if positive else "fail",
            "Reservoir pressure is positive." if positive
            else "Reservoir pressure has zero or negative values.")

    pvt_pressures = None
    if pvt_bytes is not None:
        try:
            pvt = pd.read_csv(io.BytesIO(pvt_bytes))
        except Exception as exc:
            add("fail", "PVT file could not be read as a CSV table (%s)." % exc)
            pvt = None
        if pvt is not None:
            required = list(pvt_required) + (list(pvt_volatile_required) if volatile_oil else [])
            missing = [c for c in required if c not in pvt.columns]
            if missing:
                add("fail", "PVT file is missing required columns: %s." % ", ".join(missing))
            else:
                add("ok", "PVT file has the required columns.")
                pvt_pressures = pd.to_numeric(pvt["Pressure_kPa"], errors="coerce").dropna()
                if pvt_pressures.empty:
                    add("fail", "PVT pressure column has no numeric values.")
                    pvt_pressures = None

    if prod is not None and pvt_pressures is not None:
        lo, hi = float(pvt_pressures.min()), float(pvt_pressures.max())
        if lo <= out["p_min"] and out["p_max"] <= hi:
            add("ok", "PVT range %s-%s kPa covers the production pressures %s-%s kPa."
                % (format(lo, ",.0f"), format(hi, ",.0f"),
                   format(out["p_min"], ",.0f"), format(out["p_max"], ",.0f")))
        else:
            add("fail", "PVT range %s-%s kPa does not cover the production pressures "
                "%s-%s kPa (extrapolation is refused)."
                % (format(lo, ",.0f"), format(hi, ",.0f"),
                   format(out["p_min"], ",.0f"), format(out["p_max"], ",.0f")))

    if out["p0"] is not None and bubble_point is not None:
        if out["p0"] > bubble_point:
            add("info", "Initial pressure %s kPa is above the bubble point %s kPa."
                % (format(out["p0"], ",.1f"), format(bubble_point, ",.1f")))
        else:
            add("info", "Initial pressure %s kPa is not above the bubble point %s kPa: "
                "Jamalbayli will not apply, the production-trend diagnostic will be used."
                % (format(out["p0"], ",.1f"), format(bubble_point, ",.1f")))

    return out