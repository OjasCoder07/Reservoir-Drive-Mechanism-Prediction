import streamlit as st
import pandas as pd
import joblib
import numpy as np
from pathlib import Path
import sys

try:
    import plotly.graph_objects as go
except ImportError:
    go = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from src.validation import jamalbayli as jb
from src.validation import production_diagnostic as pdg
import ui_helpers as ui


# ============================
# PAGE CONFIGURATION
# ============================

st.set_page_config(
    page_title="Reservoir Drive Mechanism Predictor",
    page_icon="🛢️",
    layout="wide"
)


st.markdown(f"<style>{ui.GLOBAL_CSS}</style>", unsafe_allow_html=True)


# ============================
# MODEL LOADING (Workflow 1 only)
# ============================

@st.cache_resource
def load_ml_artifacts():
    model = joblib.load(PROJECT_ROOT / "models" / "random_forest_model.pkl")
    label_encoder = joblib.load(PROJECT_ROOT / "models" / "label_encoder.pkl")
    return model, label_encoder


# ============================
# PRESENTATION HELPERS
# ============================

COLOR_PRIMARY = "#1d4e89"      
COLOR_SECONDARY = "#e8710a"    
COLOR_REFERENCE = "#64748b"    
COLOR_HIGHLIGHT = "#0e7490"    
COLOR_MUTED_BAR = "#bcd0dc"    
COLOR_GRID = "#e2ecf2"
COLOR_TEXT = "#0f2a3a"


def style_figure(fig):
    """Shared Plotly look: white plot area, soft grid, brand text colour."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        font=dict(color=COLOR_TEXT),
        hoverlabel=dict(bgcolor="#ffffff", font_color=COLOR_TEXT),
    )
    fig.update_xaxes(gridcolor=COLOR_GRID, linecolor=COLOR_GRID, zerolinecolor=COLOR_GRID)
    fig.update_yaxes(gridcolor=COLOR_GRID, linecolor=COLOR_GRID, zerolinecolor=COLOR_GRID)


def show_plot(fig, key):
    """Plotly chart with the current width API and a fallback for older Streamlit."""
    try:
        st.plotly_chart(fig, width="stretch", theme=None, key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, theme=None, key=key)


def wide_button(label, **kwargs):
    try:
        return st.button(label, width="stretch", **kwargs)
    except TypeError:
        return st.button(label, use_container_width=True, **kwargs)


def show_dataframe(df, hide_index=False):
    try:
        st.dataframe(df, width="stretch", hide_index=hide_index)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=hide_index)


def plotly_missing_note():
    st.caption(
        "Plotly is not installed, so basic charts are shown. Add `plotly` to "
        "requirements.txt (pip install plotly) for the full charts."
    )


def base_layout(fig, x_title, y_title, x_range=None, y_range=None, height=380):
    fig.update_layout(
        xaxis_title=x_title,
        yaxis_title=y_title,
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="x unified",
    )
    style_figure(fig)
    if x_range is not None:
        fig.update_xaxes(range=list(x_range))
    if y_range is not None:
        fig.update_yaxes(range=list(y_range))


def pressure_axis_range(values, margin_fraction=0.05):
    """y-axis limits = min/max pressure +/- ~5 % of the span."""
    values = np.asarray(values, dtype=float)
    lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    span = hi - lo
    pad = margin_fraction * (span if span > 0 else abs(hi) if hi != 0 else 1.0)
    return lo - pad, hi + pad


def render_pressure_history_chart(time_day, pressure, bubble_point=None, key="pressure_chart"):
    """Pressure history: x starts at Time_day = 0, y auto-scaled (not from zero),
    bubble point drawn when it falls inside the visible range."""
    time_day = np.asarray(time_day, dtype=float)
    pressure = np.asarray(pressure, dtype=float)
    x_range = [0.0, float(np.nanmax(time_day))]
    y_range = list(pressure_axis_range(pressure))

    if go is None:
        plotly_missing_note()
        st.line_chart(
            pd.DataFrame(
                {"Reservoir pressure (kPa)": pressure},
                index=pd.Index(time_day, name="Time (days)")
            )
        )
        return

    fig = go.Figure(
        go.Scatter(
            x=time_day,
            y=pressure,
            mode="lines",
            name="Reservoir pressure",
            line=dict(color=COLOR_PRIMARY, width=2.2),
            hovertemplate="Pressure = %{y:,.1f} kPa<extra></extra>",
        )
    )
    if bubble_point is not None and y_range[0] <= bubble_point <= y_range[1]:
        fig.add_hline(
            y=float(bubble_point),
            line_dash="dash",
            line_color=COLOR_REFERENCE,
            annotation_text="Bubble point %s kPa" % format(bubble_point, ",.0f"),
            annotation_position="top left",
        )
    base_layout(fig, "Time (days)", "Reservoir pressure (kPa)", x_range, y_range)
    show_plot(fig, key)


def render_index_chart(result_df, key="index_chart"):
    """Omega_p / Omega_m history with unity line, +/- tolerance band and the
    first Omega_p = 1 crossing."""
    t = result_df["Time_day"].to_numpy(dtype=float)
    omega_p = result_df["Omega_p_bar"].to_numpy(dtype=float)
    omega_m = result_df["Omega_m_bar"].to_numpy(dtype=float)

    if go is None:
        plotly_missing_note()
        chart = pd.DataFrame(
            {"Ωp": omega_p, "Ωm": omega_m, "Unity": 1.0},
            index=pd.Index(t, name="Time (days)")
        )
        st.line_chart(chart)
        return

    tol = jb.UNITY_TOLERANCE
    fig = go.Figure()
    fig.add_hrect(
        y0=1.0 - tol, y1=1.0 + tol,
        fillcolor="rgba(14,116,144,0.14)", line_width=0, layer="below",
    )
    fig.add_hline(y=1.0, line_dash="dash", line_color=COLOR_REFERENCE)
    fig.add_trace(go.Scatter(
        x=t, y=omega_p, mode="lines", name="Ωp",
        line=dict(color=COLOR_PRIMARY, width=2.2),
        hovertemplate="Ωp = %{y:.4f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=t, y=omega_m, mode="lines", name="Ωm",
        line=dict(color=COLOR_SECONDARY, width=2.2),
        hovertemplate="Ωm = %{y:.4f}<extra></extra>",
    ))

    crossing = find_first_unity_crossing(
        t, omega_p, result_df["Date"] if "Date" in result_df.columns else None
    )
    if crossing["found"]:
        fig.add_trace(go.Scatter(
            x=[crossing["time_day"]], y=[1.0], mode="markers",
            name="First Ωp = 1 crossing",
            marker=dict(color=COLOR_HIGHLIGHT, size=11, symbol="diamond",
                        line=dict(color="#ffffff", width=1)),
            hovertemplate="Ωp = 1 at day %{x:,.0f}<extra></extra>",
        ))
        fig.add_annotation(
            x=crossing["time_day"], y=1.0,
            text="Ωp = 1 at day %s" % format(crossing["time_day"], ",.0f"),
            showarrow=True, arrowhead=2, ax=0, ay=-45,
        )

    base_layout(fig, "Time (days)", "Index value (–)", [0.0, float(np.nanmax(t))])
    show_plot(fig, key)


def render_gor_chart(trend_df, key="gor_chart"):
    """Producing GOR (solid) vs Rs(p) (dashed); shaded where GOR > Rs."""
    t = trend_df["Time_day"].to_numpy(dtype=float)
    gor = trend_df["Producing_GOR_sm3_sm3"].to_numpy(dtype=float)
    rs = trend_df["Rs_at_pressure_sm3_sm3"].to_numpy(dtype=float)

    if go is None:
        plotly_missing_note()
        st.line_chart(
            pd.DataFrame(
                {"Producing GOR": gor, "Solution GOR Rs(p)": rs},
                index=pd.Index(t, name="Time (days)")
            )
        )
        return

    upper = np.where(np.isfinite(gor) & (gor > rs), gor, rs)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t, y=rs, mode="lines", line=dict(width=0),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=t, y=upper, mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor="rgba(232,113,10,0.20)",
        name="GOR above Rs(p)", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=t, y=rs, mode="lines", name="Solution GOR Rs(p)",
        line=dict(color=COLOR_REFERENCE, width=2, dash="dash"),
        hovertemplate="Rs(p) = %{y:,.1f} sm³/sm³<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=t, y=gor, mode="lines", name="Producing GOR",
        line=dict(color=COLOR_PRIMARY, width=2.2),
        hovertemplate="Producing GOR = %{y:,.1f} sm³/sm³<extra></extra>",
    ))
    base_layout(fig, "Time (days)", "Gas-oil ratio (sm³/sm³)", [0.0, float(np.nanmax(t))])
    show_plot(fig, key)


def render_probability_chart(classes, probabilities, predicted_label, key="ml_prob_chart"):
    """Horizontal probability bars, predicted class highlighted."""
    percent = [float(p) * 100.0 for p in probabilities]

    if go is None:
        plotly_missing_note()
        st.bar_chart(
            pd.DataFrame({"Probability (%)": percent}, index=pd.Index(classes, name="Drive Mechanism"))
        )
        return

    colors = [
        COLOR_HIGHLIGHT if str(c) == str(predicted_label) else COLOR_MUTED_BAR
        for c in classes
    ]
    fig = go.Figure(go.Bar(
        x=percent,
        y=[str(c) for c in classes],
        orientation="h",
        marker_color=colors,
        text=["%.1f%%" % p for p in percent],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        xaxis_title="Probability (%)",
        yaxis_title=None,
        height=60 + 55 * len(classes),
        margin=dict(l=10, r=40, t=10, b=10),
        showlegend=False,
    )
    style_figure(fig)
    fig.update_xaxes(range=[0, 110])
    fig.update_yaxes(autorange="reversed")
    show_plot(fig, key)


def find_first_unity_crossing(time_day, omega_p, dates=None):
    """First meaningful crossing of Omega_p through 1.0.

    The initial record (Omega_p = 1 by construction) is skipped; the starting
    side is the side of unity on which the first later record falls. Linear
    interpolation between the two surrounding records gives the crossing time
    (and date, if available). Omega_p values themselves are never modified.
    """
    t = np.asarray(time_day, dtype=float)
    d = np.asarray(omega_p, dtype=float) - 1.0

    prev_idx, prev_sign = None, 0
    for i in range(1, len(t)):
        if not np.isfinite(d[i]):
            continue
        sign = int(np.sign(d[i]))
        if sign == 0:
            continue
        if prev_sign == 0:
            prev_idx, prev_sign = i, sign
            continue
        if sign != prev_sign:
            frac = d[prev_idx] / (d[prev_idx] - d[i])
            result = {
                "found": True,
                "time_day": float(t[prev_idx] + frac * (t[i] - t[prev_idx])),
                "date": None,
                "direction": "above 1.0 to below 1.0" if prev_sign > 0 else "below 1.0 to above 1.0",
                "side": prev_sign,
            }
            if dates is not None:
                parsed = pd.to_datetime(pd.Series(dates), errors="coerce")
                d0, d1 = parsed.iloc[prev_idx], parsed.iloc[i]
                if pd.notna(d0) and pd.notna(d1):
                    result["date"] = d0 + (d1 - d0) * frac
            return result
        prev_idx = i

    return {"found": False, "time_day": None, "date": None, "direction": None, "side": prev_sign}


def render_crossing_info(result_df):
    crossing = find_first_unity_crossing(
        result_df["Time_day"].to_numpy(),
        result_df["Omega_p_bar"].to_numpy(),
        result_df["Date"] if "Date" in result_df.columns else None
    )

    if crossing["found"]:
        text = (
            f"**Ωp crosses 1.0** (from {crossing['direction']}) at "
            f"approximately **Time_day = {crossing['time_day']:,.0f}**"
        )
        if crossing["date"] is not None:
            text += f" (approximate date: {crossing['date'].strftime('%Y-%m-%d')})"
        st.write(text + ".")
    elif crossing["side"] > 0:
        st.write(
            "**Ωp does not cross 1.0** during the production history; "
            "it stays above 1.0 after the initial record."
        )
    elif crossing["side"] < 0:
        st.write(
            "**Ωp does not cross 1.0** during the production history; "
            "it stays below 1.0 after the initial record."
        )
    else:
        st.write(
            "**Ωp does not cross 1.0** during the production history "
            "(no record differs from unity after the initial record)."
        )


def render_classification_criteria():
    st.table(
        pd.DataFrame(
            {
                "Ωp": ["\\> 1", "\\> 1", "< 1"],
                "Ωm": ["= 1", "< 1", "< 1"],
                "Classification": [
                    "Depletion",
                    "Partial waterdrive",
                    "Active waterdrive",
                ],
            }
        )
    )

    st.markdown(
        f"""
- The implementation uses a **±{jb.UNITY_TOLERANCE * 100:.0f}% tolerance around unity**
  (from {1 - jb.UNITY_TOLERANCE:.2f} to {1 + jb.UNITY_TOLERANCE:.2f}).
- A value within this tolerance is considered **potentially greater than,
  equal to, or less than unity**. If these possibilities lead to more than one
  classification, the existing **inconclusive output** is returned
  ("Inconclusive (multiple classifications possible)").
- Classification is **evaluated at each timestep** (see the `Classification`
  column in the Data tab).
- The **final reported classification** is based on the **final timestep's**
  Ωp and Ωm values.
- Earlier index values are useful for understanding reservoir behaviour and
  trends, but they **do not override** the final classification.
"""
    )


# ============================
# SHARED JAMALBAYLI ANALYSIS
# ============================

PRODUCTION_REQUIRED_COLUMNS = [
    "Time_day",
    "Reservoir_Pressure_kPa",
    "Cumulative_Oil_m3",
    "Cumulative_Gas_m3"
]

VOLUME_OIL_IN_PLACE = "Initial Oil in Place (sm³)"
VOLUME_HCPV = "Initial Hydrocarbon Pore Volume (rm³)"

FREE_GAS_NOT_APPLICABLE = (
    "Jamalbayli analysis is not applicable to this case. "
    "The current implementation assumes no initial free gas "
    "(initial oil saturation of 1 and initial pressure above the bubble point)."
)

SATURATED_NOT_APPLICABLE = (
    "Jamalbayli analysis is not applicable to this case. The initial "
    "reservoir pressure ({p0:,.1f} kPa) is not above the bubble point "
    "({pb:,.1f} kPa), so the reservoir starts saturated and the formulation "
    "(single-phase oil at the start) does not hold."
)

DIAGNOSTIC_NEEDS_FILES = (
    "Upload the production history and PVT CSV files to get a "
    "production-trend diagnostic (GOR and voidage behaviour) for this case."
)


def read_uploaded_csv(uploaded_file, description):
    try:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file)
    except Exception as exc:
        raise ValueError(
            f"The {description} file could not be read as a CSV table ({exc})."
        )


def _not_applicable_outcome(
    reason,
    production,
    pvt,
    bubble_point,
    rock_compressibility,
    volume_type,
    initial_volume,
    initial_free_gas,
    gas_cap_ratio
):
    """Jamalbayli does not apply: fall back to the production-trend diagnostic."""
    try:
        diagnostic = pdg.diagnose_production(
            production,
            pvt,
            bubble_point,
            rock_compressibility,
            initial_oil_in_place_sm3=(
                initial_volume if volume_type == VOLUME_OIL_IN_PLACE else None
            ),
            initial_hcpv_rm3=(
                initial_volume if volume_type == VOLUME_HCPV else None
            ),
            initial_free_gas=initial_free_gas,
            gas_cap_ratio=gas_cap_ratio
        )
    except pdg.DiagnosticError as exc:
        return {
            "status": "not_applicable",
            "reason": reason,
            "diagnostic": None,
            "diagnostic_note": (
                f"The production-trend diagnostic could not be completed: {exc}"
            )
        }

    return {"status": "not_applicable", "reason": reason, "diagnostic": diagnostic}


def run_jamalbayli_analysis(
    production_file,
    pvt_file,
    bubble_point,
    initial_free_gas,
    volatile_oil,
    rock_compressibility,
    volume_type,
    initial_volume,
    gas_cap_ratio=None
):
    """Run the Jamalbayli analysis with the existing validation rules.

    Returns {"status": "ok", ...}, or {"status": "not_applicable", ...} with a
    production-trend diagnostic when the Jamalbayli assumptions do not hold
    (initial free gas, initial pressure not above the bubble point, or an
    initial producing GOR inconsistent with Rs). Raises ValueError (or
    jb.MissingInputsError) for invalid input; nothing is ever fabricated.
    """
    if production_file is None or pvt_file is None:
        if initial_free_gas:
            return {
                "status": "not_applicable",
                "reason": FREE_GAS_NOT_APPLICABLE,
                "diagnostic": None,
                "diagnostic_note": DIAGNOSTIC_NEEDS_FILES
            }
        raise ValueError("Please upload both production history and PVT CSV files.")

    production = read_uploaded_csv(production_file, "production history")
    pvt_table = read_uploaded_csv(pvt_file, "PVT table")

    missing = [
        col for col in PRODUCTION_REQUIRED_COLUMNS
        if col not in production.columns
    ]

    if missing:
        raise ValueError(
            f"Production CSV is missing columns: {', '.join(missing)}"
        )

    production = production.sort_values("Time_day").reset_index(drop=True)

    numeric_columns = PRODUCTION_REQUIRED_COLUMNS

    for col in numeric_columns:
        production[col] = pd.to_numeric(production[col], errors="coerce")

    if production[numeric_columns].isna().any().any():
        raise ValueError("Production data contains missing or non-numeric values.")

    if production["Time_day"].iloc[0] != 0:
        raise ValueError("Production history must begin at Time_day = 0.")

    if production["Time_day"].duplicated().any():
        raise ValueError("Duplicate production time values found.")

    if (production["Time_day"].diff().dropna() <= 0).any():
        raise ValueError("Production time must be strictly increasing.")

    if (production["Reservoir_Pressure_kPa"] <= 0).any():
        raise ValueError("Reservoir pressure must be positive.")

    if (
        production["Cumulative_Oil_m3"].diff().dropna() < 0
    ).any() or (
        production["Cumulative_Gas_m3"].diff().dropna() < 0
    ).any():
        raise ValueError("Cumulative production values must be non-decreasing.")

    p0 = float(production["Reservoir_Pressure_kPa"].iloc[0])

    pvt = jb.PVT(pvt_table, volatile_oil=volatile_oil)

    config = {
        "initial_oil_in_place_sm3": (
            initial_volume if volume_type == VOLUME_OIL_IN_PLACE else None
        ),
        "initial_hcpv_rm3": (
            initial_volume if volume_type == VOLUME_HCPV else None
        )
    }

    initial_pv = jb.initial_pore_volume(config, pvt, p0)

    if rock_compressibility <= 0:
        raise ValueError(
            "A positive rock compressibility is required "
            "to calculate Omega_m."
        )

    not_applicable_reason = None

    if initial_free_gas:
        not_applicable_reason = FREE_GAS_NOT_APPLICABLE

    elif p0 <= bubble_point:
        not_applicable_reason = SATURATED_NOT_APPLICABLE.format(
            p0=p0, pb=bubble_point
        )

    else:
        rate_columns = ["Oil_Rate_m3_day", "Gas_Rate_m3_day"]
        if all(col in production.columns for col in rate_columns):
            guard_df = production.copy()
            for col in rate_columns:
                guard_df[col] = pd.to_numeric(guard_df[col], errors="coerce")
            try:
                jb.check_applicability(
                    guard_df,
                    {"initial_free_gas": False},
                    {"bubble_point_kPa": bubble_point},
                    pvt
                )
            except jb.ApplicabilityError as exc:
                not_applicable_reason = (
                    f"Jamalbayli analysis is not applicable: {exc}"
                )

    if not_applicable_reason is not None:
        return _not_applicable_outcome(
            not_applicable_reason,
            production,
            pvt,
            bubble_point,
            rock_compressibility,
            volume_type,
            initial_volume,
            initial_free_gas,
            gas_cap_ratio
        )

    results = jb.jamalbayli_indexes(
        pressure=production["Reservoir_Pressure_kPa"].to_numpy(),
        p0=p0,
        cum_oil=production["Cumulative_Oil_m3"].to_numpy(),
        cum_gas=production["Cumulative_Gas_m3"].to_numpy(),
        initial_pore_volume=initial_pv,
        pvt=pvt,
        rock_compressibility=rock_compressibility
    )

    result_df = production.copy()

    for key, values in results.items():
        result_df[key] = values

    result_df["Classification"] = [
        jb.classify_drive(op, om)
        for op, om in zip(
            result_df["Omega_p_bar"],
            result_df["Omega_m_bar"]
        )
    ]

    diagnostic = None
    final_class = str(result_df["Classification"].iloc[-1])
    if final_class.startswith(("Inconclusive", "Not classified")):
        try:
            diagnostic = pdg.diagnose_production(
                production,
                pvt,
                bubble_point,
                rock_compressibility,
                initial_oil_in_place_sm3=(
                    initial_volume if volume_type == VOLUME_OIL_IN_PLACE else None
                ),
                initial_hcpv_rm3=(
                    initial_volume if volume_type == VOLUME_HCPV else None
                ),
                initial_free_gas=False,
                gas_cap_ratio=gas_cap_ratio
            )
        except pdg.DiagnosticError:
            diagnostic = None

    return {
        "status": "ok",
        "result_df": result_df,
        "p0": p0,
        "diagnostic": diagnostic
    }


# ============================
# SHARED JAMALBAYLI UI
# ============================

def render_upload_preview(prefix, production_file, pvt_file):
    """Compact pre-flight panel. Reads bytes only, so the file pointers used by
    the real analysis are not consumed."""
    if production_file is None and pvt_file is None:
        return

    report = ui.preflight_checks(
        production_bytes=production_file.getvalue() if production_file is not None else None,
        pvt_bytes=pvt_file.getvalue() if pvt_file is not None else None,
        bubble_point=st.session_state.get(f"{prefix}_bubble_point"),
        volatile_oil=bool(st.session_state.get(f"{prefix}_volatile", False)),
        production_required=PRODUCTION_REQUIRED_COLUMNS,
        pvt_required=jb.PVT_REQUIRED_COLUMNS,
        pvt_volatile_required=jb.PVT_VOLATILE_COLUMNS,
    )

    icons = {"ok": "✅", "fail": "❌", "info": "ℹ️"}
    lines = []

    if report["records"] is not None:
        summary = f"**{report['records']:,} records**"
        if report["time_min"] is not None:
            summary += (
                f" · Time_day {report['time_min']:,.0f} to {report['time_max']:,.0f}"
                f" · detected initial pressure {report['p0']:,.2f} kPa"
            )
        lines.append(summary)

    lines += [f"{icons[level]} {text}" for level, text in report["checks"]]

    with st.container(border=True):
        st.markdown("**Upload check**")
        st.markdown("\n\n".join(lines))


def render_jamalbayli_inputs(prefix, free_gas_hint=None):
    """Upload widgets + metadata inputs. Returns (params, calculate_clicked).

    `prefix` keeps widget keys unique so the same form can be used in both
    workflows. Every number box starts blank: nothing carries a hidden default.
    """
    with st.expander("Production data requirements", expanded=False):
        st.markdown("""
        **Required production CSV columns:**

        - `Time_day`
        - `Reservoir_Pressure_kPa`
        - `Cumulative_Oil_m3`
        - `Cumulative_Gas_m3`

        **Optional columns:**

        - `Oil_Rate_m3_day`
        - `Gas_Rate_m3_day`
        - `Date`
        - `Drive_Mechanism`

        The data must begin at `Time_day = 0`; the first pressure is used as
        the initial reservoir pressure. The pressure column must represent
        average reservoir pressure, not bottom-hole pressure (BHP).

        **Required PVT CSV columns:** `Pressure_kPa`, `Bo_rm3_sm3`,
        `Rs_sm3_sm3`, `Bg_rm3_sm3` (plus `Rv_sm3_sm3` and
        `Evaporation_Factor` for volatile oil). The PVT table must cover the
        full production pressure range; extrapolation is refused.
        """)

    up1, up2 = st.columns(2)

    with up1:
        production_file = st.file_uploader(
            "Upload production history CSV",
            type=["csv"],
            key=f"{prefix}_production_upload"
        )

    with up2:
        pvt_file = st.file_uploader(
            "Upload PVT table CSV",
            type=["csv"],
            key=f"{prefix}_pvt_upload"
        )

    render_upload_preview(prefix, production_file, pvt_file)

    st.markdown("**Reservoir information (SI units: kPa, sm³, rm³)**")

    col1, col2 = st.columns(2)

    with col1:
        bubble_point = st.number_input(
            "Bubble Point Pressure (kPa, e.g., 15000)",
            min_value=0.1,
            value=None,
            format="%.2f",
            key=f"{prefix}_bubble_point"
        )

        initial_free_gas = st.checkbox(
            "Initial free gas is present",
            value=False,
            key=f"{prefix}_free_gas"
        )

        if free_gas_hint:
            st.caption(free_gas_hint)

        volatile_oil = st.checkbox(
            "Reservoir contains volatile oil",
            value=False,
            key=f"{prefix}_volatile"
        )

    with col2:
        rock_compressibility = st.number_input(
            "Rock Compressibility (1/kPa, e.g., 4.5e-7)",
            min_value=0.0,
            value=None,
            format="%.8e",
            key=f"{prefix}_rock_comp"
        )

        volume_type = st.selectbox(
            "Initial reservoir volume information",
            [VOLUME_OIL_IN_PLACE, VOLUME_HCPV],
            index=None,
            placeholder="Select the type of volume you have",
            key=f"{prefix}_volume_type"
        )

        initial_volume = None

        if volume_type == VOLUME_OIL_IN_PLACE:
            initial_volume = st.number_input(
                "Initial Oil in Place (sm³, e.g., 8000000)",
                min_value=0.1,
                value=None,
                format="%.2f",
                key=f"{prefix}_oip"
            )
        elif volume_type == VOLUME_HCPV:
            initial_volume = st.number_input(
                "Initial Hydrocarbon Pore Volume (rm³, e.g., 10000000)",
                min_value=0.1,
                value=None,
                format="%.2f",
                key=f"{prefix}_hcpv"
            )

    with st.expander(
        "Optional: gas-cap size ratio m (improves the production-trend "
        "diagnostic when free gas is present)",
        expanded=False
    ):
        gas_cap_ratio = st.number_input(
            "Gas-cap size ratio m (optional, e.g., 0.5; leave blank if unknown)",
            min_value=0.0,
            value=None,
            step=0.05,
            key=f"{prefix}_gas_cap_m",
            help=(
                "Initial gas-cap reservoir volume divided by initial oil-zone "
                "reservoir volume. Only used when Jamalbayli is not "
                "applicable, to separate gas-cap drive from combination "
                "drive. Leave blank if unknown."
            )
        )

    clicked = st.button(
        "Calculate Jamalbayli Indices",
        type="primary",
        key=f"{prefix}_calculate"
    )

    params = {
        "production_file": production_file,
        "pvt_file": pvt_file,
        "bubble_point": bubble_point,
        "initial_free_gas": initial_free_gas,
        "volatile_oil": volatile_oil,
        "rock_compressibility": rock_compressibility,
        "volume_type": volume_type,
        "initial_volume": initial_volume,
        "gas_cap_ratio": gas_cap_ratio if (gas_cap_ratio is not None and gas_cap_ratio > 0) else None,
    }

    return params, clicked


def missing_jamalbayli_inputs(params):
    """Names of the blank numeric inputs (nothing is ever defaulted)."""
    missing = []
    if params["bubble_point"] is None:
        missing.append("Bubble Point Pressure (kPa)")
    if params["rock_compressibility"] is None:
        missing.append("Rock Compressibility (1/kPa)")
    if params["volume_type"] is None:
        missing.append("Initial reservoir volume information")
    elif params["initial_volume"] is None:
        missing.append(params["volume_type"])
    return missing


def diagnostic_card(diag, title="Production-trend diagnostic"):
    if diag["result"] == pdg.INCONCLUSIVE or diag["confidence"] == "n/a":
        accent, badge = ui.NEUTRAL, None
    else:
        accent = ui.LEVEL_COLORS.get(diag["confidence"], ui.NEUTRAL)
        badge = (f"{diag['confidence']} confidence", accent)
    return ui.card_html(title, diag["result"], diag["summary"], accent, badge)


def render_diagnostic_intro(outcome):
    st.caption(
        "The final Jamalbayli classification is not a single class, so the "
        "drive mechanism is also diagnosed from the producing GOR, the share "
        "of voidage that oil and rock expansion cannot explain, and the "
        "pressure behaviour."
        if outcome["status"] == "ok" else
        "Because the Jamalbayli indices cannot be used here, the drive "
        "mechanism is diagnosed from the producing GOR, the share of "
        "voidage that oil and rock expansion cannot explain, and the "
        "pressure behaviour."
    )


def render_diagnostic_evidence(diag):
    if diag["evidence"]:
        st.markdown("**Evidence**")
        st.table(ui.markdown_safe_table(pd.DataFrame(diag["evidence"])))

    with st.expander("How this works, and its limits", expanded=False):
        st.markdown(
            f"""
- **Early free gas:** producing GOR (change in cumulative gas divided by
  change in cumulative oil) more than {pdg.GOR_EXCESS_TOLERANCE * 100:.0f}% above Rs(p)
  at the start means free gas is being produced (gas-cap signature).
- **External support share:** the part of reservoir voidage that oil and rock
  expansion cannot explain. At or below {pdg.EXT_LOW * 100:.0f}% is depletion-type, at or
  above {pdg.EXT_HIGH * 100:.0f}% is strong external support, in between is partial.
- **Decision:** no early free gas and low support gives *Solution Gas Drive*;
  no early free gas and strong support gives *Water Drive*; early free gas with
  significant support gives *Gas Cap or Combination Drive*; partial or
  conflicting evidence gives *Inconclusive*.
- **Gas cap versus combination** can only be separated if the gas-cap size
  ratio m is entered, and the split is sensitive to the accuracy of m.
- These thresholds are **uncalibrated defaults**. Calibrate them on labelled
  cases before relying on the result.
"""
        )
        for note in diag["notes"]:
            st.markdown(f"- {note}")


def render_jamalbayli_results(outcome, prefix):
    """Display results for an outcome produced by run_jamalbayli_analysis."""
    if outcome["status"] == "error":
        st.error(f"Unable to complete Jamalbayli analysis: {outcome['message']}")
        return

    if outcome["status"] == "missing_inputs":
        st.error(outcome["message"])
        return

    status = outcome["status"]
    diag = outcome.get("diagnostic")
    bubble_point = outcome.get("bubble_point")

    if status == "not_applicable" and diag is None:
        st.warning(outcome["reason"])
        st.info(outcome.get("diagnostic_note", DIAGNOSTIC_NEEDS_FILES))
        return

    tab_names = ["Summary", "Charts"]
    if diag is not None:
        tab_names.append("Evidence")
    tab_names.append("Data")

    tabs = dict(zip(tab_names, st.tabs(tab_names)))

    with tabs["Summary"]:
        if status == "not_applicable":
            st.warning(outcome["reason"])
        else:
            result_df = outcome["result_df"]
            p0 = outcome["p0"]
            final = result_df.iloc[-1]
            classification = str(final["Classification"])

            st.success("Jamalbayli calculations completed successfully.")

            single = not classification.startswith(("Inconclusive", "Not classified"))
            st.markdown(
                ui.card_html(
                    "Jamalbayli classification (final time step)",
                    classification,
                    f"Ωp = {final['Omega_p_bar']:.4f}, Ωm = {final['Omega_m_bar']:.4f}",
                    accent="#0f766e" if single else ui.NEUTRAL,
                ),
                unsafe_allow_html=True,
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Initial Pressure", f"{p0:,.2f} kPa")
            col2.metric("Final Ωp", f"{final['Omega_p_bar']:.4f}")
            col3.metric("Final Ωbar", f"{final['Omega_bar']:.4f}")
            col4.metric("Final Ωm_bar", f"{final['Omega_m_bar']:.4f}")

            st.markdown("**Final index values**")

            st.table(
                pd.DataFrame(
                    {
                        "Quantity": [
                            "Relative pressure (p/p0)",
                            "Ωbar",
                            "Ωp_bar",
                            "Porosity ratio",
                            "Ωm_bar",
                        ],
                        "Final value": [
                            f"{final['Relative_Pressure']:.4f}",
                            f"{final['Omega_bar']:.4f}",
                            f"{final['Omega_p_bar']:.4f}",
                            f"{final['Porosity_Ratio']:.4f}",
                            f"{final['Omega_m_bar']:.4f}",
                        ],
                    }
                )
            )

            render_crossing_info(result_df)

            with st.expander("Jamalbayli classification criteria", expanded=False):
                render_classification_criteria()

        if diag is not None:
            st.markdown("**Production-trend diagnostic**")
            render_diagnostic_intro(outcome)
            st.markdown(diagnostic_card(diag), unsafe_allow_html=True)

    with tabs["Charts"]:
        if status == "ok":
            result_df = outcome["result_df"]
            st.markdown("**Ωp and Ωm history**")
            render_index_chart(result_df, key=f"{prefix}_index_chart")

            st.markdown("**Reservoir pressure history**")
            render_pressure_history_chart(
                result_df["Time_day"].to_numpy(),
                result_df["Reservoir_Pressure_kPa"].to_numpy(),
                bubble_point=bubble_point,
                key=f"{prefix}_pressure_chart",
            )

        if diag is not None:
            st.markdown("**Producing GOR versus solution GOR Rs(p)**")
            render_gor_chart(diag["trend_df"], key=f"{prefix}_gor_chart")

            if status != "ok":
                st.markdown("**Reservoir pressure history**")
                render_pressure_history_chart(
                    diag["trend_df"]["Time_day"].to_numpy(),
                    diag["trend_df"]["Reservoir_Pressure_kPa"].to_numpy(),
                    bubble_point=bubble_point,
                    key=f"{prefix}_pressure_chart",
                )

    if diag is not None:
        with tabs["Evidence"]:
            render_diagnostic_evidence(diag)

    with tabs["Data"]:
        if status == "ok":
            st.markdown("**Detailed results**")
            show_dataframe(outcome["result_df"])

            st.download_button(
                "Download Jamalbayli Results",
                data=outcome["result_df"].to_csv(index=False).encode("utf-8"),
                file_name="jamalbayli_results.csv",
                mime="text/csv",
                key=f"{prefix}_download"
            )

        if diag is not None:
            st.markdown("**Production-trend diagnostic data**")
            show_dataframe(diag["trend_df"])

            st.download_button(
                "Download Diagnostic Data",
                data=diag["trend_df"].to_csv(index=False).encode("utf-8"),
                file_name="production_trend_diagnostic.csv",
                mime="text/csv",
                key=f"{prefix}_diagnostic_download"
            )


def jamalbayli_section(prefix, free_gas_hint=None, results_title=None, inputs_title=None):
    """Inputs + calculation + stored results for one workflow.

    The outcome is kept in st.session_state so it survives the reruns that
    Streamlit triggers when any other widget is used.
    """
    with st.container(border=True):
        if inputs_title:
            st.subheader(inputs_title)
        params, clicked = render_jamalbayli_inputs(prefix, free_gas_hint)

    state_key = f"{prefix}_jamalbayli_outcome"

    if clicked:
        missing = missing_jamalbayli_inputs(params)
        if missing:
            st.session_state[state_key] = {
                "status": "missing_inputs",
                "message": "Please fill in: " + ", ".join(missing) + "."
            }
        else:
            try:
                outcome = run_jamalbayli_analysis(**params)
                outcome["bubble_point"] = params["bubble_point"]
                st.session_state[state_key] = outcome
            except Exception as exc:
                st.session_state[state_key] = {"status": "error", "message": str(exc)}

    outcome = st.session_state.get(state_key)

    if outcome is not None:
        with st.container(border=True):
            st.subheader(results_title or "Jamalbayli Results")
            render_jamalbayli_results(outcome, prefix)

    return outcome


# ============================
# ML vs JAMALBAYLI COMPARISON (Workflow 1)
# ============================

def compare_rf_with_jamalbayli(rf_label, outcome):
    """Return (jamalbayli_text, verdict, explanation).

    verdict is one of: "agree", "disagree", "cannot_compare".
    A Random Forest prediction is never called wrong by this comparison.
    """
    if outcome is None or outcome["status"] in ("error", "missing_inputs"):
        return (
            "Not calculated",
            "cannot_compare",
            "The Jamalbayli calculation could not be completed, so the two "
            "methods cannot be compared yet. Fix the input problem reported "
            "above and recalculate."
        )

    if outcome["status"] == "not_applicable":
        return (
            "Not applicable",
            "cannot_compare",
            "The Jamalbayli method is not applicable to this case (see the "
            "explanation above), so it provides no classification to compare "
            "with the Random Forest prediction. This says nothing about the "
            "correctness of the Random Forest prediction."
        )

    classification = str(outcome["result_df"]["Classification"].iloc[-1])

    if classification.startswith("Inconclusive") or classification.startswith("Not classified"):
        return (
            classification,
            "cannot_compare",
            "The final Jamalbayli indices do not give a single classification "
            "(see the classification criteria), so the two methods cannot be "
            "directly compared. This is not evidence that the Random Forest "
            "prediction is wrong."
        )

    water = classification in ("Partial waterdrive", "Active waterdrive")
    rf = str(rf_label).strip().lower()

    if rf == "water drive":
        if water:
            extra = " (the index suggests the support is only partial)" if classification == "Partial waterdrive" else ""
            return (classification, "agree",
                    f"Both methods point to aquifer (water) support{extra}.")
        return (classification, "disagree",
                "The Random Forest predicts a Water Drive, but the Jamalbayli "
                "indices indicate depletion behaviour (no significant "
                "aquifer support) at the final time step. Check the inputs and "
                "the index trends; the methods use different information, so "
                "this is a prompt for further review, not proof that either "
                "result is wrong.")

    if rf == "solution gas drive":
        if classification == "Depletion":
            return (classification, "agree",
                    "A solution-gas drive is a depletion-type mechanism with no "
                    "external water support, which is consistent with the "
                    "Jamalbayli depletion classification.")
        return (classification, "disagree",
                "The Random Forest predicts a Solution Gas Drive (no external "
                "water support), but the Jamalbayli indices indicate water "
                "support. Review the inputs and index trends; this is not by "
                "itself proof that the Random Forest result is wrong.")

    if rf == "gas cap drive":
        return (classification, "cannot_compare",
                "The Jamalbayli method assumes no initial free gas, so it has "
                "no gas-cap class and cannot confirm or reject a gas-cap "
                "drive. If the reservoir really has a gas cap, the Jamalbayli "
                "method is not applicable to it.")

    if rf == "combination drive":
        if classification == "Partial waterdrive":
            return (classification, "cannot_compare",
                    "Partial water support is compatible with a combination "
                    "drive, but Jamalbayli alone cannot show whether other "
                    "mechanisms (for example gas expansion) also contribute, "
                    "so the results cannot be directly compared.")
        return (classification, "cannot_compare",
                "A combination drive mixes several mechanisms and has no "
                "one-to-one Jamalbayli class, so the results cannot be "
                "directly compared.")

    return (classification, "cannot_compare",
            "This Random Forest class has no one-to-one Jamalbayli "
            "equivalent, so the results cannot be directly compared.")


def compare_rf_with_diagnostic(rf_label, diag, rf_classes=None, rf_probabilities=None):
    """Return (diagnostic_text, verdict, explanation).

    verdict is one of: "agree", "partial", "disagree", "cannot_compare".
    The diagnostic is heuristic, so a disagreement is only ever a prompt to
    review the inputs, never proof that either result is wrong.
    """
    label = diag["result"]
    text = label if diag["confidence"] == "n/a" else f"{label} ({diag['confidence']} confidence)"

    if label == pdg.INCONCLUSIVE:
        return (
            text,
            "cannot_compare",
            "The production-trend diagnostic is inconclusive for this case "
            "(see the explanation above), so it cannot be compared with the "
            "Random Forest prediction. This is not evidence that the Random "
            "Forest prediction is wrong."
        )

    rf = str(rf_label).strip().lower()
    components = {"water drive", "gas cap drive", "solution gas drive"}
    diag_lower = label.lower()

    extra = ""
    if rf_classes is not None and rf_probabilities is not None:
        for name, prob in zip(rf_classes, rf_probabilities):
            if str(name).strip().lower() == diag_lower:
                extra = (
                    f" The Random Forest assigned {prob * 100:.0f}% to "
                    f"{label}."
                )
        if max(rf_probabilities) < 0.6:
            extra += (
                f" The Random Forest confidence is only "
                f"{max(rf_probabilities) * 100:.0f}%, so the production "
                "evidence deserves more weight."
            )

    if rf == diag_lower:
        return (text, "agree",
                "The Random Forest prediction and the production-trend "
                "diagnostic give the same mechanism." + extra)

    if diag_lower == pdg.GAS_CAP_OR_COMBINATION.lower():
        if rf in ("gas cap drive", "combination drive"):
            return (text, "agree",
                    "The production data show free gas and external support, "
                    "which fits both gas-cap and combination drive. The "
                    "diagnostic cannot separate these two without the "
                    "gas-cap size ratio m, so the Random Forest prediction "
                    "is consistent with it." + extra)
        return (text, "disagree",
                f"The Random Forest predicts {rf_label}, but the production "
                "data show free gas produced from the start together with "
                "external support, which points to a gas-cap-bearing "
                "reservoir. Review the inputs (OOIP, bubble point, PVT); "
                "this is a prompt for review, not proof that either result "
                "is wrong." + extra)

    if (rf == "combination drive" and label.lower() in components) or (
        label.lower() == "combination drive" and rf in components
    ):
        return (text, "partial",
                "A combination drive includes more than one mechanism, so "
                "the single mechanism on the other side is a component of it. "
                "The two results are partly consistent." + extra)

    return (text, "disagree",
            f"The Random Forest predicts {rf_label} but the production "
            f"trends point to {label}. The diagnostic is heuristic, so treat "
            "this as a prompt to review the inputs (OOIP, bubble point, free "
            "gas flag), not as proof that either result is wrong." + extra)


def render_comparison(rf_label, outcome, ml=None):
    st.subheader("Comparison: Random Forest vs Jamalbayli")

    jb_text, verdict, explanation = compare_rf_with_jamalbayli(rf_label, outcome)

    diag = outcome.get("diagnostic") if outcome else None
    diag_text = None

    if outcome and diag is not None:
        diag_text, verdict, explanation = compare_rf_with_diagnostic(
            rf_label,
            diag,
            ml["classes"] if ml else None,
            ml["probabilities"] if ml else None
        )
        explanation = (
            (
                "Jamalbayli is not applicable, so the comparison uses the "
                "production-trend diagnostic. "
                if outcome["status"] == "not_applicable" else
                "The Jamalbayli classification is not a single class, so "
                "the comparison uses the production-trend diagnostic. "
            ) + explanation
        )

    # Random Forest card
    rf_badge, rf_accent = None, ui.NEUTRAL
    if ml:
        level = ui.rf_confidence_level(max(ml["probabilities"]))
        rf_accent = ui.LEVEL_COLORS[level]
        rf_badge = (f"{level} · {max(ml['probabilities']) * 100:.0f}%", rf_accent)

    cards = [ui.card_html("Random Forest", rf_label, "", rf_accent, rf_badge)]
    cards.append(ui.card_html("Jamalbayli", jb_text, "", ui.NEUTRAL))
    if diag is not None:
        diag_accent = (
            ui.NEUTRAL if diag["confidence"] == "n/a"
            else ui.LEVEL_COLORS.get(diag["confidence"], ui.NEUTRAL)
        )
        diag_badge = (
            None if diag["confidence"] == "n/a"
            else (f"{diag['confidence']} confidence", diag_accent)
        )
        cards.append(
            ui.card_html("Production-trend diagnostic", diag["result"], "", diag_accent, diag_badge)
        )

    for column, card in zip(st.columns(len(cards)), cards):
        column.markdown(card, unsafe_allow_html=True)

    st.markdown(
        "Verdict: " + ui.verdict_chip_html(verdict),
        unsafe_allow_html=True
    )
    st.write(explanation)

    st.caption(
        "Jamalbayli classifications (Depletion, Partial waterdrive, Active "
        "waterdrive) describe how pore volume responds to pressure and "
        "aquifer support. They are not one-to-one equivalents of the four "
        "classical drive mechanisms (Water, Gas Cap, Solution Gas, "
        "Combination), so some Random Forest predictions cannot be confirmed "
        "or rejected by Jamalbayli."
    )


# ============================
# WORKFLOW 1: ML PREDICTION + OPTIONAL JAMALBAYLI VALIDATION
# ============================

def _num_key(name):
    return f"ml_{name}"


def _slider_key(name):
    return f"ml_{name}_slider"


def _on_number_change(name):
    """Number box -> slider (the number box is the source of truth)."""
    field = ui.ML_FIELD_BY_NAME[name]
    value = st.session_state.get(_num_key(name))
    if value is not None:
        st.session_state[_slider_key(name)] = ui.clamp(value, field)


def _on_slider_change(name):
    """Slider -> number box. Moving the slider 'sets' the field."""
    field = ui.ML_FIELD_BY_NAME[name]
    st.session_state[_num_key(name)] = ui.clamp(st.session_state[_slider_key(name)], field)


def _load_example(example_key):
    for field in ui.ML_FIELDS:
        value = float(ui.EXAMPLES[example_key][field["name"]])
        st.session_state[_num_key(field["name"])] = value
        st.session_state[_slider_key(field["name"])] = ui.clamp(value, field)
    st.session_state.pop("ml_autofill_msg", None)


def _clear_all():
    for field in ui.ML_FIELDS:
        st.session_state[_num_key(field["name"])] = None
        st.session_state[_slider_key(field["name"])] = ui.slider_default(field)
    st.session_state.pop("ml_autofill_msg", None)


def _autofill_oil():
    water = st.session_state.get(_num_key("water_sat"))
    gas = st.session_state.get(_num_key("gas_sat"))
    if water is None or gas is None:
        st.session_state["ml_autofill_msg"] = (
            "Set Water Saturation and Gas Saturation first."
        )
        return
    oil = round(1.0 - water - gas, 6)
    field = ui.ML_FIELD_BY_NAME["oil_sat"]
    if oil < field["min"] or oil > field["max"]:
        st.session_state["ml_autofill_msg"] = (
            f"1 - Sw - Sg = {oil:.3f} is outside the allowed range for Oil Saturation."
        )
        return
    st.session_state[_num_key("oil_sat")] = oil
    st.session_state[_slider_key("oil_sat")] = ui.clamp(oil, field)
    st.session_state.pop("ml_autofill_msg", None)


def render_ml_inputs():
    """12 slider + number-box pairs. Returns {name: value or None}."""
    st.subheader("Step 1: Enter Reservoir Parameters")
    st.caption(
        "Type a value in the box or move the slider; the two stay in sync. "
        "Nothing is pre-filled: a parameter counts as set only once you enter it."
    )

    # Explicit one-click example sets (hypothetical inputs, not training data)
    example_cols = st.columns(5)
    for column, example_key in zip(example_cols[:4], ui.EXAMPLES):
        with column:
            wide_button(
                f"Load example: {ui.EXAMPLE_LABELS[example_key]}",
                key=f"ml_example_{example_key}",
                on_click=_load_example,
                args=(example_key,),
            )
    with example_cols[4]:
        wide_button("Clear all", key="ml_clear_all", on_click=_clear_all)
    st.caption(
        "Examples are real rows from the training data, one per class. They "
        "check that the app works; they are not a test of accuracy on new "
        "reservoirs."
    )

    values = {}
    grid = st.columns(3)   # 3 groups of 4 parameters

    for index, field in enumerate(ui.ML_FIELDS):
        name = field["name"]
        st.session_state.setdefault(_slider_key(name), ui.slider_default(field))
        is_set = st.session_state.get(_num_key(name)) is not None

        with grid[index // 4]:
            st.markdown(("✓ " if is_set else "○ ") + field["label"])

            col_slider, col_number = st.columns([3, 2])

            with col_number:
                values[name] = st.number_input(
                    field["label"],
                    min_value=float(field["min"]),
                    max_value=float(field["max"]),
                    value=None,
                    step=float(field["step"]),
                    format=field["fmt"],
                    placeholder=ui.example_hint(field),
                    key=_num_key(name),
                    on_change=_on_number_change,
                    args=(name,),
                    label_visibility="collapsed",
                )

            with col_slider:
                st.slider(
                    field["label"],
                    min_value=float(field["min"]),
                    max_value=float(field["max"]),
                    step=float(field["step"]),
                    format=field["slider_fmt"],
                    key=_slider_key(name),
                    on_change=_on_slider_change,
                    args=(name,),
                    label_visibility="collapsed",
                )

    # Saturation consistency
    total, ok = ui.saturation_total(
        values["water_sat"], values["oil_sat"], values["gas_sat"]
    )
    sat_col, auto_col = st.columns([3, 1])
    with sat_col:
        if total is None:
            st.caption("Total saturation: set water, oil and gas saturation to check the sum.")
        elif ok:
            st.markdown(f":green[Total saturation {total:.2f} ✓]")
        else:
            st.warning(
                f"Total saturation {total:.3f}: water + oil + gas must equal about 1.00."
            )
    with auto_col:
        wide_button(
            "Auto-fill oil saturation = 1 − Sw − Sg",
            key="ml_autofill_oil",
            on_click=_autofill_oil,
        )

    if st.session_state.get("ml_autofill_msg"):
        st.warning(st.session_state["ml_autofill_msg"])

    return values


def run_ml_prediction(v):
    """Build the model input in the original feature order and predict."""
    model, label_encoder = load_ml_artifacts()

    input_df = pd.DataFrame({

        "Porosity": [v["porosity"]],

        "Permeability_mD": [v["permeability"]],

        "Initial_Pressure_psi": [v["pressure"]],

        "Reservoir_Temperature_C": [v["temperature"]],

        "Water_Saturation": [v["water_sat"]],

        "Gas_Saturation": [v["gas_sat"]],

        "Oil_Saturation": [v["oil_sat"]],

        "Oil_Viscosity_cP": [v["oil_viscosity"]],

        "Initial_GOR_scf_STB": [v["gor"]],

        "Oil_FVF": [v["bo"]],

        "Rock_Compressibility": [v["rock_comp"]],

        "Bubble_Point_Pressure_psi": [v["bubble_point"]]
    })

    prediction = model.predict(input_df)

    predicted_label = label_encoder.inverse_transform(prediction)[0]

    probabilities = model.predict_proba(input_df)[0]

    classes = label_encoder.inverse_transform(range(len(probabilities)))

    summary_df = pd.DataFrame({

        "Parameter": [
            "Porosity",
            "Permeability",
            "Initial Pressure",
            "Temperature",
            "Bubble Point Pressure",
            "Water Saturation",
            "Oil Saturation",
            "Gas Saturation",
            "Oil Viscosity",
            "Initial GOR",
            "Oil FVF",
            "Rock Compressibility"
        ],

        "Value": [
            f"{v['porosity']:.3f}",
            f"{v['permeability']:.1f} mD",
            f"{v['pressure']:.1f} psi",
            f"{v['temperature']:.1f} °C",
            f"{v['bubble_point']:.1f} psi",
            f"{v['water_sat']:.3f}",
            f"{v['oil_sat']:.3f}",
            f"{v['gas_sat']:.3f}",
            f"{v['oil_viscosity']:.2f} cP",
            f"{v['gor']:.1f} scf/STB",
            f"{v['bo']:.2f} rb/STB",
            f"{v['rock_comp']:.2e} psi⁻¹"
        ]
    })

    return {
        "label": predicted_label,
        "classes": list(classes),
        "probabilities": list(probabilities),
        "summary_df": summary_df,
        "gas_sat": v["gas_sat"],
        "inputs": dict(v),
    }


def render_ml_result(ml):
    st.subheader("Step 2: Random Forest Prediction")

    top = max(ml["probabilities"])
    level = ui.rf_confidence_level(top)
    colour = ui.LEVEL_COLORS[level]

    st.markdown(
        ui.card_html(
            "Predicted drive mechanism (Random Forest)",
            ml["label"],
            "",
            colour,
            (f"{level} confidence", colour),
        ),
        unsafe_allow_html=True,
    )

    st.metric("Prediction confidence", f"{top * 100:.1f}%")

    render_probability_chart(ml["classes"], ml["probabilities"], ml["label"])

    with st.expander("Probability table and input summary", expanded=False):
        prob_df = pd.DataFrame({
            "Drive Mechanism": ml["classes"],
            "Probability (%)": [round(p * 100, 2) for p in ml["probabilities"]]
        })
        show_dataframe(prob_df, hide_index=True)
        show_dataframe(ml["summary_df"], hide_index=True)


def render_workflow_1():
    st.header("Workflow 1: ML Prediction + Optional Jamalbayli Validation")

    st.write(
        "Predict the dominant reservoir drive mechanism using a Random Forest "
        "model, then optionally validate the prediction with the "
        "physics-based Jamalbayli method."
    )

    with st.container(border=True):
        values = render_ml_inputs()

        missing = [
            field["short"] for field in ui.ML_FIELDS
            if values[field["name"]] is None
        ]
        n_set = len(ui.ML_FIELDS) - len(missing)

        st.progress(n_set / len(ui.ML_FIELDS))
        st.caption(f"{n_set} / {len(ui.ML_FIELDS)} parameters set")

        predict_clicked = st.button(
            "🔍 Predict Drive Mechanism",
            key="ml_predict",
            type="primary",
            disabled=bool(missing),
        )

        if predict_clicked:

            if missing:
                st.session_state.pop("ml_result", None)
                st.error(
                    "Please fill in all reservoir parameters before predicting. "
                    f"Missing: {', '.join(missing)}."
                )

            else:
                total_sat = values["water_sat"] + values["oil_sat"] + values["gas_sat"]

                if abs(total_sat - 1.0) > 0.01:

                    st.session_state.pop("ml_result", None)

                    st.error(
                        f"Water Saturation + Oil Saturation + Gas Saturation "
                        f"must equal approximately 1.00. "
                        f"Current total = {total_sat:.3f}"
                    )

                else:
                    try:
                        st.session_state["ml_result"] = run_ml_prediction(values)
                    except Exception as exc:
                        st.session_state.pop("ml_result", None)
                        st.error(
                            f"Unable to run the Random Forest prediction: {exc}"
                        )

    ml = st.session_state.get("ml_result")

    if ml is None:
        return

    with st.container(border=True):
        if ml.get("inputs") != values:
            st.info(
                "The inputs above have changed since this prediction was made. "
                "Click 'Predict Drive Mechanism' to update it."
            )

        render_ml_result(ml)

    with st.container(border=True):
        st.subheader("Step 3: Jamalbayli Validation")

        choice = st.radio(
            "Do you have production history data to validate this prediction "
            "using the Jamalbayli method?",
            ["Yes, I have production data.", "No, skip validation."],
            index=None,
            key="w1_has_production"
        )

        if choice == "No, skip validation.":
            st.success(
                "Workflow complete. The Random Forest prediction above is your "
                "result; no further inputs are needed. You can still validate it "
                "later by choosing 'Yes' above."
            )

    if choice != "Yes, I have production data.":
        return

    hint = None
    if ml["gas_sat"] > 0:
        hint = (
            f"Your ML input has Gas_Saturation = {ml['gas_sat']:.3f}. A "
            "non-zero initial gas saturation indicates free gas: tick this "
            "box if the reservoir starts with free gas or a gas cap."
        )

    outcome = jamalbayli_section(
        "w1",
        free_gas_hint=hint,
        inputs_title="Step 4: Jamalbayli Validation Inputs",
        results_title="Step 5: Jamalbayli Results"
    )

    if outcome is not None:
        with st.container(border=True):
            render_comparison(ml["label"], outcome, ml)


# ============================
# WORKFLOW 2: STANDALONE JAMALBAYLI CALCULATOR
# ============================

def render_workflow_2():
    st.header("Workflow 2: Standalone Jamalbayli Calculator")

    st.write(
        "Calculate the Jamalbayli indices directly from production history "
        "and PVT data. No machine-learning inputs are needed."
    )

    jamalbayli_section("w2", inputs_title="Inputs")


# ============================
# MAIN
# ============================

st.markdown(
    ui.header_banner_html(
        "🛢️ Reservoir Drive Mechanism Prediction",
        "Random Forest prediction with physics-based Jamalbayli validation",
    ),
    unsafe_allow_html=True,
)

tab_ml, tab_jb = st.tabs([
    "Workflow 1: ML Prediction + Validation",
    "Workflow 2: Standalone Jamalbayli Calculator"
])

with tab_ml:
    render_workflow_1()

with tab_jb:
    render_workflow_2()