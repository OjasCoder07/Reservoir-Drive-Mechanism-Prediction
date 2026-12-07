from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="CMG Simulation Analysis",
    page_icon="🛢️",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cmg_production_timeseries.csv"
)

DRIVE_LABELS = {
    "water_drive": "Water Drive",
    "gas_cap_drive": "Gas Cap Drive",
    "solution_gas_drive": "Solution Gas Drive",
    "combination_drive": "Combination Drive",
}

VARIABLES = {
    "oil_rate_m3_day": {
        "title": "Oil Production Rate",
        "unit": "m³/day",
    },
    "water_cut": {
        "title": "Water Cut",
        "unit": "Fraction",
    },
    "gor_m3_m3": {
        "title": "Gas–Oil Ratio",
        "unit": "m³/m³",
    },
    "gas_rate_m3_day": {
        "title": "Gas Production Rate",
        "unit": "m³/day",
    },
}


st.markdown(
    """
    <style>
    .main {
        background-color: #0b1120;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .hero {
        padding: 1.5rem;
        border-radius: 16px;
        background: linear-gradient(
            120deg,
            #172554,
            #123047,
            #164e63
        );
        border: 1px solid #334155;
        margin-bottom: 1.5rem;
    }

    .hero h1 {
        color: #f8fafc;
        margin-bottom: 0.4rem;
    }

    .hero p {
        color: #cbd5e1;
        font-size: 1rem;
    }

    .section-label {
        color: #38bdf8;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 2px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data(path, modified_time):
    data = pd.read_csv(path, parse_dates=["date"])

    required_columns = {
        "date",
        "drive_mechanism",
        "variable",
        "value",
    }

    missing = required_columns - set(data.columns)

    if missing:
        raise ValueError(
            f"Dataset is missing columns: {sorted(missing)}"
        )

    data = data.dropna(
        subset=[
            "date",
            "drive_mechanism",
            "variable",
            "value",
        ]
    )

    return data


if not DATA_FILE.exists():
    st.error(
        f"CMG dataset not found:\n\n{DATA_FILE}"
    )
    st.stop()

try:
    df = load_data(
        str(DATA_FILE),
        DATA_FILE.stat().st_mtime,
    )
except Exception as error:
    st.error(f"Could not load CMG dataset: {error}")
    st.stop()


st.markdown(
    """
    <div class="hero">
        <div class="section-label">
            RESERVOIR ENGINEERING • SIMULATION ANALYTICS
        </div>
        <h1>CMG Simulation Intelligence</h1>
        <p>
            Compare the simulated production behaviour of four
            reservoir drive mechanisms using IMEX time-series data.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


st.sidebar.title("Analysis Controls")

available_drives = [
    drive
    for drive in DRIVE_LABELS
    if drive in df["drive_mechanism"].unique()
]

selected_drives = st.sidebar.multiselect(
    "Drive mechanisms",
    options=available_drives,
    default=available_drives,
    format_func=lambda x: DRIVE_LABELS.get(x, x),
)

if not selected_drives:
    st.warning("Select at least one drive mechanism.")
    st.stop()

filtered = df[
    df["drive_mechanism"].isin(selected_drives)
].copy()


st.markdown("### Simulation Overview")

k1, k2, k3, k4 = st.columns(4)

k1.metric(
    "Production Records",
    f"{len(filtered):,}",
)

k2.metric(
    "Drive Mechanisms",
    filtered["drive_mechanism"].nunique(),
)

k3.metric(
    "Production Variables",
    filtered["variable"].nunique(),
)

k4.metric(
    "Simulation Period",
    (
        f"{filtered['date'].min():%Y}"
        f" – {filtered['date'].max():%Y}"
    ),
)


st.markdown("---")
st.markdown("### Production Behaviour Comparison")

st.caption(
    "Each curve shows one simulated case. "
    "The x-axis uses elapsed days from that case's first observation "
    "so the mechanisms can be compared by simulation time."
)


def plot_variable(data, variable, title, unit):
    subset = data[
        data["variable"] == variable
    ].copy()

    if subset.empty:
        st.info(f"No data available for {title}.")
        return

    # Convert dates to elapsed days independently for each case.
    subset["elapsed_days"] = (
        subset["date"]
        - subset.groupby("drive_mechanism")["date"]
        .transform("min")
    ).dt.total_seconds() / 86400

    subset["Mechanism"] = subset["drive_mechanism"].map(
        DRIVE_LABELS
    )

    fig = px.line(
        subset.sort_values("date"),
        x="elapsed_days",
        y="value",
        color="Mechanism",
        title=title,
        labels={
            "elapsed_days": "Elapsed Simulation Time (days)",
            "value": unit,
            "Mechanism": "Drive Mechanism",
        },
        hover_data={
            "date": True,
            "elapsed_days": ":.1f",
            "value": ":.4g",
        },
    )

    fig.update_layout(
        height=420,
        template="plotly_dark",
        hovermode="x unified",
        legend_title_text="Drive Mechanism",
        margin=dict(l=20, r=20, t=60, b=20),
    )

    fig.update_xaxes(showgrid=True)
    fig.update_yaxes(showgrid=True)

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


plot_variable(
    filtered,
    "oil_rate_m3_day",
    "Oil Production Rate",
    "Oil Rate (m³/day)",
)

plot_variable(
    filtered,
    "water_cut",
    "Water Cut",
    "Water Cut (fraction)",
)

plot_variable(
    filtered,
    "gor_m3_m3",
    "Gas–Oil Ratio",
    "GOR (m³/m³)",
)

plot_variable(
    filtered,
    "gas_rate_m3_day",
    "Gas Production Rate",
    "Gas Rate (m³/day)",
)

st.markdown("---")
st.markdown("### Drive Mechanism Statistics")

st.caption(
    "Values are descriptive statistics across exported time steps. "
    "Means are not time-weighted averages."
)

summary = (
    filtered.groupby(["drive_mechanism", "variable"])["value"]
    .agg(["min", "max", "mean", "std"])
    .reset_index()
)

summary["drive_mechanism"] = summary[
    "drive_mechanism"
].map(DRIVE_LABELS)

summary = summary.rename(
    columns={
        "drive_mechanism": "Drive Mechanism",
        "variable": "Variable",
        "min": "Minimum",
        "max": "Maximum",
        "mean": "Mean",
        "std": "Standard Deviation",
    }
)

st.dataframe(
    summary.round(3),
    use_container_width=True,
    hide_index=True,
)

st.markdown("---")
st.markdown("### Engineering Interpretation")

st.info(
    """
    **Water Drive:** Examine water-cut evolution alongside oil rate
    and GOR to evaluate the simulated water-drive signature.

    **Gas Cap Drive:** Examine GOR and gas-rate behaviour together
    with oil-rate decline.

    **Solution Gas Drive:** Examine how GOR and gas production evolve
    as oil production changes.

    **Combination Drive:** Look for combined water-production and
    gas-production signatures.

    These are interpretation guidelines, not automatic proof of
    a drive mechanism. The results depend on model assumptions and
    the selected well and reservoir controls.
    """
)

st.warning(
    """
    **Simulation limitation:** All four cases use a fixed BHP
    constraint of 15,000 kPa. Therefore, BHP is not an independent
    indicator of natural pressure support in this comparison.

    The current comparison contains one simulated case per drive
    mechanism. It does not establish field-wide predictive accuracy.
    """
)

st.markdown("---")

st.caption(
    "Reservoir Drive Mechanism Prediction | "
    "CMG IMEX simulation analysis"
)