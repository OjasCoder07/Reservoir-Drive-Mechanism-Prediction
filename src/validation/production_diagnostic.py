"""Production-trend diagnostic for cases the Jamalbayli method cannot handle.

The Jamalbayli indices assume no initial free gas and an initial pressure above
the bubble point. When those assumptions fail, this module still diagnoses the
likely drive mechanism from the same production history and PVT table, using
classical material-balance reasoning:

* Producing GOR (from cumulative increments) compared with Rs(p):
  free gas produced from the start is the gas-cap signature.
* The share of reservoir voidage that oil and rock expansion cannot explain
  (the "external support" share = gas-cap expansion + aquifer influx).
* Pressure behaviour relative to the bubble point and to recovery.

It is a HEURISTIC diagnostic, not a physics-validated index. The thresholds
below are uncalibrated defaults checked only on synthetic material-balance
cases; calibrate them on labelled field/simulation cases before relying on it.

Known limit: gas-cap expansion and aquifer influx both appear as "external
support". They can only be separated if the gas-cap size ratio m is supplied,
and even then the split is sensitive to the accuracy of m.
"""

import numpy as np
import pandas as pd

from src.validation import jamalbayli as jb

# ---------------------------------------------------------------------------
# Result labels
# ---------------------------------------------------------------------------
WATER = "Water Drive"
GAS_CAP = "Gas Cap Drive"
SOLUTION_GAS = "Solution Gas Drive"
COMBINATION = "Combination Drive"
GAS_CAP_OR_COMBINATION = "Gas Cap or Combination Drive"
INCONCLUSIVE = "Inconclusive"

# ---------------------------------------------------------------------------
# Uncalibrated thresholds (named so they are easy to find and tune)
# ---------------------------------------------------------------------------
GOR_EXCESS_TOLERANCE = jb.INITIAL_GOR_TOLERANCE   # same 15 % rule as the Jamalbayli guard
LATE_GOR_EXCESS = 1.5        # late GOR / Rs(p) regarded as strongly elevated
EXT_LOW = 0.25               # external-support share at or below: depletion-type
EXT_HIGH = 0.60              # at or above: strong external support
WDI_COMBINATION = 0.10       # water-influx share (needs m) at or above: combination
WDI_GAS_CAP = 0.04           # at or below: gas cap alone
LATE_WINDOW_FRACTION = 0.30  # last 30 % of records used for the voidage shares
EDGE_WINDOW_FRACTION = 0.15  # first / last 15 % of intervals used for GOR windows
MIN_RECORDS = 10
MIN_RECOVERY_FRACTION = 0.005          # need >= 0.5 % of OOIP produced
OOIP_SENSITIVITY = (0.8, 1.2)
GAS_CAP_RATIO_SENSITIVITY = (0.75, 1.25)
PRESSURE_PER_PCT_RF_RAPID = 0.03       # supporting reading only
PRESSURE_PER_PCT_RF_STRONG = 0.01      # supporting reading only


class DiagnosticError(ValueError):
    """Raised when the data cannot support any diagnostic (never fabricated)."""


def _interp(pvt, pressure, column):
    return pvt.interpolate(np.atleast_1d(np.asarray(pressure, dtype=float)), column)


def _window_gor(np_cum, gp_cum, start, stop):
    d_oil = np_cum[stop] - np_cum[start]
    if d_oil <= 0:
        return np.nan
    return (gp_cum[stop] - gp_cum[start]) / d_oil


def _indicators(pressure, np_cum, gp_cum, pvt, n_oil, rock_compressibility, gas_cap_ratio):
    """All numeric indicators for one choice of OOIP (n_oil) and gas-cap ratio."""
    n = len(pressure)
    p0 = float(pressure[0])
    boi = float(_interp(pvt, p0, "Bo_rm3_sm3")[0])
    rsi = float(_interp(pvt, p0, "Rs_sm3_sm3")[0])
    bgi = float(_interp(pvt, p0, "Bg_rm3_sm3")[0])

    k = max(3, int(round(EDGE_WINDOW_FRACTION * (n - 1))))

    # early window: widen until some oil has been produced
    stop = k
    while stop < n - 1 and np_cum[stop] - np_cum[0] <= 0:
        stop += 1
    gor_early = _window_gor(np_cum, gp_cum, 0, stop)
    rs_early = float(_interp(pvt, pressure[0:stop + 1].mean(), "Rs_sm3_sm3")[0])

    late_start = n - 1 - k
    gor_late = _window_gor(np_cum, gp_cum, late_start, n - 1)
    rs_late = float(_interp(pvt, pressure[late_start:].mean(), "Rs_sm3_sm3")[0])

    x_early = gor_early / rs_early if rs_early > 0 else np.nan
    x_late = gor_late / rs_late if rs_late > 0 else np.nan

    ext, wdi = [], []
    for i in range(int(round((1 - LATE_WINDOW_FRACTION) * n)), n):
        if np_cum[i] <= 0:
            continue
        p = float(pressure[i])
        bo = float(_interp(pvt, p, "Bo_rm3_sm3")[0])
        rs = float(_interp(pvt, p, "Rs_sm3_sm3")[0])
        bg = float(_interp(pvt, p, "Bg_rm3_sm3")[0])
        voidage = np_cum[i] * bo + (gp_cum[i] - np_cum[i] * rs) * bg
        if voidage <= 0:
            continue
        oil_exp = n_oil * ((bo - boi) + (rsi - rs) * bg)
        rock_exp = n_oil * boi * rock_compressibility * (p0 - p)
        share = 1.0 - (oil_exp + rock_exp) / voidage
        ext.append(share)
        if gas_cap_ratio is not None:
            gas_cap_exp = n_oil * gas_cap_ratio * boi * (bg / bgi - 1.0)
            wdi.append(share - gas_cap_exp / voidage)

    if not ext or not np.isfinite(x_early) or not np.isfinite(x_late):
        raise DiagnosticError(
            "Not enough oil production in the first and last parts of the "
            "history to compute producing GOR and voidage shares."
        )

    recovery = float(np_cum[-1] / n_oil)
    decline = float((p0 - pressure[-1]) / p0)
    return {
        "x_early": float(x_early),
        "x_late": float(x_late),
        "gor_early": float(gor_early),
        "gor_late": float(gor_late),
        "ext": float(np.median(ext)),
        "wdi": float(np.median(wdi)) if wdi else None,
        "p0": p0,
        "p_final": float(pressure[-1]),
        "p_min": float(np.min(pressure)),
        "recovery": recovery,
        "decline": decline,
        "decline_per_pct_rf": decline / (recovery * 100.0) if recovery > 0 else np.nan,
    }


def _decide(ind, bubble_point, declared_free_gas, gas_cap_known):
    """Decision tree. Returns (label, reason, weak_indicators)."""
    ext, x_early, x_late = ind["ext"], ind["x_early"], ind["x_late"]
    gas_signature = x_early > 1.0 + GOR_EXCESS_TOLERANCE
    below_pb = ind["p_min"] < bubble_point

    def weak(name, distance, needed):
        return [name] if distance < needed else []

    weak_list = weak("early GOR", abs(x_early - (1.0 + GOR_EXCESS_TOLERANCE)), 0.10)

    if gas_signature:
        weak_list += weak("external-support share", abs(ind["ext"] - EXT_LOW), 0.12)
        if ext < EXT_LOW:
            return (
                INCONCLUSIVE,
                "Free gas is produced from the start, but oil and rock "
                "expansion alone would explain the voidage. Check the OOIP, "
                "the PVT table and Rs.",
                weak_list,
            )
        if gas_cap_known and ind["wdi"] is not None:
            wdi = ind["wdi"]
            weak_list += weak(
                "water-influx share",
                min(abs(wdi - WDI_COMBINATION), abs(wdi - WDI_GAS_CAP)), 0.05
            )
            if wdi >= WDI_COMBINATION:
                return (
                    COMBINATION,
                    "Free gas is produced from the start and, after removing "
                    "the gas-cap expansion implied by the entered m, a "
                    "significant share of voidage remains for aquifer influx.",
                    weak_list,
                )
            if wdi <= WDI_GAS_CAP:
                return (
                    GAS_CAP,
                    "Free gas is produced from the start and the entered "
                    "gas-cap size explains essentially all external support.",
                    weak_list,
                )
            return (
                GAS_CAP_OR_COMBINATION,
                "Free gas is produced from the start; the water-influx share "
                "after removing gas-cap expansion is borderline.",
                weak_list,
            )
        return (
            GAS_CAP_OR_COMBINATION,
            "Free gas is produced from the start and a large share of voidage "
            "is supplied externally. Water drive and solution-gas drive are "
            "ruled out; gas cap and combination cannot be separated without "
            "the gas-cap size ratio m.",
            weak_list,
        )

    # no early free-gas signature
    if ext <= EXT_LOW:
        weak_list += weak("external-support share", EXT_LOW - ext, 0.12)
        return (
            SOLUTION_GAS,
            "Oil and rock expansion account for almost all of the voidage and "
            "no free gas is produced early: depletion-type (solution-gas) "
            "behaviour.",
            weak_list,
        )

    if ext >= EXT_HIGH:
        weak_list += weak("external-support share", ext - EXT_HIGH, 0.12)
        if declared_free_gas:
            return (
                INCONCLUSIVE,
                "A gas cap was declared, but the producing GOR does not show "
                "it. The strong external support could be an aquifer, "
                "gas-cap expansion with low-GOR completions, or both.",
                weak_list,
            )
        if below_pb and x_late >= LATE_GOR_EXCESS:
            return (
                COMBINATION,
                "Strong external support (aquifer) together with gas "
                "liberation below the bubble point (late GOR well above Rs): "
                "water plus solution-gas drive.",
                weak_list,
            )
        return (
            WATER,
            "Most of the voidage is supplied externally while the producing "
            "GOR stays on the Rs trend (no free gas produced): aquifer "
            "(water) support.",
            weak_list,
        )

    return (
        INCONCLUSIVE,
        "Partial external support (between depletion-type and strong "
        "support). More than one mechanism is plausible, for example a "
        "partial water drive or a mixture of mechanisms.",
        weak_list,
    )


def _trend_table(production, pvt):
    p = production["Reservoir_Pressure_kPa"].to_numpy(dtype=float)
    np_cum = production["Cumulative_Oil_m3"].to_numpy(dtype=float)
    gp_cum = production["Cumulative_Gas_m3"].to_numpy(dtype=float)

    d_oil = np.diff(np_cum, prepend=np_cum[0])
    d_gas = np.diff(gp_cum, prepend=gp_cum[0])
    floor = 1e-9 * max(float(np_cum.max()), 1.0)
    gor = np.where(d_oil > floor, d_gas / np.where(d_oil > floor, d_oil, 1.0), np.nan)
    gor[0] = np.nan
    gor_smooth = pd.Series(gor).rolling(5, center=True, min_periods=1).median().to_numpy()
    rs = pvt.interpolate(p, "Rs_sm3_sm3")

    return pd.DataFrame({
        "Time_day": production["Time_day"].to_numpy(),
        "Reservoir_Pressure_kPa": p,
        "Producing_GOR_sm3_sm3": gor_smooth,
        "Rs_at_pressure_sm3_sm3": rs,
        "GOR_over_Rs": gor_smooth / np.where(rs > 0, rs, np.nan),
    })


def diagnose_production(
    production,
    pvt,
    bubble_point,
    rock_compressibility,
    initial_oil_in_place_sm3=None,
    initial_hcpv_rm3=None,
    initial_free_gas=False,
    gas_cap_ratio=None,
):
    """Diagnose the drive mechanism from production history and PVT.

    `production` must already be validated (numeric, sorted, starting at
    Time_day = 0, non-decreasing cumulatives). Nothing is extrapolated or
    invented: a pressure outside the PVT table raises ValueError.
    """
    if len(production) < MIN_RECORDS:
        raise DiagnosticError(
            f"At least {MIN_RECORDS} production records are needed for the "
            "diagnostic."
        )

    pressure = production["Reservoir_Pressure_kPa"].to_numpy(dtype=float)
    np_cum = production["Cumulative_Oil_m3"].to_numpy(dtype=float)
    gp_cum = production["Cumulative_Gas_m3"].to_numpy(dtype=float)
    p0 = float(pressure[0])

    boi = float(_interp(pvt, p0, "Bo_rm3_sm3")[0])
    if initial_oil_in_place_sm3 is not None:
        n_oil = float(initial_oil_in_place_sm3)
    elif initial_hcpv_rm3 is not None:
        n_oil = float(initial_hcpv_rm3) / boi
    else:
        raise DiagnosticError("Initial oil in place or HCPV is required.")
    if n_oil <= 0:
        raise DiagnosticError("Initial oil in place must be positive.")

    trend_df = _trend_table(production, pvt)
    gas_cap_ratio = gas_cap_ratio if (gas_cap_ratio is not None and gas_cap_ratio > 0) else None

    if np_cum[-1] / n_oil < MIN_RECOVERY_FRACTION:
        return {
            "result": INCONCLUSIVE,
            "confidence": "n/a",
            "summary": (
                "Too little oil has been produced "
                f"({100 * np_cum[-1] / n_oil:.2f}% of OOIP) to show a "
                "drive signature."
            ),
            "evidence": [],
            "notes": [],
            "trend_df": trend_df,
            "indicators": None,
            "sensitivity": {},
        }

    ind = _indicators(pressure, np_cum, gp_cum, pvt, n_oil, rock_compressibility, gas_cap_ratio)
    label, reason, weak_list = _decide(ind, bubble_point, initial_free_gas, gas_cap_ratio is not None)

    # robustness: does the answer survive errors in OOIP (and gas-cap size)?
    sensitivity = {}
    unstable = []
    for factor in OOIP_SENSITIVITY:
        try:
            alt = _indicators(pressure, np_cum, gp_cum, pvt, n_oil * factor, rock_compressibility, gas_cap_ratio)
            alt_label = _decide(alt, bubble_point, initial_free_gas, gas_cap_ratio is not None)[0]
        except DiagnosticError:
            alt_label = "not computable"
        sensitivity[f"OOIP x{factor:.2f}"] = alt_label
        if alt_label != label:
            unstable.append(f"OOIP x{factor:.2f}")
    if gas_cap_ratio is not None:
        for factor in GAS_CAP_RATIO_SENSITIVITY:
            alt = _indicators(pressure, np_cum, gp_cum, pvt, n_oil, rock_compressibility, gas_cap_ratio * factor)
            alt_label = _decide(alt, bubble_point, initial_free_gas, True)[0]
            sensitivity[f"gas-cap m x{factor:.2f}"] = alt_label
            if alt_label != label:
                unstable.append(f"gas-cap m x{factor:.2f}")

    # confidence
    if label == INCONCLUSIVE:
        confidence = "n/a"
    else:
        confidence = {0: "High", 1: "Medium"}.get(len(weak_list), "Low")
        if unstable or (initial_free_gas and label in (SOLUTION_GAS, WATER)):
            confidence = "Low"

    evidence = _evidence_table(ind, bubble_point, gas_cap_ratio, sensitivity, unstable)

    notes = [
        "This is a heuristic production-trend diagnostic, not a validated "
        "index: thresholds are uncalibrated defaults.",
        "No water-production data are used; an aquifer is inferred from how "
        "much voidage oil and rock expansion cannot explain.",
        "Only rock expansion (entered compressibility) is included with oil "
        "expansion; connate-water expansion is neglected.",
        "The external-support share depends on the OOIP you entered; the "
        "sensitivity row shows whether the answer survives a +/-20% error.",
        "Producing GOR is derived from cumulative increments "
        "(change in Gp / change in Np), not from the optional rate columns.",
    ]
    if initial_free_gas and label in (SOLUTION_GAS, WATER):
        notes.append(
            "A gas cap was declared but the data do not show gas-cap "
            "behaviour; confidence is lowered."
        )
    if unstable:
        notes.append("The result changes under: " + ", ".join(unstable) + ".")

    return {
        "result": label,
        "confidence": confidence,
        "summary": reason,
        "evidence": evidence,
        "notes": notes,
        "trend_df": trend_df,
        "indicators": ind,
        "sensitivity": sensitivity,
    }


def _evidence_table(ind, bubble_point, gas_cap_ratio, sensitivity, unstable):
    tol = GOR_EXCESS_TOLERANCE
    rows = []

    x = ind["x_early"]
    rows.append({
        "Indicator": "Initial producing GOR / Rs(p)",
        "Value": f"{x:.2f}",
        "Reading": (
            "Free gas produced from the start (gas-cap signature)"
            if x > 1 + tol else "On the Rs trend: no free gas produced early"
        ),
    })

    x = ind["x_late"]
    rows.append({
        "Indicator": "Late producing GOR / Rs(p)",
        "Value": f"{x:.2f}",
        "Reading": (
            "Strongly elevated: gas-cap gas and/or gas liberated in the reservoir"
            if x >= LATE_GOR_EXCESS else
            "Moderately elevated" if x > 1 + tol else "On the Rs trend"
        ),
    })

    e = ind["ext"]
    rows.append({
        "Indicator": "Voidage supplied externally (gas cap + aquifer)",
        "Value": f"{100 * e:.0f}%",
        "Reading": (
            "Depletion-type: oil and rock expansion explain it" if e <= EXT_LOW else
            "Significant external support (gas-cap expansion and/or aquifer)"
            if ind["x_early"] > 1 + tol else
            "Strong external support" if e >= EXT_HIGH else
            "Partial external support"
        ),
    })

    if ind["wdi"] is not None:
        rows.append({
            "Indicator": f"Aquifer share after gas cap (m = {gas_cap_ratio:g})",
            "Value": f"{100 * ind['wdi']:.0f}%",
            "Reading": (
                "Significant aquifer share" if ind["wdi"] >= WDI_COMBINATION else
                "Negligible aquifer share" if ind["wdi"] <= WDI_GAS_CAP else
                "Borderline"
            ),
        })

    d = ind["decline_per_pct_rf"]
    rows.append({
        "Indicator": "Pressure decline per 1% of OOIP produced",
        "Value": f"{100 * ind['decline']:.1f}% decline, RF {100 * ind['recovery']:.1f}% "
                 f"({100 * d:.2f}% per 1% RF)" if np.isfinite(d) else "n/a",
        "Reading": (
            "Rapid depletion" if d >= PRESSURE_PER_PCT_RF_RAPID else
            "Strong pressure maintenance" if d <= PRESSURE_PER_PCT_RF_STRONG else
            "Moderate support"
        ) if np.isfinite(d) else "n/a",
    })

    rows.append({
        "Indicator": "Pressure versus bubble point",
        "Value": f"min {ind['p_min']:,.0f} kPa vs Pb {bubble_point:,.0f} kPa",
        "Reading": (
            "Fell below Pb: gas liberated in the reservoir"
            if ind["p_min"] < bubble_point else "Stayed above Pb"
        ),
    })

    rows.append({
        "Indicator": "Robustness (OOIP +/-20%" + (", m +/-25%)" if gas_cap_ratio else ")"),
        "Value": "stable" if not unstable else "changes",
        "Reading": (
            "Same answer across the tested range" if not unstable else
            "Answer changes under: " + ", ".join(unstable)
        ),
    })
    return rows
