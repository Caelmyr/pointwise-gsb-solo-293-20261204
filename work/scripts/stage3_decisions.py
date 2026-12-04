#!/usr/bin/env python3 -I
"""J17 decision stage 3: arm feasibility, thin acceptance, deep dB trend."""
import itertools
import json
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np

# Physical depths from the independent ruler (weighted centroids, floor 2000).
PHYS = {
    "T1": 0.134002, "T2": 0.538002,
    "D1": 1.267003, "D2": 1.450998, "D3": 1.618999,
}
DEPTH_ERR = 0.004
PROTECT = (0.190, 0.640)
FIT_SUPPORT = (0.176, 0.662)          # certified fit-mirror band from engine
R_LIMITS = (-0.12, 1.36)
R_TICK = 0.01
SETTLE = 0.008
POWER_BUDGET = 0.020
THIN_FLOOR = 0.32
GROUP_WINDOWS = {  # recorded optical-delay windows for the two replayable sets
    "T1": (0.199, 0.229), "T2": (0.603, 0.633),
    "D1": (0.192, 0.222), "D2": (0.376, 0.406), "D3": (0.544, 0.574),
}
RECORDED_R = {"thin": -0.08, "deep": 1.06}

# engine-measured calibrated linear returns (stage1)
RETURN = {
    "T1": 0.6829409881643432, "T2": 0.3688736420123120,
    "D1": 0.7427082923244369, "D2": 0.3815562691146519,
    "D3": 0.14458995065113422,
}
LOSS_DB = {
    "T1": 1.656168213870183, "T2": 4.331223763198933,
    "D1": 1.291817271674229, "D2": 4.184414064273582, "D3": 8.398618905022277,
}


def arm_feasible(group, layers):
    r_lo, r_hi = R_LIMITS
    for layer in layers:
        d = PHYS[layer]
        wlo, whi = GROUP_WINDOWS[layer]
        r_lo = max(r_lo, d - DEPTH_ERR - whi)
        r_hi = min(r_hi, d + DEPTH_ERR - wlo)
    return r_lo, r_hi


def main():
    out = {"arm": {}, "thin": {}, "deep": {}}

    # ---- single-arm feasibility for each task group ----
    for group, layers in (("thin", ("T1", "T2")), ("deep", ("D1", "D2", "D3"))):
        lo, hi = arm_feasible(group, layers)
        r_cmd = RECORDED_R[group]
        layers_detail = []
        for layer in layers:
            d = PHYS[layer]
            wlo, whi = GROUP_WINDOWS[layer]
            worst_lo = (d - DEPTH_ERR) - (r_cmd + SETTLE)
            worst_hi = (d + DEPTH_ERR) - (r_cmd - SETTLE)
            layers_detail.append({
                "layer": layer, "physical_depth_mm": d,
                "required_window_mm": [wlo, whi],
                "model_delay_extreme_mm": [worst_lo, worst_hi],
                "inside_protection_band": PROTECT[0] <= worst_lo and worst_hi <= PROTECT[1],
                "inside_certified_fit_band": FIT_SUPPORT[0] <= worst_lo and worst_hi <= FIT_SUPPORT[1],
                "window_margin_mm": [worst_lo - wlo, whi - worst_hi],
            })
        out["arm"][group] = {
            "feasible_r_interval_mm": [round(lo, 6), round(hi, 6)],
            "recorded_replay_command_mm": r_cmd,
            "command_on_0.01_tick": abs(r_cmd / R_TICK - round(r_cmd / R_TICK)) < 1e-9,
            "inside_physical_offset_limits": R_LIMITS[0] <= lo and hi <= R_LIMITS[1],
            "settle_tolerance_mm": SETTLE,
            "command_control_window_mm": [round(r_cmd - SETTLE, 4), round(r_cmd + SETTLE, 4)],
            "layers": layers_detail,
        }

    # ---- thin conservative power-ratio acceptance ----
    for layer in ("T1", "T2"):
        r = RETURN[layer]
        out["thin"][layer] = {
            "calibrated_linear_return": r,
            "conservative_lower_bound": round(max(0.0, r - POWER_BUDGET), 6),
            "conservative_upper_bound": round(min(1.0, r + POWER_BUDGET), 6),
            "relative_loss_dB": LOSS_DB[layer],
            "lower_bound_meets_0.32": r - POWER_BUDGET >= THIN_FLOOR,
        }
    out["thin"]["both_covers_usable"] = all(
        out["thin"][x]["lower_bound_meets_0.32"] for x in ("T1", "T2"))

    # ---- deep three-point equal-weight trend with +/-0.020 budget ----
    layers = ("D1", "D2", "D3")
    x = np.array([PHYS[k] for k in layers])
    y_nom = np.array([LOSS_DB[k] for k in layers])
    r_nom = np.array([RETURN[k] for k in layers])

    def ols(xv, yv):
        slope, intercept = np.polyfit(xv, yv, 1)
        return float(slope), float(intercept)

    slope0, intercept0 = ols(x, y_nom)
    db_bounds = {}
    for k, rn in zip(layers, r_nom):
        lo_r = max(1e-12, rn - POWER_BUDGET)
        hi_r = min(1.0, rn + POWER_BUDGET)
        db_bounds[k] = (-10 * np.log10(hi_r), -10 * np.log10(lo_r))  # (dB min, dB max)

    slopes = []
    vertex_rows = []
    for signs in itertools.product((0, 1), repeat=3):
        yv = np.array([db_bounds[k][s] for k, s in zip(layers, signs)])
        sl, ic = ols(x, yv)
        slopes.append(sl)
        vertex_rows.append({"return_budget_vertex": list(signs), "dB_used": [round(v, 4) for v in yv],
                            "slope_dB_per_mm": round(sl, 4)})
    # engine-style soft_l1 fit at the nominal point for cross-check
    from scipy.optimize import least_squares
    avg = float(np.mean(x)); dom = x - avg
    mat = np.column_stack([np.ones(3), dom])
    guess = np.linalg.lstsq(mat, y_nom, rcond=None)[0]
    fit = least_squares(lambda p: mat @ p - y_nom, guess, loss="soft_l1", f_scale=0.18, max_nfev=220)
    out["deep"] = {
        "physical_depths_mm": {k: PHYS[k] for k in layers},
        "depth_error_mm": DEPTH_ERR,
        "endpoint_depth_span_mm": round(PHYS["D3"] - PHYS["D1"], 6),
        "endpoint_span_above_0.30": PHYS["D3"] - PHYS["D1"] > 0.30,
        "calibrated_returns": {k: RETURN[k] for k in layers},
        "dB_window_per_point": {k: [round(v[0], 4), round(v[1], 4)] for k, v in db_bounds.items()},
        "nominal_equal_weight_OLS_slope_dB_per_mm": round(slope0, 4),
        "nominal_OLS_intercept_dB": round(intercept0, 4),
        "engine_soft_L1_slope_dB_per_delay_mm": 20.155808706653705,
        "certified_slope_envelope_dB_per_mm": [round(min(slopes), 4), round(max(slopes), 4)],
        "sorting_threshold_dB_per_mm": 12.0,
        "trend_certified_above_threshold": min(slopes) > 12.0,
        "vertex_fits": vertex_rows,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    with open("/workspace/work/out/stage3.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
