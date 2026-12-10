"""
Generate six publication-quality vector SVG figures (860x860 square layout
so macOS QuickLook `qlmanage -t -s 1600` exports crisp 1600x1600 PNGs without
clipping) for the Group 3 Final Report in LaTeX.

Figures generated (all strictly from 80% development-set results; X_test is
NEVER touched):
  1. fig1_eda_and_preprocessing       : Skewness diagnostics & informative missingness
  2. fig2_sofa_regression_and_leakage : SOFA nested CV across 3 leakage regimes + Lasso path + non-definitional predictors
  3. fig3_svm_optimization            : Linear SVM C-curve & RBF SVM (C, gamma) 2D heatmap
  4. fig4_gbdt_optimization           : GBDT staged boosting curves & (max_leaf_nodes, L2) heatmap
  5. fig5_classification_performance  : OOF ROC, PR, Calibration reliability curves & multi-metric comparison
  6. fig6_ablations_and_importance    : Preprocessing/imbalance ablations & RBF SVM vs GBDT permutation importance
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from preprocess import (
    BINARY_COLS,
    SOFA_COL,
    _load_base_splits,
    build_preprocessor,
    load_classification_splits,
    load_regression_splits,
)


RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
FONT = "-apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif"


def esc(text: str) -> str:
    return html.escape(str(text))


def lerp_color(val: float, vmin: float, vmax: float, low_rgb: tuple, mid_rgb: tuple, high_rgb: tuple) -> str:
    """Interpolate a smooth 3-stop heatmap color."""
    if vmax <= vmin:
        t = 0.5
    else:
        t = max(0.0, min(1.0, (val - vmin) / (vmax - vmin)))
    if t < 0.5:
        u = t * 2.0
        rgb = tuple(int(round(low_rgb[i] + u * (mid_rgb[i] - low_rgb[i]))) for i in range(3))
    else:
        u = (t - 0.5) * 2.0
        rgb = tuple(int(round(mid_rgb[i] + u * (high_rgb[i] - mid_rgb[i]))) for i in range(3))
    return f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"


# ==============================================================================
# FIGURE 1: EDA, Skewness Diagnostics & Informative Missingness
# ==============================================================================
def build_fig1_eda_and_preprocessing() -> str:
    W, H = 860, 860
    X_base_dev, _, y_base_dev, _ = _load_base_splits()
    X_clf_dev, _, y_clf_dev, _ = load_classification_splits()

    prep = build_preprocessor()
    X_t = prep.fit_transform(X_clf_dev)
    kept_cols = prep.named_steps["drop_sparse_cols"].kept_columns_
    cont_cols = [c for c in kept_cols if c not in BINARY_COLS]

    raw_skew = X_clf_dev[cont_cols].skew().abs()
    post_skew = pd.DataFrame(X_t[:, : len(cont_cols)], columns=cont_cols).skew().abs()
    top_skew_cols = list(raw_skew.sort_values(ascending=False).head(8).index)
    n_raw_gt1 = int((raw_skew > 1.0).sum())
    n_post_gt1 = int((post_skew > 1.0).sum())

    # Compute clinical subgroup & informative missingness mortality rates on dev set ONLY
    micu_mask = (X_clf_dev["CCU"] == 0) & (X_clf_dev["CSRU"] == 0) & (X_clf_dev["SICU"] == 0)
    mv = X_clf_dev["MechVentLast8Hour"]
    sofa_valid = X_base_dev[SOFA_COL] >= 0
    lact_miss = X_clf_dev["Lactate_first"].isna()
    subgroups = [
        ("Overall Dev Cohort", float(y_clf_dev.mean() * 100), int(len(y_clf_dev)), "#475569"),
        ("CSRU (Cardiac Surg.)", float(y_clf_dev[X_clf_dev["CSRU"] == 1].mean() * 100), int((X_clf_dev["CSRU"] == 1).sum()), "#0284c7"),
        ("CCU (Coronary Care)", float(y_clf_dev[X_clf_dev["CCU"] == 1].mean() * 100), int((X_clf_dev["CCU"] == 1).sum()), "#2563eb"),
        ("SICU (Surgical ICU)", float(y_clf_dev[X_clf_dev["SICU"] == 1].mean() * 100), int((X_clf_dev["SICU"] == 1).sum()), "#3b82f6"),
        ("MICU / Other Unit", float(y_clf_dev[micu_mask].mean() * 100), int(micu_mask.sum()), "#1d4ed8"),
        ("MechVent Last 8h = Yes", float(y_clf_dev[mv == 1].mean() * 100), int((mv == 1).sum()), "#dc2626"),
        ("MechVent Last 8h = No", float(y_clf_dev[mv == 0].mean() * 100), int((mv == 0).sum()), "#16a34a"),
        ("MechVent = Missing", float(y_clf_dev[mv.isna()].mean() * 100), int(mv.isna().sum()), "#7c3aed"),
        ("Lactate Measured", float(y_clf_dev[~lact_miss].mean() * 100), int((~lact_miss).sum()), "#ea580c"),
        ("Lactate Missing", float(y_clf_dev[lact_miss].mean() * 100), int(lact_miss.sum()), "#8b5cf6"),
        ("SOFA Recorded (>=0)", float(y_base_dev[sofa_valid].mean() * 100), int(sofa_valid.sum()), "#b91c1c"),
        ("SOFA Missing (-1)", float(y_base_dev[~sofa_valid].mean() * 100), int((~sofa_valid).sum()), "#0d9488"),
    ]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="32" text-anchor="middle" font-family="{FONT}" font-size="18.5" font-weight="700" fill="#0f172a">'
        "Development-Set EDA: Skewness Correction &amp; Informative Missingness</text>",
        f'<text x="{W/2}" y="52" text-anchor="middle" font-family="{FONT}" font-size="12" fill="#475569">'
        f"Computed strictly on 80% dev cohort (n = {len(X_clf_dev):,}); unified 20% holdout test set remains sealed</text>",
    ]

    # ---------------- PANEL A: Skewness Before vs After ----------------
    ax0, ay0, aw, ah = 165, 98, 635, 250
    parts.append(
        f'<text x="38" y="80" font-family="{FONT}" font-size="13.8" font-weight="700" fill="#1e293b">'
        f"A. Continuous Feature Skewness Before vs. After Preprocessing ({n_raw_gt1} &#8594; {n_post_gt1} features with |skew| &gt; 1.0)</text>"
    )

    xmax_a = 9.0
    def map_xa(val: float) -> float:
        return ax0 + min(val, xmax_a) / xmax_a * aw

    for tick in [0, 2, 4, 6, 8]:
        xx = map_xa(float(tick))
        parts.append(f'<line x1="{xx:.1f}" y1="{ay0}" x2="{xx:.1f}" y2="{ay0+ah}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ay0+ah+18}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="#475569">{tick}</text>')

    x_thr = map_xa(1.0)
    parts.append(f'<line x1="{x_thr:.1f}" y1="{ay0}" x2="{x_thr:.1f}" y2="{ay0+ah}" stroke="#059669" stroke-width="1.4" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{x_thr:.1f}" y="{ay0-5}" text-anchor="middle" font-family="{FONT}" font-size="10.2" font-weight="700" fill="#059669">|skew| = 1.0</text>')
    parts.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(f'<line x1="{ax0}" y1="{ay0+ah}" x2="{ax0+aw}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(
        f'<text x="{ax0+aw/2}" y="{ay0+ah+36}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="600" fill="#334155">'
        f"Absolute Skewness (|skew|; Height raw bar capped at 9.0, true raw |skew| = {raw_skew['Height']:.1f})</text>"
    )

    row_h = ah / len(top_skew_cols)
    for idx, col in enumerate(top_skew_cols):
        ry = ay0 + idx * row_h + row_h / 2
        rv, pv = float(raw_skew[col]), float(post_skew[col])
        parts.append(f'<text x="{ax0-10}" y="{ry+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11.2" font-weight="500" fill="#1e293b">{esc(col)}</text>')
        w_raw = map_xa(rv) - ax0
        parts.append(f'<rect x="{ax0}" y="{ry-10:.1f}" width="{w_raw:.1f}" height="9" rx="2" fill="#ef4444" fill-opacity="0.80"/>')
        if rv > xmax_a:
            parts.append(f'<text x="{ax0+w_raw-8:.1f}" y="{ry-2.3:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.8" font-weight="700" fill="#ffffff">{rv:.1f} (11,220 cm recording artifact)</text>')
        else:
            parts.append(f'<text x="{ax0+w_raw+6:.1f}" y="{ry-2.3:.1f}" text-anchor="start" font-family="{FONT}" font-size="9.8" font-weight="700" fill="#b91c1c">{rv:.2f}</text>')
        w_post = max(2.5, map_xa(pv) - ax0)
        parts.append(f'<rect x="{ax0}" y="{ry+1:.1f}" width="{w_post:.1f}" height="9" rx="2" fill="#0d9488" fill-opacity="0.90"/>')
        parts.append(f'<text x="{ax0+w_post+6:.1f}" y="{ry+8.8:.1f}" font-family="{FONT}" font-size="9.8" font-weight="600" fill="#0f766e">{pv:.2f}</text>')

    parts.append(
        f'<rect x="{ax0+aw-210}" y="{ay0+ah-58}" width="202" height="50" rx="6" fill="#ffffff" stroke="#cbd5e1"/>'
        f'<rect x="{ax0+aw-198}" y="{ay0+ah-47}" width="13" height="9" rx="2" fill="#ef4444" fill-opacity="0.80"/>'
        f'<text x="{ax0+aw-178}" y="{ay0+ah-39}" font-family="{FONT}" font-size="11" fill="#1e293b">Raw dev features</text>'
        f'<rect x="{ax0+aw-198}" y="{ay0+ah-28}" width="13" height="9" rx="2" fill="#0d9488" fill-opacity="0.90"/>'
        f'<text x="{ax0+aw-178}" y="{ay0+ah-20}" font-family="{FONT}" font-size="11" fill="#1e293b">After Winsorize + YJ</text>'
    )

    # ---------------- PANEL B: Informative Missingness & Clinical Stratification ----------------
    bx0, by0, bw, bh = 188, 434, 608, 355
    parts.append(
        f'<text x="38" y="416" font-family="{FONT}" font-size="13.8" font-weight="700" fill="#1e293b">'
        "B. In-Hospital Mortality Rate by ICU Unit &amp; Measurement Missingness (MNAR Evidence)</text>"
    )

    xmax_b = 30.0
    def map_xb(val: float) -> float:
        return bx0 + min(val, xmax_b) / xmax_b * bw

    for tick in [0, 5, 10, 15, 20, 25, 30]:
        xx = map_xb(float(tick))
        parts.append(f'<line x1="{xx:.1f}" y1="{by0}" x2="{xx:.1f}" y2="{by0+bh}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{by0+bh+18}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="#475569">{tick}%</text>')

    overall_x = map_xb(float(y_clf_dev.mean() * 100))
    parts.append(f'<line x1="{overall_x:.1f}" y1="{by0}" x2="{overall_x:.1f}" y2="{by0+bh}" stroke="#475569" stroke-width="1.3" stroke-dasharray="4,3"/>')
    parts.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0+bh}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(f'<line x1="{bx0}" y1="{by0+bh}" x2="{bx0+bw}" y2="{by0+bh}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(
        f'<text x="{bx0+bw/2}" y="{by0+bh+40}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="600" fill="#334155">'
        "In-Hospital Mortality Rate (%) with Dev Subgroup Count (n)</text>"
    )

    rh_b = bh / len(subgroups)
    for idx, (lbl, rate, cnt, col) in enumerate(subgroups):
        ry = by0 + idx * rh_b + rh_b / 2
        if idx in (1, 5, 8, 10):
            parts.append(f'<line x1="{bx0}" y1="{by0+idx*rh_b:.1f}" x2="{bx0+bw}" y2="{by0+idx*rh_b:.1f}" stroke="#cbd5e1" stroke-width="0.9" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{bx0-10}" y="{ry+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" font-weight="500" fill="#1e293b">{esc(lbl)}</text>')
        w_bar = max(2.0, map_xb(rate) - bx0)
        parts.append(f'<rect x="{bx0}" y="{ry-8:.1f}" width="{w_bar:.1f}" height="16" rx="2.5" fill="{col}" fill-opacity="0.86"/>')
        parts.append(
            f'<text x="{bx0+w_bar+6:.1f}" y="{ry+4:.1f}" font-family="{FONT}" font-size="10.2" font-weight="600" fill="#1e293b">'
            f"{rate:.1f}% (n={cnt:,})</text>"
        )

    parts.append("</svg>")
    return "\n".join(parts)


# ==============================================================================
# FIGURE 2: SOFA Regression Across 3 Mathematical-Leakage Regimes
# ==============================================================================
def build_fig2_sofa_regression_and_leakage(reg_data: dict) -> str:
    W, H = 860, 860
    leak = reg_data["sofa_leakage_comparison"]
    regimes = [
        ("with_sofa_defining", "With SOFA-Def.\n(117 raw)"),
        ("without_sofa_defining", "No SOFA-Def.\n(91 raw)"),
        ("strict_no_proxies", "Strict Indirect\n(68 raw)"),
    ]
    model_order = ["OLS (Unreg.)", "L2 (Ridge)", "L1 (Lasso)", "ElasticNet"]
    colors = {
        "OLS (Unreg.)": "#64748b",
        "L2 (Ridge)": "#2563eb",
        "L1 (Lasso)": "#059669",
        "ElasticNet": "#d97706",
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="30" text-anchor="middle" font-family="{FONT}" font-size="18" font-weight="700" fill="#0f172a">'
        "SOFA Regression: Mathematical Leakage Audit &amp; Regularization Analysis</text>",
        f'<text x="{W/2}" y="49" text-anchor="middle" font-family="{FONT}" font-size="11.8" fill="#475569">'
        f"10-fold outer / 5-fold inner nested CV on dev set (n = {reg_data['n_dev']:,}); comparing full vs. SOFA-defining-excluded feature sets</text>",
    ]

    # ---------------- PANEL A (Top Left): RMSE across 3 regimes ----------------
    ax0, ay0, aw, ah = 72, 92, 365, 200
    parts.append(
        f'<text x="{ax0}" y="76" font-family="{FONT}" font-size="13" font-weight="700" fill="#1e293b">'
        "A. Nested CV RMSE Across Feature Regimes</text>"
    )
    all_rmse_hi = max(
        leak[rkey]["models"][mn]["summary"]["rmse"]["mean"] + leak[rkey]["models"][mn]["summary"]["rmse"]["std"]
        for rkey, _ in regimes for mn in model_order
    )
    ymin_a = 1.6
    ymax_a = max(3.6, float(np.ceil((all_rmse_hi + 0.25) * 2) / 2))
    def map_ya(v: float) -> float:
        return ay0 + ah - (max(ymin_a, min(ymax_a, v)) - ymin_a) / (ymax_a - ymin_a) * ah

    for tk in np.linspace(ymin_a, ymax_a, 6):
        yy = map_ya(float(tk))
        parts.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0+aw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{ax0-7}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="#475569">{tk:.1f}</text>')
    parts.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<line x1="{ax0}" y1="{ay0+ah}" x2="{ax0+aw}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(
        f'<text x="24" y="{ay0+ah/2}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#334155" '
        f'transform="rotate(-90 24 {ay0+ah/2})">RMSE (SOFA pts, lower better)</text>'
    )

    gw = aw / len(regimes)
    bw_bar, bgap = 21, 4
    tot_bw = len(model_order) * bw_bar + (len(model_order) - 1) * bgap
    for gi, (rkey, rlbl) in enumerate(regimes):
        gxc = ax0 + (gi + 0.5) * gw
        sx = gxc - tot_bw / 2
        lines = rlbl.split("\n")
        parts.append(f'<text x="{gxc:.1f}" y="{ay0+ah+16}" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="600" fill="#1e293b">{esc(lines[0])}</text>')
        parts.append(f'<text x="{gxc:.1f}" y="{ay0+ah+29}" text-anchor="middle" font-family="{FONT}" font-size="9.8" fill="#475569">{esc(lines[1])}</text>')
        for mi, mn in enumerate(model_order):
            s = leak[rkey]["models"][mn]["summary"]["rmse"]
            bx = sx + mi * (bw_bar + bgap)
            by = map_ya(s["mean"])
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw_bar}" height="{(ay0+ah)-by:.1f}" rx="2" fill="{colors[mn]}" fill-opacity="0.88"/>')
            yt, yb = map_ya(s["mean"] + s["std"]), map_ya(s["mean"] - s["std"])
            cx = bx + bw_bar / 2
            parts.append(f'<line x1="{cx:.1f}" y1="{yt:.1f}" x2="{cx:.1f}" y2="{yb:.1f}" stroke="#0f172a" stroke-width="1.2"/>')
            if mn == "L1 (Lasso)":
                parts.append(f'<text x="{cx:.1f}" y="{yt-4:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9" font-weight="700" fill="#047857">{s["mean"]:.2f}</text>')

    # ---------------- PANEL B (Top Right): R^2 across 3 regimes ----------------
    rx0, ry0, rw, rh = 492, 92, 335, 200
    parts.append(
        f'<text x="{rx0}" y="76" font-family="{FONT}" font-size="13" font-weight="700" fill="#1e293b">'
        "B. Explained Variance (R&#178;) Drop</text>"
    )
    all_r2_lo = min(
        leak[rkey]["models"][mn]["summary"]["r2"]["mean"] - leak[rkey]["models"][mn]["summary"]["r2"]["std"]
        for rkey, _ in regimes for mn in model_order
    )
    ymin_r = max(0.0, float(np.floor((all_r2_lo - 0.05) * 10) / 10))
    ymax_r = 0.85
    def map_yr(v: float) -> float:
        return ry0 + rh - (max(ymin_r, min(ymax_r, v)) - ymin_r) / (ymax_r - ymin_r) * rh

    for tk in np.linspace(ymin_r, ymax_r, 5):
        yy = map_yr(float(tk))
        parts.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{rx0-7}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="#475569">{tk:.2f}</text>')
    parts.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rh}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" stroke="#334155" stroke-width="1.2"/>')

    gw_r = rw / len(regimes)
    bw_r, gap_r = 19, 3.5
    tot_br = len(model_order) * bw_r + (len(model_order) - 1) * gap_r
    for gi, (rkey, rlbl) in enumerate(regimes):
        gxc = rx0 + (gi + 0.5) * gw_r
        sx = gxc - tot_br / 2
        lines = rlbl.split("\n")
        parts.append(f'<text x="{gxc:.1f}" y="{ry0+rh+16}" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="600" fill="#1e293b">{esc(lines[0])}</text>')
        parts.append(f'<text x="{gxc:.1f}" y="{ry0+rh+29}" text-anchor="middle" font-family="{FONT}" font-size="9.8" fill="#475569">{esc(lines[1])}</text>')
        for mi, mn in enumerate(model_order):
            s = leak[rkey]["models"][mn]["summary"]["r2"]
            bx = sx + mi * (bw_r + gap_r)
            by = map_yr(s["mean"])
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw_r}" height="{(ry0+rh)-by:.1f}" rx="2" fill="{colors[mn]}" fill-opacity="0.88"/>')
            yt, yb = map_yr(s["mean"] + s["std"]), map_yr(s["mean"] - s["std"])
            cx = bx + bw_r / 2
            parts.append(f'<line x1="{cx:.1f}" y1="{yt:.1f}" x2="{cx:.1f}" y2="{yb:.1f}" stroke="#0f172a" stroke-width="1.2"/>')
            if mn == "L1 (Lasso)":
                parts.append(f'<text x="{cx:.1f}" y="{yt-4:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9" font-weight="700" fill="#047857">{s["mean"]:.3f}</text>')

    # Shared legend
    ly = ay0 + ah + 47
    for idx, mn in enumerate(model_order):
        lx = 165 + idx * 145
        parts.append(f'<rect x="{lx}" y="{ly-9}" width="11" height="11" rx="2" fill="{colors[mn]}"/>')
        parts.append(f'<text x="{lx+16}" y="{ly}" font-family="{FONT}" font-size="11" font-weight="600" fill="#1e293b">{esc(mn)}</text>')

    # ---------------- PANEL C (Middle): Dual Lasso Regularization Paths ----------------
    px0, py0, pw, ph = 72, 382, 710, 162
    parts.append(
        f'<text x="{px0}" y="368" font-family="{FONT}" font-size="13" font-weight="700" fill="#1e293b">'
        "C. Lasso 5-Fold CV Regularization Path: With vs. Without SOFA-Defining Features</text>"
    )
    p_with = leak["with_sofa_defining"]["regularization_path"]
    p_no = leak["without_sofa_defining"]["regularization_path"]
    log_a = np.log10(np.array(p_with["lasso_alphas"], dtype=float))
    m_with = np.array([d["mean"] for d in p_with["lasso_rmse"]], dtype=float)
    m_no = np.array([d["mean"] for d in p_no["lasso_rmse"]], dtype=float)
    nz_no = np.array(p_no["lasso_nonzero"], dtype=float)

    xmin_p, xmax_p = float(log_a.min()), float(log_a.max())
    ymin_p, ymax_p = 1.8, 4.2
    def map_xp(la: float) -> float:
        return px0 + (la - xmin_p) / (xmax_p - xmin_p) * pw
    def map_yp(v: float) -> float:
        return py0 + ph - (max(ymin_p, min(ymax_p, v)) - ymin_p) / (ymax_p - ymin_p) * ph
    def map_ynz(nf: float) -> float:
        return py0 + ph - (nf / 150.0) * ph

    for tk in [2.0, 2.5, 3.0, 3.5, 4.0]:
        yy = map_yp(tk)
        parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{px0-7}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="#475569">{tk:.1f}</text>')
    for la_t, lbl in [(-4, "1e-4"), (-3, "1e-3"), (-2, "0.01"), (-1, "0.1"), (0, "1"), (1, "10")]:
        xx = map_xp(float(la_t))
        parts.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0+ph}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{py0+ph+16}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="#475569">{lbl}</text>')
    for nf_t in [0, 50, 100, 150]:
        yy = map_ynz(float(nf_t))
        parts.append(f'<text x="{px0+pw+8}" y="{yy+3.5:.1f}" font-family="{FONT}" font-size="10.5" fill="#7c3aed">{nf_t}</text>')

    parts.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0+ph}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<line x1="{px0}" y1="{py0+ph}" x2="{px0+pw}" y2="{py0+ph}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<line x1="{px0+pw}" y1="{py0}" x2="{px0+pw}" y2="{py0+ph}" stroke="#7c3aed" stroke-width="1.1" stroke-dasharray="3,3"/>')
    parts.append(f'<text x="{px0+pw/2}" y="{py0+ph+34}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#334155">Lasso Penalty &#945; (log scale)</text>')
    parts.append(f'<text x="24" y="{py0+ph/2}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#334155" transform="rotate(-90 24 {py0+ph/2})">5-Fold CV RMSE</text>')
    parts.append(f'<text x="{px0+pw+46}" y="{py0+ph/2}" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="600" fill="#7c3aed" transform="rotate(90 {px0+pw+46} {py0+ph/2})">Active Feats (No-Def)</text>')

    pts_w = " ".join(f"{map_xp(float(a)):.1f},{map_yp(float(m)):.1f}" for a, m in zip(log_a, m_with))
    pts_n = " ".join(f"{map_xp(float(a)):.1f},{map_yp(float(m)):.1f}" for a, m in zip(log_a, m_no))
    pts_nz = " ".join(f"{map_xp(float(a)):.1f},{map_ynz(float(nf)):.1f}" for a, nf in zip(log_a, nz_no))
    parts.append(f'<polyline points="{pts_nz}" fill="none" stroke="#7c3aed" stroke-width="1.9" stroke-dasharray="5,3" opacity="0.85"/>')
    parts.append(f'<polyline points="{pts_w}" fill="none" stroke="#059669" stroke-width="2.4"/>')
    parts.append(f'<polyline points="{pts_n}" fill="none" stroke="#dc2626" stroke-width="2.4"/>')
    for a, mw, mn_ in zip(log_a, m_with, m_no):
        parts.append(f'<circle cx="{map_xp(float(a)):.1f}" cy="{map_yp(float(mw)):.1f}" r="3.4" fill="#059669"/>')
        parts.append(f'<circle cx="{map_xp(float(a)):.1f}" cy="{map_yp(float(mn_)):.1f}" r="3.4" fill="#dc2626"/>')

    # Legend inside panel C
    parts.append(
        f'<rect x="{px0+10}" y="{py0+8}" width="250" height="62" rx="5" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1"/>'
        f'<line x1="{px0+20}" y1="{py0+23}" x2="{px0+40}" y2="{py0+23}" stroke="#059669" stroke-width="2.4"/>'
        f'<text x="{px0+46}" y="{py0+27}" font-family="{FONT}" font-size="10.5" fill="#1e293b">With SOFA-Defining (min RMSE {m_with.min():.2f})</text>'
        f'<line x1="{px0+20}" y1="{py0+41}" x2="{px0+40}" y2="{py0+41}" stroke="#dc2626" stroke-width="2.4"/>'
        f'<text x="{px0+46}" y="{py0+45}" font-family="{FONT}" font-size="10.5" fill="#1e293b">No SOFA-Defining (min RMSE {m_no.min():.2f})</text>'
        f'<line x1="{px0+20}" y1="{py0+59}" x2="{px0+40}" y2="{py0+59}" stroke="#7c3aed" stroke-width="2" stroke-dasharray="4,3"/>'
        f'<text x="{px0+46}" y="{py0+63}" font-family="{FONT}" font-size="10.5" fill="#7c3aed">Active Features (No SOFA-Defining)</text>'
    )

    # ---------------- PANEL D (Bottom): Top Surrogate Predictors (Without SOFA-Defining) ----------------
    insp = leak["without_sofa_defining"]["best_model_inspection"]
    coef_items = insp["top_positive"][:5] + list(reversed(insp["top_negative"][:5]))
    dx0, dy0, dw, dh = 185, 622, 610, 198
    parts.append(
        f'<text x="38" y="608" font-family="{FONT}" font-size="13" font-weight="700" fill="#1e293b">'
        f"D. Top Non-Definitional Predictors of SOFA ({esc(insp['model_name'])}, {insp['n_nonzero_features']}/{insp['n_total_features']} active, Formula Inputs Excluded)</text>"
    )
    min_c = min(item["coef"] for item in coef_items)
    max_c = max(item["coef"] for item in coef_items)
    pad = max(0.35, 0.25 * max(abs(min_c), abs(max_c)))
    xmin_d, xmax_d = round(min_c - pad, 1), round(max_c + pad, 1)
    def map_xd(v: float) -> float:
        return dx0 + (v - xmin_d) / (xmax_d - xmin_d) * dw
    zx = map_xd(0.0)
    parts.append(f'<line x1="{zx:.1f}" y1="{dy0}" x2="{zx:.1f}" y2="{dy0+dh}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(f'<line x1="{dx0}" y1="{dy0+dh}" x2="{dx0+dw}" y2="{dy0+dh}" stroke="#334155" stroke-width="1.2"/>')
    for tk in np.linspace(np.ceil(xmin_d), np.floor(xmax_d), int(np.floor(xmax_d) - np.ceil(xmin_d)) + 1):
        xx = map_xd(float(tk))
        parts.append(f'<line x1="{xx:.1f}" y1="{dy0}" x2="{xx:.1f}" y2="{dy0+dh}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'<text x="{xx:.1f}" y="{dy0+dh+15}" text-anchor="middle" font-family="{FONT}" font-size="10.2" fill="#475569">{tk:+.0f}</text>')
    parts.append(f'<text x="{dx0+dw/2}" y="{dy0+dh+31}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#334155">Standardized / Binary Coefficient (SOFA Points)</text>')

    rhd = dh / len(coef_items)
    for idx, item in enumerate(coef_items):
        ry = dy0 + idx * rhd + rhd / 2
        val, fn = float(item["coef"]), item["feature"]
        parts.append(f'<text x="{dx0-10}" y="{ry+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="#1e293b">{esc(fn)}</text>')
        if val >= 0:
            rx, rw_b, col, lx, anc = zx, map_xd(val) - zx, "#dc2626", zx + (map_xd(val) - zx) + 5, "start"
        else:
            rx, rw_b, col, lx, anc = map_xd(val), zx - map_xd(val), "#2563eb", map_xd(val) - 5, "end"
        parts.append(f'<rect x="{rx:.1f}" y="{ry-6.5:.1f}" width="{max(2.0, rw_b):.1f}" height="13" rx="2" fill="{col}" fill-opacity="0.86"/>')
        parts.append(f'<text x="{lx:.1f}" y="{ry+3.5:.1f}" text-anchor="{anc}" font-family="{FONT}" font-size="9.5" font-weight="600" fill="#1e293b">{val:+.2f}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


# ==============================================================================
# FIGURE 3: SVM Hyperparameter Optimization (Linear C-Curve & RBF 2D Heatmap)
# ==============================================================================
def build_fig3_svm_optimization(svm_data: dict) -> str:
    W, H = 860, 860
    land = svm_data["tuning_landscape"]
    lin_curve = land["linear_curve"]
    rbf_Cs = land["rbf_Cs"]
    rbf_gs = land["rbf_gammas"]
    rbf_map = {(r["C"], r["gamma"]): r for r in land["rbf_grid"]}

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="32" text-anchor="middle" font-family="{FONT}" font-size="18.5" font-weight="700" fill="#0f172a">'
        "SVM Hyperparameter Optimization Landscape (5-Fold Stratified Dev CV)</text>",
        f'<text x="{W/2}" y="52" text-anchor="middle" font-family="{FONT}" font-size="12" fill="#475569">'
        f"In-hospital mortality classification (n = {svm_data['n_dev']:,} dev, 13.96% death); balanced class weights, SOFA &amp; SAPS-I excluded</text>",
    ]

    # ---------------- PANEL A: Linear SVM C-Curve ----------------
    ax0, ay0, aw, ah = 82, 102, 695, 255
    parts.append(
        f'<text x="42" y="84" font-family="{FONT}" font-size="14" font-weight="700" fill="#1e293b">'
        "A. Linear SVM Regularization Sweep: ROC-AUC, PR-AUC &amp; Support Vector Count vs. Cost C</text>"
    )
    log_c = np.log10(np.array([r["C"] for r in lin_curve], dtype=float))
    aucs = np.array([r["roc_auc_mean"] for r in lin_curve], dtype=float)
    auc_sd = np.array([r["roc_auc_std"] for r in lin_curve], dtype=float)
    prs = np.array([r["pr_auc_mean"] for r in lin_curve], dtype=float)
    svs = np.array([r["sv_mean"] for r in lin_curve], dtype=float)

    xmin_a, xmax_a = float(log_c.min()), float(log_c.max())
    ymin_a, ymax_a = 0.38, 0.88
    def map_xa(lc: float) -> float:
        return ax0 + (lc - xmin_a) / (xmax_a - xmin_a) * aw
    def map_ya(v: float) -> float:
        return ay0 + ah - (max(ymin_a, min(ymax_a, v)) - ymin_a) / (ymax_a - ymin_a) * ah
    def map_ysv(sv: float) -> float:
        return ay0 + ah - ((sv - 800.0) / 1400.0) * ah

    for tk in [0.40, 0.50, 0.60, 0.70, 0.80, 0.88]:
        yy = map_ya(tk)
        parts.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0+aw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{ax0-9}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" fill="#475569">{tk:.2f}</text>')
    for lc_t, lbl in [(-4, "1e-4"), (-3, "1e-3"), (-2, "0.01"), (-1, "0.1"), (0, "1"), (1, "10")]:
        xx = map_xa(float(lc_t))
        parts.append(f'<line x1="{xx:.1f}" y1="{ay0}" x2="{xx:.1f}" y2="{ay0+ah}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ay0+ah+18}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="#475569">{lbl}</text>')
    for sv_t in [1000, 1400, 1800, 2200]:
        yy = map_ysv(float(sv_t))
        parts.append(f'<text x="{ax0+aw+8}" y="{yy+4:.1f}" font-family="{FONT}" font-size="10.8" fill="#7c3aed">{sv_t}</text>')

    parts.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(f'<line x1="{ax0}" y1="{ay0+ah}" x2="{ax0+aw}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(f'<line x1="{ax0+aw}" y1="{ay0}" x2="{ax0+aw}" y2="{ay0+ah}" stroke="#7c3aed" stroke-width="1.1" stroke-dasharray="3,3"/>')
    parts.append(f'<text x="{ax0+aw/2}" y="{ay0+ah+38}" text-anchor="middle" font-family="{FONT}" font-size="11.8" font-weight="600" fill="#334155">Regularization Cost Parameter C (log scale; smaller C = wider margin / stronger regularization)</text>')
    parts.append(f'<text x="26" y="{ay0+ah/2}" text-anchor="middle" font-family="{FONT}" font-size="11.8" font-weight="600" fill="#334155" transform="rotate(-90 26 {ay0+ah/2})">5-Fold CV Score</text>')
    parts.append(f'<text x="{ax0+aw+54}" y="{ay0+ah/2}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="600" fill="#7c3aed" transform="rotate(90 {ax0+aw+54} {ay0+ah/2})">Support Vectors</text>')

    poly_auc = [f"{map_xa(float(c)):.1f},{map_ya(float(m+s)):.1f}" for c, m, s in zip(log_c, aucs, auc_sd)] + \
               [f"{map_xa(float(c)):.1f},{map_ya(float(m-s)):.1f}" for c, m, s in reversed(list(zip(log_c, aucs, auc_sd)))]
    parts.append(f'<polygon points="{" ".join(poly_auc)}" fill="#2563eb" fill-opacity="0.14"/>')
    parts.append(f'<polyline points="{" ".join(f"{map_xa(float(c)):.1f},{map_ysv(float(s)):.1f}" for c, s in zip(log_c, svs))}" fill="none" stroke="#7c3aed" stroke-width="2" stroke-dasharray="5,3"/>')
    parts.append(f'<polyline points="{" ".join(f"{map_xa(float(c)):.1f},{map_ya(float(m)):.1f}" for c, m in zip(log_c, aucs))}" fill="none" stroke="#2563eb" stroke-width="2.5"/>')
    parts.append(f'<polyline points="{" ".join(f"{map_xa(float(c)):.1f},{map_ya(float(m)):.1f}" for c, m in zip(log_c, prs))}" fill="none" stroke="#d97706" stroke-width="2.3"/>')
    for c, a, p in zip(log_c, aucs, prs):
        parts.append(f'<circle cx="{map_xa(float(c)):.1f}" cy="{map_ya(float(a)):.1f}" r="3.8" fill="#2563eb"/>')
        parts.append(f'<circle cx="{map_xa(float(c)):.1f}" cy="{map_ya(float(p)):.1f}" r="3.5" fill="#d97706"/>')

    best_i = int(np.argmax(aucs))
    bx_best, by_best = map_xa(float(log_c[best_i])), map_ya(float(aucs[best_i]))
    parts.append(f'<circle cx="{bx_best:.1f}" cy="{by_best:.1f}" r="7.5" fill="none" stroke="#1d4ed8" stroke-width="2"/>')
    parts.append(
        f'<text x="{bx_best+10:.1f}" y="{by_best-11:.1f}" font-family="{FONT}" font-size="10.8" font-weight="700" fill="#1e40af">'
        f"Optimum: C={lin_curve[best_i]['C']:.2g} (AUC={aucs[best_i]:.4f}, PR={prs[best_i]:.4f})</text>"
    )

    parts.append(
        f'<rect x="{ax0+aw-225}" y="{ay0+92}" width="215" height="66" rx="6" fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e1"/>'
        f'<line x1="{ax0+aw-214}" y1="{ay0+109}" x2="{ax0+aw-192}" y2="{ay0+109}" stroke="#2563eb" stroke-width="2.5"/>'
        f'<text x="{ax0+aw-185}" y="{ay0+113}" font-family="{FONT}" font-size="10.8" fill="#1e293b">ROC-AUC (&#177;1 SD)</text>'
        f'<line x1="{ax0+aw-214}" y1="{ay0+128}" x2="{ax0+aw-192}" y2="{ay0+128}" stroke="#d97706" stroke-width="2.3"/>'
        f'<text x="{ax0+aw-185}" y="{ay0+132}" font-family="{FONT}" font-size="10.8" fill="#1e293b">PR-AUC (Avg. Prec.)</text>'
        f'<line x1="{ax0+aw-214}" y1="{ay0+147}" x2="{ax0+aw-192}" y2="{ay0+147}" stroke="#7c3aed" stroke-width="2" stroke-dasharray="4,3"/>'
        f'<text x="{ax0+aw-185}" y="{ay0+151}" font-family="{FONT}" font-size="10.8" fill="#7c3aed">Mean Support Vectors</text>'
    )

    # ---------------- PANEL B: RBF SVM 2D Heatmap (C x gamma) ----------------
    hx0, hy0, hw, hh = 138, 456, 610, 320
    parts.append(
        f'<text x="42" y="438" font-family="{FONT}" font-size="14" font-weight="700" fill="#1e293b">'
        "B. RBF SVM 2D Grid Surface: 5-Fold CV ROC-AUC (top) &amp; PR-AUC (bottom) across (C, &#947;)</text>"
    )
    all_aucs = [r["roc_auc_mean"] for r in land["rbf_grid"]]
    vmin, vmax = min(all_aucs), max(all_aucs)
    best_cell = max(land["rbf_grid"], key=lambda r: r["roc_auc_mean"])

    cell_w = hw / len(rbf_gs)
    cell_h = hh / len(rbf_Cs)

    for ri, C in enumerate(rbf_Cs):
        cy = hy0 + ri * cell_h
        parts.append(f'<text x="{hx0-12}" y="{cy+cell_h/2+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11.5" font-weight="600" fill="#1e293b">C = {C:g}</text>')
        for ci, g in enumerate(rbf_gs):
            cx = hx0 + ci * cell_w
            rec = rbf_map[(C, g)]
            auc_v, pr_v = rec["roc_auc_mean"], rec["pr_auc_mean"]
            fill = lerp_color(auc_v, max(0.74, vmin), vmax, (239, 68, 68), (253, 224, 71), (16, 185, 129))
            is_best = (C == best_cell["C"] and g == best_cell["gamma"])
            stroke = "#0f172a" if is_best else "#ffffff"
            sw = "3.0" if is_best else "1.8"
            parts.append(f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{cell_w:.1f}" height="{cell_h:.1f}" rx="4" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
            tcol = "#0f172a"
            parts.append(f'<text x="{cx+cell_w/2:.1f}" y="{cy+cell_h/2-4:.1f}" text-anchor="middle" font-family="{FONT}" font-size="13" font-weight="700" fill="{tcol}">{auc_v:.4f}</text>')
            parts.append(f'<text x="{cx+cell_w/2:.1f}" y="{cy+cell_h/2+14:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.2" fill="#1e293b">PR: {pr_v:.3f}</text>')
            if is_best:
                parts.append(f'<text x="{cx+cell_w/2:.1f}" y="{cy+16:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.5" font-weight="700" fill="#064e3b">&#9733; OPTIMAL</text>')

    for ci, g in enumerate(rbf_gs):
        cx = hx0 + ci * cell_w + cell_w / 2
        parts.append(f'<text x="{cx:.1f}" y="{hy0+hh+22}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="600" fill="#1e293b">&#947; = {g:g}</text>')

    parts.append(f'<text x="{hx0+hw/2}" y="{hy0+hh+46}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#334155">RBF Kernel Bandwidth &#947; (larger &#947; = narrower, more local support)</text>')
    parts.append(f'<text x="46" y="{hy0+hh/2}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#334155" transform="rotate(-90 46 {hy0+hh/2})">Margin Cost Parameter C</text>')

    parts.append("</svg>")
    return "\n".join(parts)


# ==============================================================================
# FIGURE 4: GBDT Hyperparameter Optimization (Staged Boosting & Complexity Grid)
# ==============================================================================
def build_fig4_gbdt_optimization(gbdt_data: dict) -> str:
    W, H = 860, 860
    land = gbdt_data["tuning_landscape"]
    steps = np.array(land["iter_steps"], dtype=float)
    lr_curves = land["lr_curves"]
    leaves_list = land["leaves_list"]
    l2_list = land["l2_list"]
    cgrid = {(r["max_leaf_nodes"], r["l2_regularization"]): r for r in land["complexity_grid"]}

    lr_colors = {"0.03": "#059669", "0.05": "#2563eb", "0.1": "#dc2626"}

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="32" text-anchor="middle" font-family="{FONT}" font-size="18.5" font-weight="700" fill="#0f172a">'
        "Gradient Boosted Tree Optimization Landscape (5-Fold Stratified Dev CV)</text>",
        f'<text x="{W/2}" y="52" text-anchor="middle" font-family="{FONT}" font-size="12" fill="#475569">'
        f"HistGradientBoostingClassifier on shared 178-feature pipeline (n = {gbdt_data['n_dev']:,} dev); balanced class weights</text>",
    ]

    # ---------------- PANEL A: Staged Boosting Curves ----------------
    ax0, ay0, aw, ah = 82, 102, 710, 255
    parts.append(
        f'<text x="42" y="84" font-family="{FONT}" font-size="14" font-weight="700" fill="#1e293b">'
        "A. Boosting Trajectory: Train (dashed) vs. 5-Fold Val (solid) ROC-AUC by Learning Rate &#951;</text>"
    )
    xmin_a, xmax_a = float(steps.min()), float(steps.max())
    ymin_a, ymax_a = 0.78, 1.005
    def map_xa(s: float) -> float:
        return ax0 + (s - xmin_a) / (xmax_a - xmin_a) * aw
    def map_ya(v: float) -> float:
        return ay0 + ah - (max(ymin_a, min(ymax_a, v)) - ymin_a) / (ymax_a - ymin_a) * ah

    for tk in [0.80, 0.84, 0.88, 0.92, 0.96, 1.00]:
        yy = map_ya(tk)
        parts.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0+aw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{ax0-9}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" fill="#475569">{tk:.2f}</text>')
    for s in [20, 60, 100, 150, 200, 250, 300]:
        xx = map_xa(float(s))
        parts.append(f'<line x1="{xx:.1f}" y1="{ay0}" x2="{xx:.1f}" y2="{ay0+ah}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ay0+ah+18}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="#475569">{s}</text>')

    parts.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(f'<line x1="{ax0}" y1="{ay0+ah}" x2="{ax0+aw}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(f'<text x="{ax0+aw/2}" y="{ay0+ah+38}" text-anchor="middle" font-family="{FONT}" font-size="11.8" font-weight="600" fill="#334155">Number of Boosting Iterations (Trees, max_leaf_nodes = 15, L2 = 5.0)</text>')
    parts.append(f'<text x="26" y="{ay0+ah/2}" text-anchor="middle" font-family="{FONT}" font-size="11.8" font-weight="600" fill="#334155" transform="rotate(-90 26 {ay0+ah/2})">ROC-AUC</text>')

    best_val_pt = (0.0, 0, "")
    for lr_str, rows in lr_curves.items():
        col = lr_colors[lr_str]
        tr_pts = " ".join(f"{map_xa(r['n_trees']):.1f},{map_ya(r['train_roc_auc_mean']):.1f}" for r in rows)
        va_pts = " ".join(f"{map_xa(r['n_trees']):.1f},{map_ya(r['val_roc_auc_mean']):.1f}" for r in rows)
        parts.append(f'<polyline points="{tr_pts}" fill="none" stroke="{col}" stroke-width="1.7" stroke-dasharray="5,4" opacity="0.65"/>')
        parts.append(f'<polyline points="{va_pts}" fill="none" stroke="{col}" stroke-width="2.5"/>')
        for r in rows:
            parts.append(f'<circle cx="{map_xa(r["n_trees"]):.1f}" cy="{map_ya(r["val_roc_auc_mean"]):.1f}" r="3.4" fill="{col}"/>')
            if r["val_roc_auc_mean"] > best_val_pt[0]:
                best_val_pt = (r["val_roc_auc_mean"], r["n_trees"], lr_str)

    bx_b, by_b = map_xa(float(best_val_pt[1])), map_ya(best_val_pt[0])
    parts.append(f'<circle cx="{bx_b:.1f}" cy="{by_b:.1f}" r="7.5" fill="none" stroke="#0f172a" stroke-width="1.8"/>')
    parts.append(
        f'<text x="{bx_b:.1f}" y="{by_b-13:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="700" fill="#0f172a">'
        f"Peak Val AUC: {best_val_pt[0]:.4f} (&#951;={best_val_pt[2]}, M={best_val_pt[1]})</text>"
    )

    # Legend inside panel A (bottom right)
    parts.append(
        f'<rect x="{ax0+aw-248}" y="{ay0+ah-82}" width="238" height="74" rx="6" fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e1"/>'
        f'<line x1="{ax0+aw-238}" y1="{ay0+ah-66}" x2="{ax0+aw-214}" y2="{ay0+ah-66}" stroke="#059669" stroke-width="2.5"/>'
        f'<text x="{ax0+aw-208}" y="{ay0+ah-62}" font-family="{FONT}" font-size="10.5" fill="#1e293b">&#951; = 0.03 (Val solid / Train dashed)</text>'
        f'<line x1="{ax0+aw-238}" y1="{ay0+ah-47}" x2="{ax0+aw-214}" y2="{ay0+ah-47}" stroke="#2563eb" stroke-width="2.5"/>'
        f'<text x="{ax0+aw-208}" y="{ay0+ah-43}" font-family="{FONT}" font-size="10.5" fill="#1e293b">&#951; = 0.05 (Val solid / Train dashed)</text>'
        f'<line x1="{ax0+aw-238}" y1="{ay0+ah-28}" x2="{ax0+aw-214}" y2="{ay0+ah-28}" stroke="#dc2626" stroke-width="2.5"/>'
        f'<text x="{ax0+aw-208}" y="{ay0+ah-24}" font-family="{FONT}" font-size="10.5" fill="#1e293b">&#951; = 0.10 (faster overfit onset)</text>'
    )

    # ---------------- PANEL B: Complexity x L2 Heatmap ----------------
    hx0, hy0, hw, hh = 138, 456, 610, 320
    parts.append(
        f'<text x="42" y="438" font-family="{FONT}" font-size="14" font-weight="700" fill="#1e293b">'
        "B. Tree Complexity &amp; Regularization Grid: 5-Fold CV ROC-AUC (top) &amp; PR-AUC (bottom)</text>"
    )
    all_aucs = [r["roc_auc_mean"] for r in land["complexity_grid"]]
    vmin, vmax = min(all_aucs), max(all_aucs)
    best_cell = max(land["complexity_grid"], key=lambda r: r["roc_auc_mean"])

    cell_w = hw / len(l2_list)
    cell_h = hh / len(leaves_list)
    for ri, ml in enumerate(leaves_list):
        cy = hy0 + ri * cell_h
        parts.append(f'<text x="{hx0-12}" y="{cy+cell_h/2+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11.5" font-weight="600" fill="#1e293b">{ml} leaves</text>')
        for ci, l2 in enumerate(l2_list):
            cx = hx0 + ci * cell_w
            rec = cgrid[(ml, l2)]
            auc_v, pr_v = rec["roc_auc_mean"], rec["pr_auc_mean"]
            fill = lerp_color(auc_v, vmin, vmax, (254, 202, 202), (254, 240, 138), (52, 211, 153))
            is_best = (ml == best_cell["max_leaf_nodes"] and l2 == best_cell["l2_regularization"])
            stroke = "#0f172a" if is_best else "#ffffff"
            sw = "3.0" if is_best else "1.8"
            parts.append(f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{cell_w:.1f}" height="{cell_h:.1f}" rx="4" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
            parts.append(f'<text x="{cx+cell_w/2:.1f}" y="{cy+cell_h/2-3:.1f}" text-anchor="middle" font-family="{FONT}" font-size="12.5" font-weight="700" fill="#0f172a">{auc_v:.4f}</text>')
            parts.append(f'<text x="{cx+cell_w/2:.1f}" y="{cy+cell_h/2+13:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#1e293b">PR: {pr_v:.3f}</text>')
            if is_best:
                parts.append(f'<text x="{cx+cell_w/2:.1f}" y="{cy+14:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9" font-weight="700" fill="#064e3b">&#9733; OPTIMAL</text>')

    for ci, l2 in enumerate(l2_list):
        cx = hx0 + ci * cell_w + cell_w / 2
        parts.append(f'<text x="{cx:.1f}" y="{hy0+hh+22}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="600" fill="#1e293b">L2 = {l2:g}</text>')

    parts.append(f'<text x="{hx0+hw/2}" y="{hy0+hh+46}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#334155">L2 Leaf Regularization Penalty (&#951; = 0.03, M = 200 trees)</text>')
    parts.append(f'<text x="42" y="{hy0+hh/2}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#334155" transform="rotate(-90 42 {hy0+hh/2})">Max Leaf Nodes per Tree</text>')

    parts.append("</svg>")
    return "\n".join(parts)


# ==============================================================================
# FIGURE 5: 4-Panel Classification Performance Dashboard (ROC, PR, Calib, Bars)
# ==============================================================================
def build_fig5_classification_performance(svm_data: dict, gbdt_data: dict, comp_data: dict) -> str:
    W, H = 860, 860
    _, _, y_dev, _ = load_classification_splits()
    y_true = y_dev.values

    models = {
        "SVM (Linear)": svm_data["nested_cv"]["SVM (Linear)"],
        "SVM (RBF)": svm_data["nested_cv"]["SVM (RBF)"],
        "GBDT (HistGB)": gbdt_data["nested_cv"]["GBDT (HistGB)"],
        "Ensemble (RBF+GBDT)": comp_data["ensemble_nested_cv"],
    }
    order = ["SVM (Linear)", "SVM (RBF)", "GBDT (HistGB)", "Ensemble (RBF+GBDT)"]
    colors = {
        "SVM (Linear)": "#64748b",
        "SVM (RBF)": "#2563eb",
        "GBDT (HistGB)": "#059669",
        "Ensemble (RBF+GBDT)": "#7c3aed",
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="30" text-anchor="middle" font-family="{FONT}" font-size="18" font-weight="700" fill="#0f172a">'
        "In-Hospital Mortality Classification Performance (10-Fold Nested CV)</text>",
        f'<text x="{W/2}" y="49" text-anchor="middle" font-family="{FONT}" font-size="11.8" fill="#475569">'
        f"Out-of-fold evaluation across all n = {len(y_true):,} development patients (402 deaths, 13.96%); 20% test set sealed</text>",
    ]

    # ---------------- PANEL A (Top Left): ROC Curve ----------------
    x0, y0, pw, ph = 68, 92, 345, 295
    parts.append(f'<text x="{x0}" y="76" font-family="{FONT}" font-size="13.2" font-weight="700" fill="#1e293b">A. Out-of-Fold ROC Curves</text>')
    for tk in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        xx, yy = x0 + tk * pw, y0 + ph - tk * ph
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'<text x="{x0-7}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" fill="#475569">{tk:.1f}</text>')
        parts.append(f'<text x="{xx:.1f}" y="{y0+ph+15}" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#475569">{tk:.1f}</text>')
    parts.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,4"/>')
    parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<text x="{x0+pw/2}" y="{y0+ph+32}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#334155">False Positive Rate (1 - Specificity)</text>')
    parts.append(f'<text x="22" y="{y0+ph/2}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#334155" transform="rotate(-90 22 {y0+ph/2})">True Positive Rate (Sensitivity)</text>')

    roc_leg = []
    for mn in order:
        sc = np.array(models[mn]["oof_probs"], dtype=float)
        fpr, tpr, _ = roc_curve(y_true, sc)
        # Downsample polyline to ~150 points for compact SVG
        idx = np.linspace(0, len(fpr) - 1, min(150, len(fpr))).astype(int)
        pts = " ".join(f"{x0 + fpr[i]*pw:.1f},{y0 + ph - tpr[i]*ph:.1f}" for i in idx)
        sw = "2.5" if mn == "Ensemble (RBF+GBDT)" else "2.0"
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{colors[mn]}" stroke-width="{sw}"/>')
        roc_leg.append((mn, models[mn]["summary"]["roc_auc"]["mean"]))

    parts.append(f'<rect x="{x0+136}" y="{y0+ph-92}" width="202" height="84" rx="5" fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e1"/>')
    for i, (mn, aucv) in enumerate(roc_leg):
        ly = y0 + ph - 75 + i * 19
        parts.append(f'<line x1="{x0+145}" y1="{ly}" x2="{x0+164}" y2="{ly}" stroke="{colors[mn]}" stroke-width="2.4"/>')
        parts.append(f'<text x="{x0+170}" y="{ly+3.5}" font-family="{FONT}" font-size="10.2" fill="#1e293b">{esc(mn)}: {aucv:.4f}</text>')

    # ---------------- PANEL B (Top Right): Precision-Recall Curve ----------------
    x1, y1 = 482, 92
    parts.append(f'<text x="{x1}" y="76" font-family="{FONT}" font-size="13.2" font-weight="700" fill="#1e293b">B. Out-of-Fold Precision-Recall Curves</text>')
    for tk in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        xx, yy = x1 + tk * pw, y1 + ph - tk * ph
        parts.append(f'<line x1="{x1}" y1="{yy:.1f}" x2="{x1+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'<line x1="{xx:.1f}" y1="{y1}" x2="{xx:.1f}" y2="{y1+ph}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'<text x="{x1-7}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" fill="#475569">{tk:.1f}</text>')
        parts.append(f'<text x="{xx:.1f}" y="{y1+ph+15}" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#475569">{tk:.1f}</text>')
    prev = float(y_true.mean())
    y_prev = y1 + ph - prev * ph
    parts.append(f'<line x1="{x1}" y1="{y_prev:.1f}" x2="{x1+pw}" y2="{y_prev:.1f}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,4"/>')
    parts.append(f'<text x="{x1+pw-4}" y="{y_prev-5:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.5" fill="#64748b">Prevalence = {prev:.3f}</text>')
    parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x1}" y2="{y1+ph}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<line x1="{x1}" y1="{y1+ph}" x2="{x1+pw}" y2="{y1+ph}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<text x="{x1+pw/2}" y="{y1+ph+32}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#334155">Recall (Sensitivity)</text>')
    parts.append(f'<text x="{x1-42}" y="{y1+ph/2}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#334155" transform="rotate(-90 {x1-42} {y1+ph/2})">Precision (PPV)</text>')

    pr_leg = []
    for mn in order:
        sc = np.array(models[mn]["oof_probs"], dtype=float)
        prec, rec, _ = precision_recall_curve(y_true, sc)
        idx = np.linspace(0, len(rec) - 1, min(150, len(rec))).astype(int)
        pts = " ".join(f"{x1 + rec[i]*pw:.1f},{y1 + ph - prec[i]*ph:.1f}" for i in idx)
        sw = "2.5" if mn == "Ensemble (RBF+GBDT)" else "2.0"
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{colors[mn]}" stroke-width="{sw}"/>')
        pr_leg.append((mn, models[mn]["summary"]["pr_auc"]["mean"]))

    parts.append(f'<rect x="{x1+136}" y="{y1+10}" width="202" height="84" rx="5" fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e1"/>')
    for i, (mn, prv) in enumerate(pr_leg):
        ly = y1 + 27 + i * 19
        parts.append(f'<line x1="{x1+145}" y1="{ly}" x2="{x1+164}" y2="{ly}" stroke="{colors[mn]}" stroke-width="2.4"/>')
        parts.append(f'<text x="{x1+170}" y="{ly+3.5}" font-family="{FONT}" font-size="10.2" fill="#1e293b">{esc(mn)}: {prv:.4f}</text>')

    # ---------------- PANEL C (Bottom Left): Calibration Reliability Curve ----------------
    x2, y2 = 68, 476
    parts.append(f'<text x="{x2}" y="460" font-family="{FONT}" font-size="13.2" font-weight="700" fill="#1e293b">C. Probability Calibration (Reliability Curve)</text>')
    for tk in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        xx, yy = x2 + tk * pw, y2 + ph - tk * ph
        parts.append(f'<line x1="{x2}" y1="{yy:.1f}" x2="{x2+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'<line x1="{xx:.1f}" y1="{y2}" x2="{xx:.1f}" y2="{y2+ph}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'<text x="{x2-7}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" fill="#475569">{tk:.1f}</text>')
        parts.append(f'<text x="{xx:.1f}" y="{y2+ph+15}" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#475569">{tk:.1f}</text>')
    parts.append(f'<line x1="{x2}" y1="{y2+ph}" x2="{x2+pw}" y2="{y2}" stroke="#334155" stroke-width="1.2" stroke-dasharray="4,4"/>')
    parts.append(f'<line x1="{x2}" y1="{y2}" x2="{x2}" y2="{y2+ph}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<line x1="{x2}" y1="{y2+ph}" x2="{x2+pw}" y2="{y2+ph}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<text x="{x2+pw/2}" y="{y2+ph+34}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#334155">Mean Predicted Mortality Probability</text>')
    parts.append(f'<text x="22" y="{y2+ph/2}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#334155" transform="rotate(-90 22 {y2+ph/2})">Observed Mortality Fraction</text>')

    cal_series = [
        ("GBDT Raw (Uncalibrated)", np.array(gbdt_data["nested_cv"]["GBDT (HistGB)"]["oof_raw_probs"]), "#ef4444", "5,3", gbdt_data["nested_cv"]["GBDT (HistGB)"]["summary"]["raw_brier"]["mean"]),
        ("SVM (RBF) Cal.", np.array(models["SVM (RBF)"]["oof_probs"]), "#2563eb", "", models["SVM (RBF)"]["summary"]["brier"]["mean"]),
        ("GBDT (HistGB) Cal.", np.array(models["GBDT (HistGB)"]["oof_probs"]), "#059669", "", models["GBDT (HistGB)"]["summary"]["brier"]["mean"]),
        ("Ensemble Cal.", np.array(models["Ensemble (RBF+GBDT)"]["oof_probs"]), "#7c3aed", "", models["Ensemble (RBF+GBDT)"]["summary"]["brier"]["mean"]),
    ]
    for lbl, pr, col, dash, _ in cal_series:
        frac_pos, mean_pred = calibration_curve(y_true, pr, n_bins=10, strategy="quantile")
        pts = " ".join(f"{x2 + mp*pw:.1f},{y2 + ph - fp*ph:.1f}" for mp, fp in zip(mean_pred, frac_pos))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.1"{da}/>')
        for mp, fp in zip(mean_pred, frac_pos):
            parts.append(f'<circle cx="{x2 + mp*pw:.1f}" cy="{y2 + ph - fp*ph:.1f}" r="3.1" fill="{col}"/>')

    parts.append(f'<rect x="{x2+8}" y="{y2+8}" width="234" height="86" rx="5" fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e1"/>')
    for i, (lbl, _, col, dash, br) in enumerate(cal_series):
        ly = y2 + 25 + i * 19
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{x2+16}" y1="{ly}" x2="{x2+34}" y2="{ly}" stroke="{col}" stroke-width="2.2"{da}/>')
        parts.append(f'<text x="{x2+40}" y="{ly+3.5}" font-family="{FONT}" font-size="9.8" fill="#1e293b">{esc(lbl)} (Brier {br:.4f})</text>')

    # ---------------- PANEL D (Bottom Right): Multi-Metric Fold Summary Bars ----------------
    x3, y3 = 482, 476
    parts.append(f'<text x="{x3}" y="460" font-family="{FONT}" font-size="13.2" font-weight="700" fill="#1e293b">D. 10-Fold Nested CV Multi-Metric Summary</text>')
    ymin_d, ymax_d = 0.30, 0.94
    def map_yd(v: float) -> float:
        return y3 + ph - (max(ymin_d, min(ymax_d, v)) - ymin_d) / (ymax_d - ymin_d) * ph

    for tk in [0.30, 0.45, 0.60, 0.75, 0.90]:
        yy = map_yd(tk)
        parts.append(f'<line x1="{x3}" y1="{yy:.1f}" x2="{x3+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'<text x="{x3-7}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" fill="#475569">{tk:.2f}</text>')
    parts.append(f'<line x1="{x3}" y1="{y3}" x2="{x3}" y2="{y3+ph}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<line x1="{x3}" y1="{y3+ph}" x2="{x3+pw}" y2="{y3+ph}" stroke="#334155" stroke-width="1.2"/>')

    metric_specs = [
        ("roc_auc", "ROC-AUC", "summary"),
        ("pr_auc", "PR-AUC", "summary"),
        ("mcc", "MCC (Tuned)", "summary_threshold_tuned"),
        ("balanced_acc", "Bal. Acc.", "summary"),
    ]
    gw_d = pw / len(metric_specs)
    bw_d, gap_d = 15, 3
    tot_bd = len(order) * bw_d + (len(order) - 1) * gap_d
    for gi, (mkey, mlbl, skey) in enumerate(metric_specs):
        gxc = x3 + (gi + 0.5) * gw_d
        sx = gxc - tot_bd / 2
        parts.append(f'<text x="{gxc:.1f}" y="{y3+ph+17}" text-anchor="middle" font-family="{FONT}" font-size="10.2" font-weight="600" fill="#1e293b">{esc(mlbl)}</text>')
        for mi, mn in enumerate(order):
            src = models[mn].get(skey, models[mn]["summary"])
            mean, sd = src[mkey]["mean"], src[mkey]["std"]
            bx = sx + mi * (bw_d + gap_d)
            by = map_yd(mean)
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw_d}" height="{(y3+ph)-by:.1f}" rx="2" fill="{colors[mn]}" fill-opacity="0.88"/>')
            yt, yb = map_yd(mean + sd), map_yd(mean - sd)
            cx = bx + bw_d / 2
            parts.append(f'<line x1="{cx:.1f}" y1="{yt:.1f}" x2="{cx:.1f}" y2="{yb:.1f}" stroke="#0f172a" stroke-width="1.1"/>')

    # Compact legend at bottom of Panel D
    for idx, mn in enumerate(order):
        lx = x3 + (idx % 2) * 168 + 8
        ly = y3 + ph + 33 + (idx // 2) * 15
        parts.append(f'<rect x="{lx}" y="{ly-8}" width="10" height="10" rx="2" fill="{colors[mn]}"/>')
        parts.append(f'<text x="{lx+14}" y="{ly+0.5}" font-family="{FONT}" font-size="9.8" font-weight="600" fill="#1e293b">{esc(mn)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


# ==============================================================================
# FIGURE 6: Ablation Analysis & Cross-Model Permutation Feature Importance
# ==============================================================================
def build_fig6_ablations_and_importance(svm_data: dict, gbdt_data: dict, comp_data: dict) -> str:
    W, H = 860, 860
    prep_abl = comp_data["preprocessing_ablation"]
    cw_abl = comp_data["class_weight_ablation"]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="30" text-anchor="middle" font-family="{FONT}" font-size="18" font-weight="700" fill="#0f172a">'
        "Low-Level Ablation Diagnostics &amp; Cross-Model Clinical Feature Importance</text>",
        f'<text x="{W/2}" y="49" text-anchor="middle" font-family="{FONT}" font-size="11.8" fill="#475569">'
        "10-fold dev CV component ablations (top) and 5-fold held-out permutation importance for RBF SVM vs. GBDT (bottom)</text>",
    ]

    # ---------------- PANEL A1 (Top Left): Preprocessing Ablation (Delta from Full) ----------------
    ax0, ay0, aw, ah = 152, 92, 310, 260
    parts.append(
        f'<text x="38" y="76" font-family="{FONT}" font-size="13" font-weight="700" fill="#1e293b">'
        "A. Preprocessing Ablation (&#916; vs. Full Pipeline)</text>"
    )

    # Compare % change or raw metric drop when removing each component
    abl_rows = [
        ("No MissingFlags", "No MissingIndicator"),
        ("No Winsorize", "No Winsorization"),
        ("No Yeo-Johnson", "No Yeo-Johnson"),
        ("Scaler Only", "Scaler Only (No Win/YJ)"),
    ]
    # Compute drops: for Ridge R2 (positive = worse when removed), for RBF & GBDT ROC-AUC (positive = worse when removed)
    r2_base = prep_abl["regression_ridge_with_sofa_def"]["Full Pipeline"]["r2_mean"]
    rbf_base = prep_abl["classification_rbf_svm"]["Full Pipeline"]["roc_auc_mean"]
    gbdt_base = prep_abl["classification_gbdt"]["Full Pipeline"]["roc_auc_mean"]

    xmin_a, xmax_a = -0.055, 0.015
    def map_xa(v: float) -> float:
        return ax0 + (max(xmin_a, min(xmax_a, v)) - xmin_a) / (xmax_a - xmin_a) * aw
    zx_a = map_xa(0.0)

    for tk in [-0.05, -0.04, -0.03, -0.02, -0.01, 0.00, 0.01]:
        xx = map_xa(tk)
        col = "#334155" if abs(tk) < 1e-9 else "#e2e8f0"
        parts.append(f'<line x1="{xx:.1f}" y1="{ay0}" x2="{xx:.1f}" y2="{ay0+ah}" stroke="{col}" stroke-width="1.1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ay0+ah+16}" text-anchor="middle" font-family="{FONT}" font-size="9.5" fill="#475569">{tk:+.2f}</text>')
    parts.append(f'<line x1="{ax0}" y1="{ay0+ah}" x2="{ax0+aw}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<text x="{ax0+aw/2}" y="{ay0+ah+34}" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="600" fill="#334155">Metric Change vs. Full Pipeline (&#8592; Worse)</text>')

    grp_h = ah / len(abl_rows)
    bar_h = 13
    for gi, (short_lbl, key) in enumerate(abl_rows):
        gy = ay0 + gi * grp_h + grp_h / 2
        parts.append(f'<text x="{ax0-10}" y="{gy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" font-weight="600" fill="#1e293b">{esc(short_lbl)}</text>')
        deltas = [
            (prep_abl["regression_ridge_with_sofa_def"][key]["r2_mean"] - r2_base, "#d97706"),
            (prep_abl["classification_rbf_svm"][key]["roc_auc_mean"] - rbf_base, "#2563eb"),
            (prep_abl["classification_gbdt"][key]["roc_auc_mean"] - gbdt_base, "#059669"),
        ]
        for bi, (dv, col) in enumerate(deltas):
            by = gy - 21 + bi * (bar_h + 2)
            x_end = map_xa(dv)
            rx = min(zx_a, x_end)
            rw_b = max(2.0, abs(x_end - zx_a))
            parts.append(f'<rect x="{rx:.1f}" y="{by:.1f}" width="{rw_b:.1f}" height="{bar_h}" rx="2" fill="{col}" fill-opacity="0.88"/>')
            tx = rx - 4 if dv < 0 else rx + rw_b + 4
            anc = "end" if dv < 0 else "start"
            parts.append(f'<text x="{tx:.1f}" y="{by+10:.1f}" text-anchor="{anc}" font-family="{FONT}" font-size="8.8" font-weight="600" fill="#1e293b">{dv:+.4f}</text>')

    # Legend under Panel A1
    for i, (lbl, col) in enumerate([("Ridge R\u00b2", "#d97706"), ("RBF AUC", "#2563eb"), ("GBDT AUC", "#059669")]):
        lx = ax0 + i * 95
        parts.append(f'<rect x="{lx}" y="{ay0+ah+45}" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx+14}" y="{ay0+ah+54}" font-family="{FONT}" font-size="10" font-weight="600" fill="#1e293b">{lbl}</text>')

    # ---------------- PANEL B (Top Right): Class-Weight Imbalance Ablation ----------------
    bx0, by0, bw, bh = 528, 92, 298, 260
    parts.append(
        f'<text x="{bx0-12}" y="76" font-family="{FONT}" font-size="13" font-weight="700" fill="#1e293b">'
        "B. Class-Weight Ablation (Balanced vs. Unweighted)</text>"
    )
    ymin_b, ymax_b = 0.0, 1.0
    def map_yb(v: float) -> float:
        return by0 + bh - v * bh
    for tk in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = map_yb(tk)
        parts.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx0+bw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'<text x="{bx0-7}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" fill="#475569">{tk:.1f}</text>')
    parts.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0+bh}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<line x1="{bx0}" y1="{by0+bh}" x2="{bx0+bw}" y2="{by0+bh}" stroke="#334155" stroke-width="1.2"/>')

    # Show RBF SVM & GBDT sensitivity, balanced_acc, accuracy for Balanced vs Unweighted
    cw_metrics = [("sensitivity", "Sensitivity"), ("balanced_acc", "Bal. Acc."), ("mcc", "MCC"), ("accuracy", "Accuracy")]
    gwb = bw / len(cw_metrics)
    bwb = 14
    for gi, (mk, ml) in enumerate(cw_metrics):
        gxc = bx0 + (gi + 0.5) * gwb
        parts.append(f'<text x="{gxc:.1f}" y="{by0+bh+16}" text-anchor="middle" font-family="{FONT}" font-size="10" font-weight="600" fill="#1e293b">{ml}</text>')
        vals = [
            (cw_abl["SVM (RBF)"]["balanced"][mk], "#2563eb"),
            (cw_abl["SVM (RBF)"]["unweighted"][mk], "#93c5fd"),
            (cw_abl["GBDT (HistGB)"]["balanced"][mk], "#059669"),
            (cw_abl["GBDT (HistGB)"]["unweighted"][mk], "#6ee7b7"),
        ]
        sx = gxc - (4 * bwb + 3 * 2) / 2
        for bi, (v, col) in enumerate(vals):
            bx = sx + bi * (bwb + 2)
            by = map_yb(v)
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bwb}" height="{(by0+bh)-by:.1f}" rx="1.8" fill="{col}"/>')

    # Legend under Panel B
    for i, (lbl, col) in enumerate([("RBF Bal.", "#2563eb"), ("RBF Unw.", "#93c5fd"), ("GBDT Bal.", "#059669"), ("GBDT Unw.", "#6ee7b7")]):
        lx = bx0 + (i % 2) * 145
        ly = by0 + bh + 38 + (i // 2) * 15
        parts.append(f'<rect x="{lx}" y="{ly-8}" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx+14}" y="{ly+1}" font-family="{FONT}" font-size="9.8" font-weight="600" fill="#1e293b">{lbl}</text>')

    # ---------------- PANEL C (Bottom): Cross-Model Permutation Feature Importance ----------------
    rbf_imp = {d["feature"]: d["importance_mean"] for d in svm_data["model_inspection"]["rbf_top_permutation_importance"]}
    gbdt_imp = {d["feature"]: d["importance_mean"] for d in gbdt_data["model_inspection"]["top_permutation_importance"]}
    union_feats = list(dict.fromkeys(list(gbdt_imp.keys())[:10] + list(rbf_imp.keys())[:10]))
    union_feats.sort(key=lambda f: max(gbdt_imp.get(f, 0.0), rbf_imp.get(f, 0.0)), reverse=True)
    top_feats = union_feats[:10]

    cx0, cy0, cw, ch = 175, 456, 625, 345
    parts.append(
        f'<text x="38" y="438" font-family="{FONT}" font-size="13.8" font-weight="700" fill="#1e293b">'
        "C. Model Inspection: Top Held-Out Permutation Feature Importance (5-Fold Dev CV &#916;ROC-AUC)</text>"
    )
    max_imp = max(max(rbf_imp.get(f, 0.0), gbdt_imp.get(f, 0.0)) for f in top_feats)
    xmax_c = float(np.ceil((max_imp + 0.005) * 100) / 100)
    def map_xc(v: float) -> float:
        return cx0 + max(0.0, v) / xmax_c * cw

    for tk in np.linspace(0.0, xmax_c, 6):
        xx = map_xc(float(tk))
        parts.append(f'<line x1="{xx:.1f}" y1="{cy0}" x2="{xx:.1f}" y2="{cy0+ch}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{cy0+ch+18}" text-anchor="middle" font-family="{FONT}" font-size="10.8" fill="#475569">{tk:.3f}</text>')
    parts.append(f'<line x1="{cx0}" y1="{cy0}" x2="{cx0}" y2="{cy0+ch}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(f'<line x1="{cx0}" y1="{cy0+ch}" x2="{cx0+cw}" y2="{cy0+ch}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(f'<text x="{cx0+cw/2}" y="{cy0+ch+40}" text-anchor="middle" font-family="{FONT}" font-size="11.8" font-weight="600" fill="#334155">Mean Held-Out ROC-AUC Drop When Feature Permuted</text>')

    rhc = ch / len(top_feats)
    for idx, fn in enumerate(top_feats):
        ry = cy0 + idx * rhc + rhc / 2
        rv, gv = rbf_imp.get(fn, 0.0), gbdt_imp.get(fn, 0.0)
        parts.append(f'<text x="{cx0-10}" y="{ry+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11.2" font-weight="500" fill="#1e293b">{esc(fn)}</text>')
        w_g = max(2.0, map_xc(gv) - cx0) if gv > 0 else 0
        w_r = max(2.0, map_xc(rv) - cx0) if rv > 0 else 0
        if w_g > 0:
            parts.append(f'<rect x="{cx0}" y="{ry-10.5:.1f}" width="{w_g:.1f}" height="9.5" rx="2" fill="#059669" fill-opacity="0.88"/>')
            parts.append(f'<text x="{cx0+w_g+5:.1f}" y="{ry-2.5:.1f}" font-family="{FONT}" font-size="9.5" font-weight="600" fill="#047857">{gv:.4f}</text>')
        if w_r > 0:
            parts.append(f'<rect x="{cx0}" y="{ry+1:.1f}" width="{w_r:.1f}" height="9.5" rx="2" fill="#2563eb" fill-opacity="0.86"/>')
            parts.append(f'<text x="{cx0+w_r+5:.1f}" y="{ry+9:.1f}" font-family="{FONT}" font-size="9.5" font-weight="600" fill="#1d4ed8">{rv:.4f}</text>')

    parts.append(
        f'<rect x="{cx0+cw-195}" y="{cy0+ch-60}" width="186" height="50" rx="6" fill="#ffffff" stroke="#cbd5e1"/>'
        f'<rect x="{cx0+cw-183}" y="{cy0+ch-48}" width="13" height="9" rx="2" fill="#059669"/>'
        f'<text x="{cx0+cw-163}" y="{cy0+ch-40}" font-family="{FONT}" font-size="11" fill="#1e293b">GBDT (HistGB)</text>'
        f'<rect x="{cx0+cw-183}" y="{cy0+ch-29}" width="13" height="9" rx="2" fill="#2563eb"/>'
        f'<text x="{cx0+cw-163}" y="{cy0+ch-21}" font-family="{FONT}" font-size="11" fill="#1e293b">SVM (RBF)</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)


# ==============================================================================
# FIGURE 7: SOFA-Domain Exclusion & Clinical Cost/Invasiveness Tier Analysis
# ==============================================================================
def build_fig7_feature_tiers_and_sofa_exclusion(tier_data: dict) -> str:
    W, H = 860, 860
    exp_a = tier_data["experiment_a_sofa_exclusion"]
    exp_b = tier_data["experiment_b_cost_tiers"]

    model_order = ["SVM (Linear)", "SVM (RBF)", "GBDT (HistGB)", "Ensemble (RBF+GBDT)"]
    colors = {
        "SVM (Linear)": "#64748b",
        "SVM (RBF)": "#2563eb",
        "GBDT (HistGB)": "#059669",
        "Ensemble (RBF+GBDT)": "#7c3aed",
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="30" text-anchor="middle" font-family="{FONT}" font-size="18" font-weight="700" fill="#0f172a">'
        "Mortality Classification: SOFA-Domain Exclusion &amp; Clinical Cost Tiers</text>",
        f'<text x="{W/2}" y="49" text-anchor="middle" font-family="{FONT}" font-size="11.8" fill="#475569">'
        f"10-fold nested CV on dev set (n = {tier_data['n_dev']:,}); ranks defined in data/feature_cost_invasiveness.csv (test sealed)</text>",
    ]

    # ---------------- PANEL A1 (Top Left): SOFA-Exclusion ROC-AUC ----------------
    a_specs = [
        ("All 117 Raw Features", "All 117\nRaw"),
        ("No SOFA-Defining (91 raw)", "No SOFA-Def.\n(91 raw)"),
        ("SOFA-Lasso Selected Non-Def.", "SOFA-Lasso\nSurrogates"),
        ("Strict Indirect (68 raw)", "Strict Ind.\n(68 raw)"),
    ]
    ax0, ay0, aw, ah = 66, 94, 368, 225
    parts.append(
        f'<text x="{ax0}" y="78" font-family="{FONT}" font-size="13" font-weight="700" fill="#1e293b">'
        "A. SOFA-Domain Exclusion: ROC-AUC</text>"
    )
    ymin_a, ymax_a = 0.72, 0.90
    def map_ya(v: float) -> float:
        return ay0 + ah - (max(ymin_a, min(ymax_a, v)) - ymin_a) / (ymax_a - ymin_a) * ah

    for tk in [0.72, 0.76, 0.80, 0.84, 0.88]:
        yy = map_ya(tk)
        parts.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0+aw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'<text x="{ax0-7}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" fill="#475569">{tk:.2f}</text>')
    parts.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<line x1="{ax0}" y1="{ay0+ah}" x2="{ax0+aw}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.2"/>')

    gw = aw / len(a_specs)
    bw_bar, bgap = 16, 3
    tot_bw = len(model_order) * bw_bar + (len(model_order) - 1) * bgap
    for gi, (akey, albl) in enumerate(a_specs):
        gxc = ax0 + (gi + 0.5) * gw
        sx = gxc - tot_bw / 2
        lines = albl.split("\n")
        parts.append(f'<text x="{gxc:.1f}" y="{ay0+ah+15}" text-anchor="middle" font-family="{FONT}" font-size="9.8" font-weight="600" fill="#1e293b">{esc(lines[0])}</text>')
        parts.append(f'<text x="{gxc:.1f}" y="{ay0+ah+27}" text-anchor="middle" font-family="{FONT}" font-size="9.2" fill="#475569">{esc(lines[1])}</text>')
        for mi, mn in enumerate(model_order):
            s = exp_a[akey]["models"][mn]["roc_auc"]
            bx = sx + mi * (bw_bar + bgap)
            by = map_ya(s["mean"])
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw_bar}" height="{(ay0+ah)-by:.1f}" rx="2" fill="{colors[mn]}" fill-opacity="0.88"/>')
            yt, yb = map_ya(s["mean"] + s["std"]), map_ya(s["mean"] - s["std"])
            cx = bx + bw_bar / 2
            parts.append(f'<line x1="{cx:.1f}" y1="{yt:.1f}" x2="{cx:.1f}" y2="{yb:.1f}" stroke="#0f172a" stroke-width="1.0"/>')
            if mn == "Ensemble (RBF+GBDT)":
                parts.append(f'<text x="{cx:.1f}" y="{yt-4:.1f}" text-anchor="middle" font-family="{FONT}" font-size="8.6" font-weight="700" fill="#5b21b6">{s["mean"]:.3f}</text>')

    # ---------------- PANEL A2 (Top Right): SOFA-Exclusion PR-AUC ----------------
    rx0, ry0, rw, rh = 478, 94, 348, 225
    parts.append(
        f'<text x="{rx0}" y="78" font-family="{FONT}" font-size="13" font-weight="700" fill="#1e293b">'
        "B. SOFA-Domain Exclusion: PR-AUC</text>"
    )
    ymin_r, ymax_r = 0.25, 0.62
    def map_yr(v: float) -> float:
        return ry0 + rh - (max(ymin_r, min(ymax_r, v)) - ymin_r) / (ymax_r - ymin_r) * rh

    for tk in [0.25, 0.35, 0.45, 0.55]:
        yy = map_yr(tk)
        parts.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'<text x="{rx0-7}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" fill="#475569">{tk:.2f}</text>')
    parts.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rh}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" stroke="#334155" stroke-width="1.2"/>')

    gw_r = rw / len(a_specs)
    bw_r, gap_r = 15, 2.5
    tot_br = len(model_order) * bw_r + (len(model_order) - 1) * gap_r
    for gi, (akey, albl) in enumerate(a_specs):
        gxc = rx0 + (gi + 0.5) * gw_r
        sx = gxc - tot_br / 2
        lines = albl.split("\n")
        parts.append(f'<text x="{gxc:.1f}" y="{ry0+rh+15}" text-anchor="middle" font-family="{FONT}" font-size="9.8" font-weight="600" fill="#1e293b">{esc(lines[0])}</text>')
        parts.append(f'<text x="{gxc:.1f}" y="{ry0+rh+27}" text-anchor="middle" font-family="{FONT}" font-size="9.2" fill="#475569">{esc(lines[1])}</text>')
        for mi, mn in enumerate(model_order):
            s = exp_a[akey]["models"][mn]["pr_auc"]
            bx = sx + mi * (bw_r + gap_r)
            by = map_yr(s["mean"])
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw_r}" height="{(ry0+rh)-by:.1f}" rx="2" fill="{colors[mn]}" fill-opacity="0.88"/>')
            yt, yb = map_yr(s["mean"] + s["std"]), map_yr(s["mean"] - s["std"])
            cx = bx + bw_r / 2
            parts.append(f'<line x1="{cx:.1f}" y1="{yt:.1f}" x2="{cx:.1f}" y2="{yb:.1f}" stroke="#0f172a" stroke-width="1.0"/>')
            if mn == "Ensemble (RBF+GBDT)":
                parts.append(f'<text x="{cx:.1f}" y="{yt-4:.1f}" text-anchor="middle" font-family="{FONT}" font-size="8.6" font-weight="700" fill="#5b21b6">{s["mean"]:.3f}</text>')

    # Shared legend under Panels A & B
    ly = ay0 + ah + 47
    for idx, mn in enumerate(model_order):
        lx = 115 + idx * 165
        parts.append(f'<rect x="{lx}" y="{ly-9}" width="11" height="11" rx="2" fill="{colors[mn]}"/>')
        parts.append(f'<text x="{lx+15}" y="{ly}" font-family="{FONT}" font-size="10.8" font-weight="600" fill="#1e293b">{esc(mn)}</text>')

    # ---------------- PANEL C (Bottom): Cumulative Clinical Cost / Invasiveness Tier Curve ----------------
    tier_specs = [
        ("Rank <= 1: Bedside Non-Invasive", "Rank <= 1\nBedside Only\n(45 raw / 40 kept)"),
        ("Rank <= 2: + Routine Venous Labs", "Rank <= 2\n+ Routine BMP/CBC\n(68 raw / 63 kept)"),
        ("Rank <= 3: + Specialized Labs (Lactate)", "Rank <= 3\n+ Lactate/Targeted\n(86 raw / 65 kept)"),
        ("Rank <= 4: All 117 (+ Arterial/ABG/Vent)", "Rank <= 4\n+ Arterial/ABG/Vent\n(117 raw / 91 kept)"),
    ]
    cx0, cy0, cw, ch = 82, 428, 708, 338
    parts.append(
        f'<text x="42" y="408" font-family="{FONT}" font-size="13.8" font-weight="700" fill="#1e293b">'
        "C. Cumulative Clinical Cost &amp; Invasiveness Tiers: ROC-AUC (solid) &amp; PR-AUC (dashed)</text>"
    )
    ymin_c, ymax_c = 0.35, 0.90
    def map_xc(idx: int) -> float:
        return cx0 + 52 + idx * ((cw - 104) / (len(tier_specs) - 1))
    def map_yc(v: float) -> float:
        return cy0 + ch - (max(ymin_c, min(ymax_c, v)) - ymin_c) / (ymax_c - ymin_c) * ch

    for tk in [0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
        yy = map_yc(tk)
        parts.append(f'<line x1="{cx0}" y1="{yy:.1f}" x2="{cx0+cw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{cx0-9}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.8" fill="#475569">{tk:.2f}</text>')
    for idx, (_, tlbl) in enumerate(tier_specs):
        xx = map_xc(idx)
        parts.append(f'<line x1="{xx:.1f}" y1="{cy0}" x2="{xx:.1f}" y2="{cy0+ch}" stroke="#f1f5f9" stroke-width="1"/>')
        lns = tlbl.split("\n")
        parts.append(f'<text x="{xx:.1f}" y="{cy0+ch+17}" text-anchor="middle" font-family="{FONT}" font-size="10.8" font-weight="700" fill="#1e293b">{esc(lns[0])}</text>')
        parts.append(f'<text x="{xx:.1f}" y="{cy0+ch+31}" text-anchor="middle" font-family="{FONT}" font-size="9.8" fill="#334155">{esc(lns[1])}</text>')
        parts.append(f'<text x="{xx:.1f}" y="{cy0+ch+44}" text-anchor="middle" font-family="{FONT}" font-size="9.2" fill="#64748b">{esc(lns[2])}</text>')

    parts.append(f'<line x1="{cx0}" y1="{cy0}" x2="{cx0}" y2="{cy0+ch}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(f'<line x1="{cx0}" y1="{cy0+ch}" x2="{cx0+cw}" y2="{cy0+ch}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(f'<text x="26" y="{cy0+ch/2}" text-anchor="middle" font-family="{FONT}" font-size="11.8" font-weight="600" fill="#334155" transform="rotate(-90 26 {cy0+ch/2})">10-Fold Nested CV Score</text>')
    parts.append(f'<text x="{cx0+cw/2}" y="{cy0+ch+66}" text-anchor="middle" font-family="{FONT}" font-size="11.8" font-weight="600" fill="#334155">Cumulative Clinical Acquisition Cost / Invasiveness Tier (Least &#8594; Most Invasive)</text>')

    for mn in model_order:
        col = colors[mn]
        roc_pts = []
        pr_pts = []
        for idx, (tkey, _) in enumerate(tier_specs):
            roc_v = exp_b[tkey]["models"][mn]["roc_auc"]["mean"]
            pr_v = exp_b[tkey]["models"][mn]["pr_auc"]["mean"]
            roc_pts.append((map_xc(idx), map_yc(roc_v), roc_v))
            pr_pts.append((map_xc(idx), map_yc(pr_v), pr_v))
        sw = "2.8" if mn == "Ensemble (RBF+GBDT)" else "2.0"
        parts.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _ in roc_pts)}" fill="none" stroke="{col}" stroke-width="{sw}"/>')
        parts.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pr_pts)}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-dasharray="5,3"/>')
        for x, y, v in roc_pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
            if mn == "Ensemble (RBF+GBDT)":
                parts.append(f'<text x="{x:.1f}" y="{y-10:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10" font-weight="700" fill="#5b21b6">{v:.4f}</text>')
        for x, y, v in pr_pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="#ffffff" stroke="{col}" stroke-width="2"/>')
            if mn == "Ensemble (RBF+GBDT)":
                parts.append(f'<text x="{x:.1f}" y="{y-9:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.8" font-weight="700" fill="#5b21b6">{v:.4f}</text>')

    # Legend in middle open space between ROC-AUC (~0.80-0.86) and PR-AUC (~0.40-0.54)
    parts.append(
        f'<rect x="{cx0+cw-255}" y="{cy0+112}" width="245" height="58" rx="6" fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e1"/>'
        f'<line x1="{cx0+cw-244}" y1="{cy0+130}" x2="{cx0+cw-218}" y2="{cy0+130}" stroke="#334155" stroke-width="2.4"/>'
        f'<text x="{cx0+cw-210}" y="{cy0+134}" font-family="{FONT}" font-size="10.5" fill="#1e293b">Solid lines: ROC-AUC (top group)</text>'
        f'<line x1="{cx0+cw-244}" y1="{cy0+151}" x2="{cx0+cw-218}" y2="{cy0+151}" stroke="#334155" stroke-width="2.2" stroke-dasharray="5,3"/>'
        f'<text x="{cx0+cw-210}" y="{cy0+155}" font-family="{FONT}" font-size="10.5" fill="#1e293b">Dashed lines: PR-AUC (bottom group)</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    reg_data = json.loads((RESULTS_DIR / "regression_results.json").read_text())
    svm_data = json.loads((RESULTS_DIR / "svm_results.json").read_text())
    gbdt_data = json.loads((RESULTS_DIR / "gbdt_results.json").read_text())
    comp_data = json.loads((RESULTS_DIR / "comparison_and_ablations.json").read_text())

    outputs = {
        "fig1_eda_and_preprocessing.svg": build_fig1_eda_and_preprocessing(),
        "fig2_sofa_regression_and_leakage.svg": build_fig2_sofa_regression_and_leakage(reg_data),
        "fig3_svm_optimization.svg": build_fig3_svm_optimization(svm_data),
        "fig4_gbdt_optimization.svg": build_fig4_gbdt_optimization(gbdt_data),
        "fig5_classification_performance.svg": build_fig5_classification_performance(svm_data, gbdt_data, comp_data),
        "fig6_ablations_and_importance.svg": build_fig6_ablations_and_importance(svm_data, gbdt_data, comp_data),
    }

    tier_path = RESULTS_DIR / "feature_tier_and_sofa_results.json"
    if tier_path.exists():
        tier_data = json.loads(tier_path.read_text())
        outputs["fig7_feature_tiers_and_sofa_exclusion.svg"] = build_fig7_feature_tiers_and_sofa_exclusion(tier_data)

    for fname, content in outputs.items():
        (FIGURES_DIR / fname).write_text(content)
        print(f"Wrote figures/{fname}")


if __name__ == "__main__":
    main()
