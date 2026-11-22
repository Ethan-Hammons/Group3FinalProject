"""
Generate clean SVG figures for the Progress Report using pure Python
(no matplotlib dependency required). Designed in an 860x860 two-panel stacked
layout so both SVG and macOS QuickLook PNG exports render without clipping.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from preprocess import BINARY_COLS, build_preprocessor, load_regression_splits


RESULTS_PATH = Path("results/regression_results.json")
FIGURES_DIR = Path("figures")
FONT = "-apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif"


def esc(text: str) -> str:
    return html.escape(str(text))


def build_fig1_regularization_comparison(results: dict) -> str:
    """Two-panel figure: SOFA Nested CV metrics + Lasso Regularization Path."""
    W, H = 860, 860
    models = results["models"]
    path = results["regularization_path"]

    model_order = ["OLS (Unreg.)", "L2 (Ridge)", "L1 (Lasso)", "ElasticNet"]
    colors = {
        "OLS (Unreg.)": "#64748b",
        "L2 (Ridge)": "#2563eb",
        "L1 (Lasso)": "#059669",
        "ElasticNet": "#d97706",
    }

    total_feats = int(round(models["L2 (Ridge)"]["total_features_mean"]))
    n_dev = results["n_dev"]
    n_test = results["n_test_sealed"]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="34" text-anchor="middle" font-family="{FONT}" font-size="18.5" font-weight="700" fill="#0f172a">'
        "SOFA Linear Regression Regularization Comparison (10-Fold Nested CV)</text>",
        f'<text x="{W/2}" y="54" text-anchor="middle" font-family="{FONT}" font-size="12" fill="#475569">'
        f"Dev set n = {n_dev:,} (SAPS-I excluded, missing SOFA dropped); 20% test set (n = {n_test:,}) held out</text>",
    ]

    # ---------------- PANEL A1 (Top Left): RMSE & MAE ----------------
    ax0, ay0, aw, ah = 82, 108, 415, 255
    parts.append(
        f'<text x="{ax0}" y="88" font-family="{FONT}" font-size="14" font-weight="700" fill="#1e293b">'
        "A. Prediction Error: RMSE &amp; MAE (Lower is Better)</text>"
    )

    err_metrics = [("rmse", "RMSE (SOFA pts)"), ("mae", "MAE (SOFA pts)")]
    ymin_e, ymax_e = 1.2, 2.2

    def map_ye(val: float) -> float:
        clamped = max(ymin_e, min(ymax_e, val))
        return ay0 + ah - (clamped - ymin_e) / (ymax_e - ymin_e) * ah

    for tick in [1.2, 1.4, 1.6, 1.8, 2.0, 2.2]:
        yy = map_ye(tick)
        parts.append(
            f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0+aw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{ax0-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11.5" fill="#475569">{tick:.1f}</text>'
        )

    parts.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(f'<line x1="{ax0}" y1="{ay0+ah}" x2="{ax0+aw}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(
        f'<text x="28" y="{ay0+ah/2}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#334155" '
        f'transform="rotate(-90 28 {ay0+ah/2})">Error (SOFA Points)</text>'
    )

    group_w = aw / len(err_metrics)
    bar_w, gap = 34, 7
    total_bw = len(model_order) * bar_w + (len(model_order) - 1) * gap

    for gi, (mkey, mlabel) in enumerate(err_metrics):
        gx_c = ax0 + (gi + 0.5) * group_w
        sx = gx_c - total_bw / 2
        parts.append(
            f'<text x="{gx_c:.1f}" y="{ay0+ah+22}" text-anchor="middle" font-family="{FONT}" font-size="12.5" font-weight="600" fill="#1e293b">{esc(mlabel)}</text>'
        )
        for mi, mname in enumerate(model_order):
            mean = models[mname]["summary"][mkey]["mean"]
            sd = models[mname]["summary"][mkey]["std"]
            bx = sx + mi * (bar_w + gap)
            by = map_ye(mean)
            col = colors[mname]
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{(ay0+ah)-by:.1f}" rx="3" fill="{col}" fill-opacity="0.88"/>'
            )
            ey_top, ey_bot = map_ye(mean + sd), map_ye(mean - sd)
            ecx = bx + bar_w / 2
            parts.append(f'<line x1="{ecx:.1f}" y1="{ey_top:.1f}" x2="{ecx:.1f}" y2="{ey_bot:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
            parts.append(f'<line x1="{ecx-4.5:.1f}" y1="{ey_top:.1f}" x2="{ecx+4.5:.1f}" y2="{ey_top:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
            parts.append(f'<line x1="{ecx-4.5:.1f}" y1="{ey_bot:.1f}" x2="{ecx+4.5:.1f}" y2="{ey_bot:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
            parts.append(
                f'<text x="{ecx:.1f}" y="{ey_top-6:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.8" font-weight="600" fill="#1e293b">{mean:.3f}</text>'
            )

    # ---------------- PANEL A2 (Top Right): R^2 ----------------
    rx0, ry0, rw, rh = 568, 108, 240, 255
    parts.append(
        f'<text x="{rx0}" y="88" font-family="{FONT}" font-size="14" font-weight="700" fill="#1e293b">'
        "B. Explained Variance (R&#178;)</text>"
    )
    ymin_r, ymax_r = 0.70, 0.82

    def map_yr(val: float) -> float:
        clamped = max(ymin_r, min(ymax_r, val))
        return ry0 + rh - (clamped - ymin_r) / (ymax_r - ymin_r) * rh

    for tick in [0.70, 0.73, 0.76, 0.79, 0.82]:
        yy = map_yr(tick)
        parts.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(
            f'<text x="{rx0-8}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11.5" fill="#475569">{tick:.2f}</text>'
        )

    parts.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rh}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(
        f'<text x="{rx0+rw/2:.1f}" y="{ry0+rh+22}" text-anchor="middle" font-family="{FONT}" font-size="12.5" font-weight="600" fill="#1e293b">R&#178; (Higher is Better)</text>'
    )

    bar_wr, gap_r = 38, 12
    total_bwr = len(model_order) * bar_wr + (len(model_order) - 1) * gap_r
    sx_r = rx0 + (rw - total_bwr) / 2
    for mi, mname in enumerate(model_order):
        mean = models[mname]["summary"]["r2"]["mean"]
        sd = models[mname]["summary"]["r2"]["std"]
        bx = sx_r + mi * (bar_wr + gap_r)
        by = map_yr(mean)
        col = colors[mname]
        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_wr}" height="{(ry0+rh)-by:.1f}" rx="3" fill="{col}" fill-opacity="0.88"/>'
        )
        ey_top, ey_bot = map_yr(mean + sd), map_yr(mean - sd)
        ecx = bx + bar_wr / 2
        parts.append(f'<line x1="{ecx:.1f}" y1="{ey_top:.1f}" x2="{ecx:.1f}" y2="{ey_bot:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
        parts.append(f'<line x1="{ecx-4.5:.1f}" y1="{ey_top:.1f}" x2="{ecx+4.5:.1f}" y2="{ey_top:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
        parts.append(f'<line x1="{ecx-4.5:.1f}" y1="{ey_bot:.1f}" x2="{ecx+4.5:.1f}" y2="{ey_bot:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
        parts.append(
            f'<text x="{ecx:.1f}" y="{ey_top-6:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.8" font-weight="600" fill="#1e293b">{mean:.3f}</text>'
        )

    # Shared Legend under top panels
    leg_y, leg_start = ay0 + ah + 52, 138
    for idx, mname in enumerate(model_order):
        lx = leg_start + idx * 155
        parts.append(
            f'<rect x="{lx}" y="{leg_y-10}" width="13" height="13" rx="2.5" fill="{colors[mname]}" fill-opacity="0.9"/>'
        )
        parts.append(
            f'<text x="{lx+19}" y="{leg_y+1}" font-family="{FONT}" font-size="12" font-weight="600" fill="#1e293b">{esc(mname)}</text>'
        )

    # ---------------- PANEL C (Bottom): Lasso Regularization Path ----------------
    bx0, by0, bw, bh = 82, 488, 695, 290
    parts.append(
        f'<text x="{bx0}" y="468" font-family="{FONT}" font-size="14" font-weight="700" fill="#1e293b">'
        "C. Regularization Path: Lasso 5-Fold CV RMSE &amp; Active Feature Count vs. Penalty &#945;</text>"
    )

    l_alphas = np.array(path["lasso_alphas"], dtype=float)
    log_a = np.log10(l_alphas)
    l_means = np.array([d["mean"] for d in path["lasso_rmse"]], dtype=float)
    l_stds = np.array([d["std"] for d in path["lasso_rmse"]], dtype=float)
    l_nz = np.array(path["lasso_nonzero"], dtype=float)

    best_ridge_rmse = min(d["mean"] for d in path["ridge_rmse"])
    ols_rmse = models["OLS (Unreg.)"]["summary"]["rmse"]["mean"]

    xmin, xmax = float(log_a.min()), float(log_a.max())
    ymin_b = max(1.75, float(np.floor((min(l_means.min(), best_ridge_rmse) - 0.08) * 10) / 10))
    ymax_b = min(4.3, float(np.ceil((l_means.max() + 0.15) * 5) / 5))
    max_feats = max(185.0, float(l_nz.max()) + 10.0)

    def map_xb(la: float) -> float:
        return bx0 + (la - xmin) / (xmax - xmin) * bw

    def map_yb(val: float) -> float:
        clamped = max(ymin_b, min(ymax_b, val))
        return by0 + bh - (clamped - ymin_b) / (ymax_b - ymin_b) * bh

    def map_yb_right(nf: float) -> float:
        return by0 + bh - (nf / max_feats) * bh

    for t in np.linspace(ymin_b, ymax_b, 6):
        yy = map_yb(float(t))
        parts.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx0+bw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(
            f'<text x="{bx0-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11.5" fill="#475569">{t:.2f}</text>'
        )

    for la_tick, lbl in [(-4, "1e-4"), (-3, "1e-3"), (-2, "0.01"), (-1, "0.1"), (0, "1"), (1, "10")]:
        xx = map_xb(float(la_tick))
        parts.append(f'<line x1="{xx:.1f}" y1="{by0}" x2="{xx:.1f}" y2="{by0+bh}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(
            f'<text x="{xx:.1f}" y="{by0+bh+20}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="#475569">{lbl}</text>'
        )

    for nf_tick in [0, 45, 90, 135, 180]:
        yy = map_yb_right(float(nf_tick))
        parts.append(
            f'<text x="{bx0+bw+10}" y="{yy+4:.1f}" text-anchor="start" font-family="{FONT}" font-size="11.5" fill="#7c3aed">{nf_tick}</text>'
        )

    parts.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0+bh}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(f'<line x1="{bx0}" y1="{by0+bh}" x2="{bx0+bw}" y2="{by0+bh}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(f'<line x1="{bx0+bw}" y1="{by0}" x2="{bx0+bw}" y2="{by0+bh}" stroke="#7c3aed" stroke-width="1.2" stroke-dasharray="3,3"/>')

    parts.append(
        f'<text x="{bx0+bw/2}" y="{by0+bh+44}" text-anchor="middle" font-family="{FONT}" font-size="12.5" font-weight="600" fill="#334155">'
        "Lasso Regularization Strength &#945; (log scale; larger &#945; = stronger shrinkage)</text>"
    )
    parts.append(
        f'<text x="28" y="{by0+bh/2}" text-anchor="middle" font-family="{FONT}" font-size="12.5" font-weight="600" fill="#334155" '
        f'transform="rotate(-90 28 {by0+bh/2})">5-Fold CV RMSE (SOFA pts)</text>'
    )
    parts.append(
        f'<text x="{bx0+bw+56}" y="{by0+bh/2}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#7c3aed" '
        f'transform="rotate(90 {bx0+bw+56} {by0+bh/2})">Lasso Non-Zero Features (of {total_feats})</text>'
    )

    # Best Ridge RMSE horizontal reference line
    yr_ref = map_yb(best_ridge_rmse)
    parts.append(
        f'<line x1="{bx0}" y1="{yr_ref:.1f}" x2="{bx0+bw}" y2="{yr_ref:.1f}" stroke="#2563eb" stroke-width="1.8" stroke-dasharray="5,4"/>'
    )

    # Shaded +/- 1 SD band for Lasso RMSE
    poly_l = [
        f"{map_xb(float(la)):.1f},{map_yb(float(m+s)):.1f}"
        for la, m, s in zip(log_a, l_means, l_stds)
    ] + [
        f"{map_xb(float(la)):.1f},{map_yb(float(m-s)):.1f}"
        for la, m, s in reversed(list(zip(log_a, l_means, l_stds)))
    ]
    parts.append(f'<polygon points="{" ".join(poly_l)}" fill="#059669" fill-opacity="0.14"/>')

    # Lasso active features curve (secondary axis)
    pts_nz = " ".join(
        f"{map_xb(float(la)):.1f},{map_yb_right(float(nf)):.1f}" for la, nf in zip(log_a, l_nz)
    )
    parts.append(
        f'<polyline points="{pts_nz}" fill="none" stroke="#7c3aed" stroke-width="2.2" stroke-dasharray="6,4" opacity="0.88"/>'
    )

    # Lasso RMSE curve
    pts_l = " ".join(
        f"{map_xb(float(la)):.1f},{map_yb(float(m)):.1f}" for la, m in zip(log_a, l_means)
    )
    parts.append(f'<polyline points="{pts_l}" fill="none" stroke="#059669" stroke-width="2.6"/>')
    for la, m in zip(log_a, l_means):
        parts.append(
            f'<circle cx="{map_xb(float(la)):.1f}" cy="{map_yb(float(m)):.1f}" r="4.2" fill="#059669" stroke="#ffffff" stroke-width="1.2"/>'
        )

    best_l_idx = int(np.argmin(l_means))
    bx_l, by_l = map_xb(float(log_a[best_l_idx])), map_yb(float(l_means[best_l_idx]))
    parts.append(f'<circle cx="{bx_l:.1f}" cy="{by_l:.1f}" r="7.5" fill="none" stroke="#047857" stroke-width="2"/>')
    parts.append(
        f'<text x="{bx_l:.1f}" y="{by_l-14:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="700" fill="#047857">'
        f"Lasso Min RMSE: {l_means[best_l_idx]:.3f} (&#945;={l_alphas[best_l_idx]:.3g}, {l_nz[best_l_idx]:.0f} feats)</text>"
    )

    # Legend in top-center open space
    lbx, lby = bx0 + 215, by0 + 14
    parts.append(
        f'<rect x="{lbx}" y="{lby}" width="250" height="82" rx="6" fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e1" stroke-width="1"/>'
    )
    parts.append(
        f'<line x1="{lbx+12}" y1="{lby+20}" x2="{lbx+36}" y2="{lby+20}" stroke="#059669" stroke-width="2.6"/>'
        f'<circle cx="{lbx+24}" cy="{lby+20}" r="3.5" fill="#059669"/>'
        f'<text x="{lbx+44}" y="{lby+24}" font-family="{FONT}" font-size="11.5" fill="#1e293b">Lasso 5-Fold RMSE (&#177;1 SD)</text>'
    )
    parts.append(
        f'<line x1="{lbx+12}" y1="{lby+42}" x2="{lbx+36}" y2="{lby+42}" stroke="#2563eb" stroke-width="2" stroke-dasharray="5,3"/>'
        f'<text x="{lbx+44}" y="{lby+46}" font-family="{FONT}" font-size="11.5" fill="#1d4ed8">Best Ridge RMSE ({best_ridge_rmse:.3f})</text>'
    )
    parts.append(
        f'<line x1="{lbx+12}" y1="{lby+64}" x2="{lbx+36}" y2="{lby+64}" stroke="#7c3aed" stroke-width="2.2" stroke-dasharray="5,3"/>'
        f'<text x="{lbx+44}" y="{lby+68}" font-family="{FONT}" font-size="11.5" fill="#7c3aed">Lasso Active Features</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)


def build_fig2_preprocessing_and_coefficients(results: dict) -> str:
    """Two-panel figure: Skewness correction + Top Learned Predictors of SOFA."""
    W, H = 860, 860

    X_dev, _, _, _ = load_regression_splits()
    prep = build_preprocessor()
    X_t = prep.fit_transform(X_dev)
    kept_cols = prep.named_steps["drop_sparse_cols"].kept_columns_
    cont_cols = [c for c in kept_cols if c not in BINARY_COLS]

    raw_skew = X_dev[cont_cols].skew().abs()
    post_skew = pd.DataFrame(X_t[:, : len(cont_cols)], columns=cont_cols).skew().abs()
    top_skew_cols = list(raw_skew.sort_values(ascending=False).head(8).index)

    insp = results["best_model_inspection"]
    top_pos = insp["top_positive"][:6]
    top_neg = insp["top_negative"][:6]
    coef_items = top_pos + list(reversed(top_neg))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="34" text-anchor="middle" font-family="{FONT}" font-size="18.5" font-weight="700" fill="#0f172a">'
        "Preprocessing Diagnostics &amp; Top Clinical Predictors of SOFA Score</text>",
        f'<text x="{W/2}" y="54" text-anchor="middle" font-family="{FONT}" font-size="12" fill="#475569">'
        f"Skewness correction: 35 &#8594; 0 features with |skew| &gt; 1.0 | "
        f"{esc(insp['model_name'])} (&#945; = {insp['chosen_alpha']:.3g}, {insp['n_nonzero_features']}/{insp['n_total_features']} active features)</text>",
    ]

    # ---------------- PANEL A: Skewness Before vs After ----------------
    ax0, ay0, aw, ah = 162, 108, 635, 250
    parts.append(
        f'<text x="42" y="86" font-family="{FONT}" font-size="14" font-weight="700" fill="#1e293b">'
        "A. Skewness Correction on Top Skewed Continuous Features (|Skewness| Before vs. After)</text>"
    )

    xmax_a = 9.0

    def map_xa(val: float) -> float:
        return ax0 + min(val, xmax_a) / xmax_a * aw

    for tick in [0, 2, 4, 6, 8]:
        xx = map_xa(float(tick))
        parts.append(f'<line x1="{xx:.1f}" y1="{ay0}" x2="{xx:.1f}" y2="{ay0+ah}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(
            f'<text x="{xx:.1f}" y="{ay0+ah+19}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="#475569">{tick}</text>'
        )

    x_thr = map_xa(1.0)
    parts.append(f'<line x1="{x_thr:.1f}" y1="{ay0}" x2="{x_thr:.1f}" y2="{ay0+ah}" stroke="#059669" stroke-width="1.4" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{x_thr:.1f}" y="{ay0-6}" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="700" fill="#059669">|skew| = 1.0</text>')

    parts.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(f'<line x1="{ax0}" y1="{ay0+ah}" x2="{ax0+aw}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(
        f'<text x="{ax0+aw/2}" y="{ay0+ah+40}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#334155">'
        "Absolute Skewness (|skew|; Height raw bar capped at 9.0, true raw |skew| = 37.7)</text>"
    )

    row_h = ah / len(top_skew_cols)
    for idx, col in enumerate(top_skew_cols):
        ry = ay0 + idx * row_h + row_h / 2
        rv, pv = float(raw_skew[col]), float(post_skew[col])
        parts.append(
            f'<text x="{ax0-10}" y="{ry+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11.5" font-weight="500" fill="#1e293b">{esc(col)}</text>'
        )
        w_raw = map_xa(rv) - ax0
        parts.append(f'<rect x="{ax0}" y="{ry-10.5:.1f}" width="{w_raw:.1f}" height="9.5" rx="2" fill="#ef4444" fill-opacity="0.78"/>')
        if rv > xmax_a:
            parts.append(
                f'<text x="{ax0+w_raw-8:.1f}" y="{ry-2.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" font-weight="700" fill="#ffffff">{rv:.2f} (11,220 cm artifact)</text>'
            )
        else:
            parts.append(
                f'<text x="{ax0+w_raw+6:.1f}" y="{ry-2.5:.1f}" text-anchor="start" font-family="{FONT}" font-size="10" font-weight="700" fill="#b91c1c">{rv:.2f}</text>'
            )
        w_post = max(2.5, map_xa(pv) - ax0)
        parts.append(f'<rect x="{ax0}" y="{ry+1:.1f}" width="{w_post:.1f}" height="9.5" rx="2" fill="#0d9488" fill-opacity="0.9"/>')
        parts.append(f'<text x="{ax0+w_post+6:.1f}" y="{ry+9:.1f}" font-family="{FONT}" font-size="10" font-weight="600" fill="#0f766e">{pv:.2f}</text>')

    parts.append(
        f'<rect x="{ax0+aw-210}" y="{ay0+ah-62}" width="202" height="52" rx="6" fill="#ffffff" stroke="#cbd5e1"/>'
        f'<rect x="{ax0+aw-198}" y="{ay0+ah-50}" width="13" height="10" rx="2" fill="#ef4444" fill-opacity="0.78"/>'
        f'<text x="{ax0+aw-178}" y="{ay0+ah-41}" font-family="{FONT}" font-size="11.5" fill="#1e293b">Raw training data</text>'
        f'<rect x="{ax0+aw-198}" y="{ay0+ah-30}" width="13" height="10" rx="2" fill="#0d9488" fill-opacity="0.9"/>'
        f'<text x="{ax0+aw-178}" y="{ay0+ah-21}" font-family="{FONT}" font-size="11.5" fill="#1e293b">After preprocessing</text>'
    )

    # ---------------- PANEL B: Top Learned SOFA Predictors ----------------
    bx0, by0, bw, bh = 185, 466, 612, 326
    parts.append(
        f'<text x="42" y="446" font-family="{FONT}" font-size="14" font-weight="700" fill="#1e293b">'
        f"B. Top Clinical Predictors of SOFA Score in {esc(insp['model_name'])} (SOFA Points per +1 SD / Binary Step)</text>"
    )

    min_c = min(item["coef"] for item in coef_items)
    max_c = max(item["coef"] for item in coef_items)
    pad = max(0.45, 0.32 * max(abs(min_c), abs(max_c)))
    xmin_b = round(min_c - pad, 1)
    xmax_b = round(max_c + pad, 1)

    def map_xb(val: float) -> float:
        return bx0 + (val - xmin_b) / (xmax_b - xmin_b) * bw

    zero_x = map_xb(0.0)

    step = 0.5 if (xmax_b - xmin_b) <= 4.0 else 1.0
    t_start = np.ceil(xmin_b / step) * step
    t_end = np.floor(xmax_b / step) * step
    for t in np.arange(t_start, t_end + 1e-6, step):
        xx = map_xb(float(t))
        stroke = "#334155" if abs(t) < 1e-6 else "#e2e8f0"
        sw = "1.5" if abs(t) < 1e-6 else "1"
        parts.append(f'<line x1="{xx:.1f}" y1="{by0}" x2="{xx:.1f}" y2="{by0+bh}" stroke="{stroke}" stroke-width="{sw}"/>')
        parts.append(
            f'<text x="{xx:.1f}" y="{by0+bh+20}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="#475569">{t:+.1f}</text>'
        )

    parts.append(f'<line x1="{bx0}" y1="{by0+bh}" x2="{bx0+bw}" y2="{by0+bh}" stroke="#334155" stroke-width="1.3"/>')
    parts.append(
        f'<text x="{bx0+bw/2}" y="{by0+bh+44}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#334155">'
        "Regression Coefficient in SOFA Points (&#8592; Lower Organ Failure | Higher Organ Failure &#8594;)</text>"
    )

    row_hb = bh / len(coef_items)
    for idx, item in enumerate(coef_items):
        ry = by0 + idx * row_hb + row_hb / 2
        val, fname = float(item["coef"]), item["feature"]
        parts.append(
            f'<text x="{bx0-12}" y="{ry+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11.5" font-weight="500" fill="#1e293b">{esc(fname)}</text>'
        )
        if val >= 0:
            rx, rw, fill = zero_x, map_xb(val) - zero_x, "#dc2626"
            lx, anchor, lcol = zero_x + rw + 6, "start", "#991b1b"
        else:
            rx, rw, fill = map_xb(val), zero_x - map_xb(val), "#2563eb"
            lx, anchor, lcol = rx - 6, "end", "#1e40af"

        parts.append(f'<rect x="{rx:.1f}" y="{ry-8.5:.1f}" width="{max(2.0, rw):.1f}" height="17" rx="2.5" fill="{fill}" fill-opacity="0.86"/>')
        parts.append(
            f'<text x="{lx:.1f}" y="{ry+4:.1f}" text-anchor="{anchor}" font-family="{FONT}" font-size="10.5" font-weight="600" fill="{lcol}">'
            f"{val:+.2f} pts</text>"
        )

    div_y = by0 + len(top_pos) * row_hb
    parts.append(f'<line x1="{bx0}" y1="{div_y:.1f}" x2="{bx0+bw}" y2="{div_y:.1f}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="4,3"/>')

    parts.append(
        f'<rect x="{bx0+14}" y="{by0+10}" width="160" height="24" rx="4" fill="#eff6ff" stroke="#bfdbfe"/>'
        f'<text x="{bx0+94}" y="{by0+26}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="700" fill="#1d4ed8">Lower SOFA Score</text>'
        f'<rect x="{zero_x+12:.1f}" y="{by0+bh-34}" width="146" height="24" rx="4" fill="#fef2f2" stroke="#fecaca"/>'
        f'<text x="{zero_x+85:.1f}" y="{by0+bh-18}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="700" fill="#b91c1c">Higher SOFA Score</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"{RESULTS_PATH} not found. Run `.venv/bin/python regression.py` first."
        )

    FIGURES_DIR.mkdir(exist_ok=True)
    results = json.loads(RESULTS_PATH.read_text())

    (FIGURES_DIR / "fig1_regularization_comparison.svg").write_text(
        build_fig1_regularization_comparison(results)
    )
    (FIGURES_DIR / "fig2_preprocessing_and_coefficients.svg").write_text(
        build_fig2_preprocessing_and_coefficients(results)
    )
    print("Wrote updated figures/fig1_regularization_comparison.svg and figures/fig2_preprocessing_and_coefficients.svg")


if __name__ == "__main__":
    main()
