"""
Generate publication-quality SVG figures for the Progress Report using pure
Python (no matplotlib dependency required). Designed in a 860x860 two-panel
stacked layout so both SVG and macOS QuickLook PNG exports render cleanly with
zero clipping and fit naturally into portrait report pages.

Figures produced:
  1. figures/fig1_regularization_comparison.svg (+ .png)
       - Panel A: 10-Fold Nested Stratified CV performance across
         Unregularized, L2 (Ridge), L1 (Lasso), and ElasticNet Logistic Regression
         (ROC-AUC, PR-AUC, MCC, Balanced Accuracy; mean +/- SD).
       - Panel B: Regularization path (5-Fold CV ROC-AUC vs. C for L2 & L1,
         plus L1 active non-zero feature count on secondary axis).
  2. figures/fig2_preprocessing_and_coefficients.svg (+ .png)
       - Panel A: Skewness reduction (|skew|) for top 10 skewed clinical features
         before vs. after sanitization + Winsorization + selective Yeo-Johnson.
       - Panel B: Top learned standardized log-odds coefficients (risk vs.
         protective clinical factors) from the best regularized model (Lones Sec 6.5).
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from preprocess import (
    build_preprocessor,
    filter_sparse_training_samples,
    load_and_split_data,
)


RESULTS_PATH = Path("results/progress_report_results.json")
FIGURES_DIR = Path("figures")
FONT = "-apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif"


def esc(text: str) -> str:
    return html.escape(str(text))


def build_fig1_regularization_comparison(results: dict) -> str:
    """Square 860x860 stacked two-panel figure: Nested CV + Regularization Path."""
    W, H = 860, 860
    lr = results["logistic_regression_nested_cv"]
    path = results["regularization_path"]

    model_order = ["Unregularized", "L2 (Ridge)", "L1 (Lasso)", "ElasticNet"]
    colors = {
        "Unregularized": "#64748b",
        "L2 (Ridge)": "#2563eb",
        "L1 (Lasso)": "#059669",
        "ElasticNet": "#d97706",
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        # Main Title
        f'<text x="{W/2}" y="34" text-anchor="middle" font-family="{FONT}" font-size="18.5" font-weight="700" fill="#0f172a">'
        "Logistic Regression Regularization Comparison (10-Fold Nested Stratified CV)</text>",
        f'<text x="{W/2}" y="54" text-anchor="middle" font-family="{FONT}" font-size="12" fill="#475569">'
        "Development set n = 2,880 (80%); all preprocessing &amp; tuning nested in training folds; 20% test set (n = 720) sealed</text>",
    ]

    # ---------------- PANEL A: Grouped Bar + Error Bars (Top) ----------------
    ax0, ay0, aw, ah = 82, 102, 725, 275
    parts.append(
        f'<text x="{ax0}" y="86" font-family="{FONT}" font-size="14" font-weight="700" fill="#1e293b">'
        "A. Imbalance-Aware Performance Metrics Across Regularization Methods (Mean &#177; 1 SD)</text>"
    )

    metrics = [
        ("roc_auc", "ROC-AUC"),
        ("pr_auc", "PR-AUC"),
        ("mcc", "MCC"),
        ("balanced_acc", "Balanced Accuracy"),
    ]

    def map_ya(val: float) -> float:
        return ay0 + ah - val * ah

    for tick in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = map_ya(tick)
        parts.append(
            f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0+aw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{ax0-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11.5" fill="#475569">{tick:.1f}</text>'
        )

    parts.append(
        f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.3"/>'
    )
    parts.append(
        f'<line x1="{ax0}" y1="{ay0+ah}" x2="{ax0+aw}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.3"/>'
    )
    parts.append(
        f'<text x="28" y="{ay0+ah/2}" text-anchor="middle" font-family="{FONT}" font-size="12.5" font-weight="600" fill="#334155" '
        f'transform="rotate(-90 28 {ay0+ah/2})">Outer CV Score</text>'
    )

    n_groups = len(metrics)
    group_w = aw / n_groups
    bar_w = 32
    gap = 6
    total_bars_w = len(model_order) * bar_w + (len(model_order) - 1) * gap

    for gi, (mkey, mlabel) in enumerate(metrics):
        gx_center = ax0 + (gi + 0.5) * group_w
        start_x = gx_center - total_bars_w / 2
        parts.append(
            f'<text x="{gx_center:.1f}" y="{ay0+ah+22}" text-anchor="middle" font-family="{FONT}" font-size="12.5" font-weight="600" fill="#1e293b">{esc(mlabel)}</text>'
        )
        for mi, mname in enumerate(model_order):
            mean = lr[mname]["summary"][mkey]["mean"]
            sd = lr[mname]["summary"][mkey]["std"]
            bx = start_x + mi * (bar_w + gap)
            by = map_ya(mean)
            bh = (ay0 + ah) - by
            col = colors[mname]
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="3" fill="{col}" fill-opacity="0.88"/>'
            )
            ey_top = map_ya(min(1.0, mean + sd))
            ey_bot = map_ya(max(0.0, mean - sd))
            ecx = bx + bar_w / 2
            parts.append(
                f'<line x1="{ecx:.1f}" y1="{ey_top:.1f}" x2="{ecx:.1f}" y2="{ey_bot:.1f}" stroke="#0f172a" stroke-width="1.4"/>'
            )
            parts.append(
                f'<line x1="{ecx-4.5:.1f}" y1="{ey_top:.1f}" x2="{ecx+4.5:.1f}" y2="{ey_top:.1f}" stroke="#0f172a" stroke-width="1.4"/>'
            )
            parts.append(
                f'<line x1="{ecx-4.5:.1f}" y1="{ey_bot:.1f}" x2="{ecx+4.5:.1f}" y2="{ey_bot:.1f}" stroke="#0f172a" stroke-width="1.4"/>'
            )
            parts.append(
                f'<text x="{ecx:.1f}" y="{ey_top-6:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10" font-weight="600" fill="#1e293b">{mean:.3f}</text>'
            )

    # Legend for Panel A centered underneath
    leg_y = ay0 + ah + 48
    leg_start = 152
    for idx, mname in enumerate(model_order):
        lx = leg_start + idx * 150
        parts.append(
            f'<rect x="{lx}" y="{leg_y-10}" width="13" height="13" rx="2.5" fill="{colors[mname]}" fill-opacity="0.9"/>'
        )
        parts.append(
            f'<text x="{lx+19}" y="{leg_y+1}" font-family="{FONT}" font-size="12" font-weight="600" fill="#1e293b">{esc(mname)}</text>'
        )

    # ---------------- PANEL B: Regularization Path (Bottom) ----------------
    bx0, by0, bw, bh = 82, 488, 695, 290
    parts.append(
        f'<text x="{bx0}" y="468" font-family="{FONT}" font-size="14" font-weight="700" fill="#1e293b">'
        "B. Regularization Path: 5-Fold Stratified CV ROC-AUC &amp; L1 Feature Sparsity vs. C</text>"
    )

    c_vals = np.array(path["c_values"], dtype=float)
    log_c = np.log10(c_vals)
    l2_means = np.array([d["mean"] for d in path["L2"]], dtype=float)
    l2_stds = np.array([d["std"] for d in path["L2"]], dtype=float)
    l1_means = np.array([d["mean"] for d in path["L1"]], dtype=float)
    l1_nz = np.array(path["L1_nonzero"], dtype=float)

    xmin, xmax = float(log_c.min()), float(log_c.max())
    ymin_b, ymax_b = 0.48, 0.90

    def map_xb(lc: float) -> float:
        return bx0 + (lc - xmin) / (xmax - xmin) * bw

    def map_yb(val: float) -> float:
        clamped = max(ymin_b, min(ymax_b, val))
        return by0 + bh - (clamped - ymin_b) / (ymax_b - ymin_b) * bh

    max_feats = 115.0

    def map_yb_right(nf: float) -> float:
        return by0 + bh - (nf / max_feats) * bh

    for t in [0.50, 0.58, 0.66, 0.74, 0.82, 0.90]:
        yy = map_yb(t)
        parts.append(
            f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx0+bw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{bx0-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11.5" fill="#475569">{t:.2f}</text>'
        )

    x_tick_labels = {-4: "1e-4", -3: "1e-3", -2: "0.01", -1: "0.1", 0: "1", 1: "10", 2: "100"}
    for lc_tick, lbl in x_tick_labels.items():
        xx = map_xb(float(lc_tick))
        parts.append(
            f'<line x1="{xx:.1f}" y1="{by0}" x2="{xx:.1f}" y2="{by0+bh}" stroke="#f1f5f9" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{by0+bh+20}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="#475569">{lbl}</text>'
        )

    for nf_tick in [0, 25, 50, 75, 100]:
        yy = map_yb_right(float(nf_tick))
        parts.append(
            f'<text x="{bx0+bw+10}" y="{yy+4:.1f}" text-anchor="start" font-family="{FONT}" font-size="11.5" fill="#7c3aed">{nf_tick}</text>'
        )

    parts.append(
        f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0+bh}" stroke="#334155" stroke-width="1.3"/>'
    )
    parts.append(
        f'<line x1="{bx0}" y1="{by0+bh}" x2="{bx0+bw}" y2="{by0+bh}" stroke="#334155" stroke-width="1.3"/>'
    )
    parts.append(
        f'<line x1="{bx0+bw}" y1="{by0}" x2="{bx0+bw}" y2="{by0+bh}" stroke="#7c3aed" stroke-width="1.2" stroke-dasharray="3,3"/>'
    )

    parts.append(
        f'<text x="{bx0+bw/2}" y="{by0+bh+44}" text-anchor="middle" font-family="{FONT}" font-size="12.5" font-weight="600" fill="#334155">'
        "Inverse Regularization Strength C (log scale; smaller C = stronger penalty)</text>"
    )
    parts.append(
        f'<text x="28" y="{by0+bh/2}" text-anchor="middle" font-family="{FONT}" font-size="12.5" font-weight="600" fill="#334155" '
        f'transform="rotate(-90 28 {by0+bh/2})">5-Fold CV ROC-AUC</text>'
    )
    parts.append(
        f'<text x="{bx0+bw+52}" y="{by0+bh/2}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#7c3aed" '
        f'transform="rotate(90 {bx0+bw+52} {by0+bh/2})">L1 Non-Zero Features (of 109)</text>'
    )

    # Shaded +/- 1 SD band for L2
    poly_l2 = [
        f"{map_xb(float(lc)):.1f},{map_yb(float(m+s)):.1f}"
        for lc, m, s in zip(log_c, l2_means, l2_stds)
    ] + [
        f"{map_xb(float(lc)):.1f},{map_yb(float(m-s)):.1f}"
        for lc, m, s in reversed(list(zip(log_c, l2_means, l2_stds)))
    ]
    parts.append(
        f'<polygon points="{" ".join(poly_l2)}" fill="#2563eb" fill-opacity="0.13"/>'
    )

    # L1 active features curve
    pts_nz = " ".join(
        f"{map_xb(float(lc)):.1f},{map_yb_right(float(nf)):.1f}"
        for lc, nf in zip(log_c, l1_nz)
    )
    parts.append(
        f'<polyline points="{pts_nz}" fill="none" stroke="#7c3aed" stroke-width="2.2" stroke-dasharray="6,4" opacity="0.88"/>'
    )

    # L2 ROC-AUC curve
    pts_l2 = " ".join(
        f"{map_xb(float(lc)):.1f},{map_yb(float(m)):.1f}"
        for lc, m in zip(log_c, l2_means)
    )
    parts.append(
        f'<polyline points="{pts_l2}" fill="none" stroke="#2563eb" stroke-width="2.6"/>'
    )
    for lc, m in zip(log_c, l2_means):
        parts.append(
            f'<circle cx="{map_xb(float(lc)):.1f}" cy="{map_yb(float(m)):.1f}" r="4.2" fill="#2563eb" stroke="#ffffff" stroke-width="1.2"/>'
        )

    # L1 ROC-AUC curve
    pts_l1 = " ".join(
        f"{map_xb(float(lc)):.1f},{map_yb(float(m)):.1f}"
        for lc, m in zip(log_c, l1_means)
    )
    parts.append(
        f'<polyline points="{pts_l1}" fill="none" stroke="#059669" stroke-width="2.6"/>'
    )
    for lc, m in zip(log_c, l1_means):
        parts.append(
            f'<rect x="{map_xb(float(lc))-3.5:.1f}" y="{map_yb(float(m))-3.5:.1f}" width="7" height="7" fill="#059669" stroke="#ffffff" stroke-width="1.1"/>'
        )

    best_l2_idx = int(np.argmax(l2_means))
    best_l1_idx = int(np.argmax(l1_means))
    bx_l2, by_l2 = map_xb(float(log_c[best_l2_idx])), map_yb(float(l2_means[best_l2_idx]))
    bx_l1, by_l1 = map_xb(float(log_c[best_l1_idx])), map_yb(float(l1_means[best_l1_idx]))

    parts.append(
        f'<circle cx="{bx_l2:.1f}" cy="{by_l2:.1f}" r="7.5" fill="none" stroke="#1d4ed8" stroke-width="2"/>'
    )
    parts.append(
        f'<text x="{bx_l2-8:.1f}" y="{by_l2-14:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" font-weight="700" fill="#1d4ed8">'
        f"L2 Peak: {l2_means[best_l2_idx]:.3f} (C={c_vals[best_l2_idx]:.3g})</text>"
    )
    parts.append(
        f'<circle cx="{bx_l1:.1f}" cy="{by_l1:.1f}" r="7.5" fill="none" stroke="#047857" stroke-width="2"/>'
    )
    parts.append(
        f'<text x="{bx_l1+10:.1f}" y="{by_l1-14:.1f}" text-anchor="start" font-family="{FONT}" font-size="11" font-weight="700" fill="#047857">'
        f"L1 Peak: {l1_means[best_l1_idx]:.3f} (C={c_vals[best_l1_idx]:.3g}, {l1_nz[best_l1_idx]:.0f} feats)</text>"
    )

    # Legend inside Panel B (lower right where both curves are high up)
    lbx, lby = bx0 + bw - 232, by0 + bh - 102
    parts.append(
        f'<rect x="{lbx}" y="{lby}" width="215" height="82" rx="6" fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e1" stroke-width="1"/>'
    )
    parts.append(
        f'<line x1="{lbx+12}" y1="{lby+20}" x2="{lbx+36}" y2="{lby+20}" stroke="#2563eb" stroke-width="2.6"/>'
        f'<circle cx="{lbx+24}" cy="{lby+20}" r="3.5" fill="#2563eb"/>'
        f'<text x="{lbx+44}" y="{lby+24}" font-family="{FONT}" font-size="11.5" fill="#1e293b">L2 ROC-AUC (&#177;1 SD band)</text>'
    )
    parts.append(
        f'<line x1="{lbx+12}" y1="{lby+42}" x2="{lbx+36}" y2="{lby+42}" stroke="#059669" stroke-width="2.6"/>'
        f'<rect x="{lbx+21}" y="{lby+39}" width="6" height="6" fill="#059669"/>'
        f'<text x="{lbx+44}" y="{lby+46}" font-family="{FONT}" font-size="11.5" fill="#1e293b">L1 (Lasso) ROC-AUC</text>'
    )
    parts.append(
        f'<line x1="{lbx+12}" y1="{lby+64}" x2="{lbx+36}" y2="{lby+64}" stroke="#7c3aed" stroke-width="2.2" stroke-dasharray="5,3"/>'
        f'<text x="{lbx+44}" y="{lby+68}" font-family="{FONT}" font-size="11.5" fill="#7c3aed">L1 Active Non-Zero Features</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)


def build_fig2_preprocessing_and_coefficients(results: dict) -> str:
    """Square 860x860 stacked two-panel figure: Skewness + Learned Predictors."""
    W, H = 860, 860

    split = load_and_split_data()
    X_dev_filt, y_dev_filt, _ = filter_sparse_training_samples(split.X_dev, split.y_dev)
    prep = build_preprocessor()
    X_t = prep.fit_transform(X_dev_filt)
    cont_cols = prep.continuous_cols_

    raw_skew = X_dev_filt[cont_cols].skew().abs()
    post_skew = pd.DataFrame(X_t[:, : len(cont_cols)], columns=cont_cols).skew().abs()
    top_skew_cols = list(raw_skew.sort_values(ascending=False).head(8).index)

    insp = results["best_model_inspection"]
    top_pos = insp["top_risk_factors"][:6]
    top_neg = insp["top_protective_factors"][:6]
    coef_items = top_pos + list(reversed(top_neg))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="34" text-anchor="middle" font-family="{FONT}" font-size="18.5" font-weight="700" fill="#0f172a">'
        "Preprocessing Diagnostics &amp; Clinical Model Inspection (Training Set Only)</text>",
        f'<text x="{W/2}" y="54" text-anchor="middle" font-family="{FONT}" font-size="12" fill="#475569">'
        f"Following Lones (2021) &#167;2.1 &amp; &#167;6.5: 35 &#8594; 0 features with |skew| &gt; 1.0 | "
        f"{esc(insp['model_name'])} (C = {insp['chosen_C']:.3g}, {insp['n_nonzero_features']}/{insp['n_total_features']} active features)</text>",
    ]

    # ---------------- PANEL A: Skewness Before vs After (Top) ----------------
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
        parts.append(
            f'<line x1="{xx:.1f}" y1="{ay0}" x2="{xx:.1f}" y2="{ay0+ah}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{ay0+ah+19}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="#475569">{tick}</text>'
        )

    # Threshold line at |skew| = 1.0 with label cleanly ABOVE axis
    x_thr = map_xa(1.0)
    parts.append(
        f'<line x1="{x_thr:.1f}" y1="{ay0}" x2="{x_thr:.1f}" y2="{ay0+ah}" stroke="#059669" stroke-width="1.4" stroke-dasharray="4,3"/>'
    )
    parts.append(
        f'<text x="{x_thr:.1f}" y="{ay0-6}" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="700" fill="#059669">|skew| = 1.0</text>'
    )

    parts.append(
        f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.3"/>'
    )
    parts.append(
        f'<line x1="{ax0}" y1="{ay0+ah}" x2="{ax0+aw}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.3"/>'
    )
    parts.append(
        f'<text x="{ax0+aw/2}" y="{ay0+ah+40}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#334155">'
        "Absolute Skewness (|skew|; Height raw bar capped at 9.0, true raw |skew| = 38.3)</text>"
    )

    row_h = ah / len(top_skew_cols)
    for idx, col in enumerate(top_skew_cols):
        ry = ay0 + idx * row_h + row_h / 2
        rv = float(raw_skew[col])
        pv = float(post_skew[col])
        parts.append(
            f'<text x="{ax0-10}" y="{ry+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11.5" font-weight="500" fill="#1e293b">{esc(col)}</text>'
        )
        w_raw = map_xa(rv) - ax0
        parts.append(
            f'<rect x="{ax0}" y="{ry-10.5:.1f}" width="{w_raw:.1f}" height="9.5" rx="2" fill="#ef4444" fill-opacity="0.78"/>'
        )
        if rv > xmax_a:
            parts.append(
                f'<text x="{ax0+w_raw-8:.1f}" y="{ry-2.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" font-weight="700" fill="#ffffff">38.31 (11,220 cm artifact)</text>'
            )
        else:
            parts.append(
                f'<text x="{ax0+w_raw+6:.1f}" y="{ry-2.5:.1f}" text-anchor="start" font-family="{FONT}" font-size="10" font-weight="700" fill="#b91c1c">{rv:.2f}</text>'
            )
        w_post = max(2.5, map_xa(pv) - ax0)
        parts.append(
            f'<rect x="{ax0}" y="{ry+1:.1f}" width="{w_post:.1f}" height="9.5" rx="2" fill="#0d9488" fill-opacity="0.9"/>'
        )
        parts.append(
            f'<text x="{ax0+w_post+6:.1f}" y="{ry+9:.1f}" font-family="{FONT}" font-size="10" font-weight="600" fill="#0f766e">{pv:.2f}</text>'
        )

    # Legend for Panel A (bottom right)
    parts.append(
        f'<rect x="{ax0+aw-210}" y="{ay0+ah-62}" width="202" height="52" rx="6" fill="#ffffff" stroke="#cbd5e1"/>'
        f'<rect x="{ax0+aw-198}" y="{ay0+ah-50}" width="13" height="10" rx="2" fill="#ef4444" fill-opacity="0.78"/>'
        f'<text x="{ax0+aw-178}" y="{ay0+ah-41}" font-family="{FONT}" font-size="11.5" fill="#1e293b">Raw training data</text>'
        f'<rect x="{ax0+aw-198}" y="{ay0+ah-30}" width="13" height="10" rx="2" fill="#0d9488" fill-opacity="0.9"/>'
        f'<text x="{ax0+aw-178}" y="{ay0+ah-21}" font-family="{FONT}" font-size="11.5" fill="#1e293b">After preprocessing</text>'
    )

    # ---------------- PANEL B: Standardized Coefficients (Bottom) ----------------
    bx0, by0, bw, bh = 162, 466, 635, 326
    parts.append(
        f'<text x="42" y="446" font-family="{FONT}" font-size="14" font-weight="700" fill="#1e293b">'
        f"B. Top Standardized Clinical Predictors in {esc(insp['model_name'])} (+1 SD Log-Odds &amp; Odds Ratio)</text>"
    )

    # Generous x-limits [-1.25, +0.90] so left-side annotations on GCS_last (-0.82) never collide with y-axis labels
    xmin_b, xmax_b = -1.25, 0.85

    def map_xb(val: float) -> float:
        return bx0 + (val - xmin_b) / (xmax_b - xmin_b) * bw

    zero_x = map_xb(0.0)

    for t in [-1.0, -0.5, 0.0, 0.5]:
        xx = map_xb(t)
        stroke = "#334155" if abs(t) < 1e-6 else "#e2e8f0"
        sw = "1.5" if abs(t) < 1e-6 else "1"
        parts.append(
            f'<line x1="{xx:.1f}" y1="{by0}" x2="{xx:.1f}" y2="{by0+bh}" stroke="{stroke}" stroke-width="{sw}"/>'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{by0+bh+20}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="#475569">{t:+.1f}</text>'
        )

    parts.append(
        f'<line x1="{bx0}" y1="{by0+bh}" x2="{bx0+bw}" y2="{by0+bh}" stroke="#334155" stroke-width="1.3"/>'
    )
    parts.append(
        f'<text x="{bx0+bw/2}" y="{by0+bh+44}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#334155">'
        "Standardized Log-Odds Coefficient (&#8592; Protective / Lower Mortality | Higher Mortality Risk &#8594;)</text>"
    )

    row_hb = bh / len(coef_items)
    for idx, item in enumerate(coef_items):
        ry = by0 + idx * row_hb + row_hb / 2
        val = float(item["coef"])
        or_val = float(item["odds_ratio"])
        fname = item["feature"]
        parts.append(
            f'<text x="{bx0-12}" y="{ry+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11.5" font-weight="500" fill="#1e293b">{esc(fname)}</text>'
        )
        if val >= 0:
            rx = zero_x
            rw = map_xb(val) - zero_x
            fill = "#dc2626"
            lx = zero_x + rw + 6
            anchor = "start"
            lcol = "#991b1b"
        else:
            rx = map_xb(val)
            rw = zero_x - rx
            fill = "#2563eb"
            lx = rx - 6
            anchor = "end"
            lcol = "#1e40af"

        parts.append(
            f'<rect x="{rx:.1f}" y="{ry-8.5:.1f}" width="{max(2.0, rw):.1f}" height="17" rx="2.5" fill="{fill}" fill-opacity="0.86"/>'
        )
        parts.append(
            f'<text x="{lx:.1f}" y="{ry+4:.1f}" text-anchor="{anchor}" font-family="{FONT}" font-size="10.5" font-weight="600" fill="{lcol}">'
            f"{val:+.2f} (OR {or_val:.2f})</text>"
        )

    div_y = by0 + len(top_pos) * row_hb
    parts.append(
        f'<line x1="{bx0}" y1="{div_y:.1f}" x2="{bx0+bw}" y2="{div_y:.1f}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="4,3"/>'
    )

    # Small directional legend pills inside Panel B
    parts.append(
        f'<rect x="{bx0+14}" y="{by0+10}" width="175" height="24" rx="4" fill="#eff6ff" stroke="#bfdbfe"/>'
        f'<text x="{bx0+101}" y="{by0+26}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="700" fill="#1d4ed8">Protective (OR &lt; 1.0)</text>'
        f'<rect x="{bx0+bw-196}" y="{by0+bh-34}" width="184" height="24" rx="4" fill="#fef2f2" stroke="#fecaca"/>'
        f'<text x="{bx0+bw-104}" y="{by0+bh-18}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="700" fill="#b91c1c">Mortality Risk (OR &gt; 1.0)</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"{RESULTS_PATH} not found. Run `.venv/bin/python classify.py` first."
        )

    FIGURES_DIR.mkdir(exist_ok=True)
    results = json.loads(RESULTS_PATH.read_text())

    fig1_path = FIGURES_DIR / "fig1_regularization_comparison.svg"
    fig1_path.write_text(build_fig1_regularization_comparison(results))
    print(f"Wrote {fig1_path}")

    fig2_path = FIGURES_DIR / "fig2_preprocessing_and_coefficients.svg"
    fig2_path.write_text(build_fig2_preprocessing_and_coefficients(results))
    print(f"Wrote {fig2_path}")


if __name__ == "__main__":
    main()
