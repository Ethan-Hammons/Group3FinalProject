"""
Generate Figure 8 (Once-Only Holdout Test Evaluation) as a crisp 860x860 vector
SVG matching the exact visual style of Figures 1-7, reading solely from
`results/final_test_results.json`.

Rasterize to 1600x1600 PNG via:
  qlmanage -t -s 1600 -o figures figures/fig8_final_test_evaluation.svg
  mv figures/fig8_final_test_evaluation.svg.png figures/fig8_final_test_evaluation.png
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve


RESULTS_PATH = Path("results/final_test_results.json")
FIGURES_DIR = Path("figures")
FONT = "-apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif"


def esc(text: str) -> str:
    return html.escape(str(text))


def subsample_curve(xs: np.ndarray, ys: np.ndarray, max_pts: int = 220) -> list[tuple[float, float]]:
    """Keep endpoints and evenly spaced points so SVG polylines stay clean and lightweight."""
    n = len(xs)
    if n <= max_pts:
        return list(zip(xs.tolist(), ys.tolist()))
    idx = np.unique(np.linspace(0, n - 1, max_pts).astype(int))
    return list(zip(xs[idx].tolist(), ys[idx].tolist()))


def build_fig8_final_test(data: dict) -> str:
    W, H = 860, 860
    reg = data["task1_sofa_regression"]["primary_without_sofa_defining"]
    clf_all = data["task2_mortality_classification"]["primary_all_117_features"]
    clf_r3 = data["task2_mortality_classification"]["deployment_comparison_rank_le_3"]

    y_test_clf = np.array(clf_all["y_test"], dtype=int)
    pos_rate = float(np.mean(y_test_clf))

    curves = [
        (
            "Ensemble (All 117)",
            np.array(clf_all["models"]["Ensemble (RBF+GBDT)"]["test_probs"], dtype=float),
            clf_all["models"]["Ensemble (RBF+GBDT)"]["metrics"],
            "#7c3aed",
            "2.6",
            "",
        ),
        (
            "Ensemble (Rank <= 3)",
            np.array(clf_r3["models"]["Ensemble (RBF+GBDT)"]["test_probs"], dtype=float),
            clf_r3["models"]["Ensemble (RBF+GBDT)"]["metrics"],
            "#ea580c",
            "2.2",
            ' stroke-dasharray="6,3"',
        ),
        (
            "GBDT (All 117)",
            np.array(clf_all["models"]["GBDT (HistGB)"]["test_probs"], dtype=float),
            clf_all["models"]["GBDT (HistGB)"]["metrics"],
            "#059669",
            "2.0",
            "",
        ),
        (
            "RBF SVM (All 117)",
            np.array(clf_all["models"]["SVM (RBF)"]["test_probs"], dtype=float),
            clf_all["models"]["SVM (RBF)"]["metrics"],
            "#2563eb",
            "2.0",
            "",
        ),
    ]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="30" text-anchor="middle" font-family="{FONT}" font-size="18" font-weight="700" fill="#0f172a">'
        "Once-Only Sealed Holdout Test Evaluation (20% Test Cohort)</text>",
        f'<text x="{W/2}" y="49" text-anchor="middle" font-family="{FONT}" font-size="11.6" fill="#475569">'
        f"Models, calibration &amp; thresholds frozen from 80% dev CV | Mortality n = {clf_all['n_test']} ({clf_all['test_positive_count']} deaths) | SOFA n = {reg['n_test']}</text>",
    ]

    # ---------------- PANEL A (Top-Left): Holdout ROC Curves ----------------
    ax0, ay0, aw, ah = 66, 94, 336, 286
    parts.append(
        f'<text x="{ax0}" y="78" font-family="{FONT}" font-size="13" font-weight="700" fill="#1e293b">'
        "A. Holdout ROC Curves (Mortality, n = 720)</text>"
    )

    def map_xa(v: float) -> float:
        return ax0 + v * aw

    def map_ya(v: float) -> float:
        return ay0 + ah - v * ah

    for tk in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        xx, yy = map_xa(tk), map_ya(tk)
        parts.append(f'<line x1="{xx:.1f}" y1="{ay0}" x2="{xx:.1f}" y2="{ay0+ah}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0+aw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ay0+ah+16}" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#475569">{tk:.1f}</text>')
        parts.append(f'<text x="{ax0-7}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" fill="#475569">{tk:.1f}</text>')

    parts.append(f'<line x1="{ax0}" y1="{ay0+ah}" x2="{ax0+aw}" y2="{ay0}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,4"/>')
    parts.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<line x1="{ax0}" y1="{ay0+ah}" x2="{ax0+aw}" y2="{ay0+ah}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<text x="{ax0+aw/2}" y="{ay0+ah+36}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="600" fill="#334155">False Positive Rate (1 &#8722; Specificity)</text>')
    parts.append(f'<text x="22" y="{ay0+ah/2}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="600" fill="#334155" transform="rotate(-90 22 {ay0+ah/2})">True Positive Rate (Sensitivity)</text>')

    for label, probs, metrics, col, sw, dash in reversed(curves):
        fpr, tpr, _ = roc_curve(y_test_clf, probs)
        pts = subsample_curve(fpr, tpr)
        pstr = " ".join(f"{map_xa(x):.1f},{map_ya(y):.1f}" for x, y in pts)
        parts.append(f'<polyline points="{pstr}" fill="none" stroke="{col}" stroke-width="{sw}"{dash}/>')

    # Legend Box for Panel A (bottom right)
    lx, ly, lw, lh = ax0 + 116, ay0 + ah - 96, 212, 88
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="5" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1"/>')
    for idx, (label, _, metrics, col, sw, dash) in enumerate(curves):
        ry = ly + 17 + idx * 19
        auc_v = metrics["roc_auc"]["point"]
        parts.append(f'<line x1="{lx+10}" y1="{ry-3}" x2="{lx+30}" y2="{ry-3}" stroke="{col}" stroke-width="{sw}"{dash}/>')
        parts.append(
            f'<text x="{lx+36}" y="{ry}" font-family="{FONT}" font-size="9.8" font-weight="600" fill="#1e293b">'
            f'{esc(label)}: {auc_v:.4f}</text>'
        )

    # ---------------- PANEL B (Top-Right): Holdout PR Curves ----------------
    bx0, by0, bw, bh = 486, 94, 336, 286
    parts.append(
        f'<text x="{bx0}" y="78" font-family="{FONT}" font-size="13" font-weight="700" fill="#1e293b">'
        "B. Holdout Precision-Recall Curves (n = 720)</text>"
    )

    def map_xb(v: float) -> float:
        return bx0 + v * bw

    def map_yb(v: float) -> float:
        return by0 + bh - v * bh

    for tk in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        xx, yy = map_xb(tk), map_yb(tk)
        parts.append(f'<line x1="{xx:.1f}" y1="{by0}" x2="{xx:.1f}" y2="{by0+bh}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx0+bw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'<text x="{xx:.1f}" y="{by0+bh+16}" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#475569">{tk:.1f}</text>')
        parts.append(f'<text x="{bx0-7}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" fill="#475569">{tk:.1f}</text>')

    y_base = map_yb(pos_rate)
    parts.append(f'<line x1="{bx0}" y1="{y_base:.1f}" x2="{bx0+bw}" y2="{y_base:.1f}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,4"/>')
    parts.append(f'<text x="{bx0+bw-5}" y="{y_base-5:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.2" fill="#64748b">Prevalence = {pos_rate*100:.1f}%</text>')
    parts.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0+bh}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<line x1="{bx0}" y1="{by0+bh}" x2="{bx0+bw}" y2="{by0+bh}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<text x="{bx0+bw/2}" y="{by0+bh+36}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="600" fill="#334155">Recall (Sensitivity)</text>')
    parts.append(f'<text x="442" y="{by0+bh/2}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="600" fill="#334155" transform="rotate(-90 442 {by0+bh/2})">Precision (PPV)</text>')

    for label, probs, metrics, col, sw, dash in reversed(curves):
        prec, rec, _ = precision_recall_curve(y_test_clf, probs)
        # Reverse so recall increases left to right
        pts = subsample_curve(rec[::-1], prec[::-1])
        pstr = " ".join(f"{map_xb(x):.1f},{map_yb(y):.1f}" for x, y in pts)
        parts.append(f'<polyline points="{pstr}" fill="none" stroke="{col}" stroke-width="{sw}"{dash}/>')

    # Legend Box for Panel B (top right)
    lx2, ly2, lw2, lh2 = bx0 + 116, by0 + 8, 212, 88
    parts.append(f'<rect x="{lx2}" y="{ly2}" width="{lw2}" height="{lh2}" rx="5" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1"/>')
    for idx, (label, _, metrics, col, sw, dash) in enumerate(curves):
        ry = ly2 + 17 + idx * 19
        pr_v = metrics["pr_auc"]["point"]
        parts.append(f'<line x1="{lx2+10}" y1="{ry-3}" x2="{lx2+30}" y2="{ry-3}" stroke="{col}" stroke-width="{sw}"{dash}/>')
        parts.append(
            f'<text x="{lx2+36}" y="{ry}" font-family="{FONT}" font-size="9.8" font-weight="600" fill="#1e293b">'
            f'{esc(label)}: {pr_v:.4f}</text>'
        )

    # ---------------- PANEL C (Bottom-Left): Holdout Confusion Matrix ----------------
    ens = clf_all["models"]["Ensemble (RBF+GBDT)"]
    cm = ens["confusion_matrix"]
    tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]
    thr = ens["threshold_from_dev_oof"]
    em = ens["metrics"]

    cx0, cy0, cw, ch = 98, 508, 286, 212
    parts.append(
        f'<text x="66" y="458" font-family="{FONT}" font-size="13" font-weight="700" fill="#1e293b">'
        f"C. Primary Ensemble Confusion Matrix (thr = {thr:.2f})</text>"
    )
    parts.append(
        f'<text x="{cx0+cw/2}" y="479" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#334155">Predicted Outcome</text>'
    )
    parts.append(
        f'<text x="24" y="{cy0+ch/2}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#334155" transform="rotate(-90 24 {cy0+ch/2})">Actual Outcome</text>'
    )

    cell_w, cell_h = cw / 2, ch / 2
    col_labels = ["Survived (0)", "Died (1)"]
    row_labels = ["Survived\n(0)", "Died\n(1)"]
    for ci, cl in enumerate(col_labels):
        parts.append(f'<text x="{cx0 + (ci+0.5)*cell_w:.1f}" y="{cy0-8}" text-anchor="middle" font-family="{FONT}" font-size="10.4" font-weight="600" fill="#475569">{cl}</text>')
    for ri, rl in enumerate(row_labels):
        lns = rl.split("\n")
        yc = cy0 + (ri + 0.5) * cell_h
        parts.append(f'<text x="{cx0-10}" y="{yc-3:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.2" font-weight="600" fill="#475569">{lns[0]}</text>')
        parts.append(f'<text x="{cx0-10}" y="{yc+10:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.8" fill="#64748b">{lns[1]}</text>')

    cells = [
        (0, 0, tn, tn / (tn + fp) * 100, "True Neg.", "#dbeafe", "#1e3a8a"),
        (0, 1, fp, fp / (tn + fp) * 100, "False Pos.", "#fee2e2", "#991b1b"),
        (1, 0, fn, fn / (fn + tp) * 100, "False Neg.", "#fef3c7", "#92400e"),
        (1, 1, tp, tp / (fn + tp) * 100, "True Pos.", "#dcfce7", "#166534"),
    ]
    for r, c, cnt, pct, tag, bg, fg in cells:
        rx = cx0 + c * cell_w
        ry = cy0 + r * cell_h
        parts.append(f'<rect x="{rx+2:.1f}" y="{ry+2:.1f}" width="{cell_w-4:.1f}" height="{cell_h-4:.1f}" rx="6" fill="{bg}" stroke="#cbd5e1" stroke-width="1.2"/>')
        parts.append(f'<text x="{rx+cell_w/2:.1f}" y="{ry+cell_h/2-12:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.2" font-weight="600" fill="{fg}">{tag}</text>')
        parts.append(f'<text x="{rx+cell_w/2:.1f}" y="{ry+cell_h/2+13:.1f}" text-anchor="middle" font-family="{FONT}" font-size="22" font-weight="700" fill="{fg}">{cnt}</text>')
        parts.append(f'<text x="{rx+cell_w/2:.1f}" y="{ry+cell_h/2+32:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.4" fill="{fg}">({pct:.1f}% of row)</text>')

    # Summary metric strip under confusion matrix
    sy = cy0 + ch + 18
    parts.append(f'<rect x="66" y="{sy}" width="336" height="58" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>')
    parts.append(
        f'<text x="234" y="{sy+21}" text-anchor="middle" font-family="{FONT}" font-size="10.6" font-weight="700" fill="#0f172a">'
        f'MCC = {em["mcc"]["point"]:.3f}  |  F1 = {em["f1"]["point"]:.3f}  |  Brier = {em["brier"]["point"]:.4f}</text>'
    )
    parts.append(
        f'<text x="234" y="{sy+42}" text-anchor="middle" font-family="{FONT}" font-size="10.3" fill="#334155">'
        f'Sens = {em["sensitivity"]["point"]*100:.1f}%  |  Spec = {em["specificity"]["point"]*100:.1f}%  |  Bal. Acc = {em["balanced_acc"]["point"]*100:.1f}%</text>'
    )

    # ---------------- PANEL D (Bottom-Right): SOFA Predicted vs Actual ----------------
    dx0, dy0, dw, dh = 486, 496, 336, 286
    parts.append(
        f'<text x="{dx0}" y="458" font-family="{FONT}" font-size="13" font-weight="700" fill="#1e293b">'
        "D. Holdout SOFA: Predicted vs. Actual (n = 689)</text>"
    )
    parts.append(
        f'<text x="{dx0}" y="476" font-family="{FONT}" font-size="10.4" fill="#475569">'
        f"Primary L1 Lasso (Without SOFA-Defining Features; {reg['n_active_features']}/{reg['n_preprocessed_features']} active)</text>"
    )

    y_true_sofa = np.array(reg["y_test"], dtype=float)
    y_pred_sofa = np.array(reg["y_pred"], dtype=float)
    smin, smax = -0.5, 20.5

    def map_xd(v: float) -> float:
        return dx0 + (max(smin, min(smax, v)) - smin) / (smax - smin) * dw

    def map_yd(v: float) -> float:
        return dy0 + dh - (max(smin, min(smax, v)) - smin) / (smax - smin) * dh

    for tk in [0, 5, 10, 15, 20]:
        xx, yy = map_xd(tk), map_yd(tk)
        parts.append(f'<line x1="{xx:.1f}" y1="{dy0}" x2="{xx:.1f}" y2="{dy0+dh}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'<line x1="{dx0}" y1="{yy:.1f}" x2="{dx0+dw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'<text x="{xx:.1f}" y="{dy0+dh+16}" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#475569">{tk}</text>')
        parts.append(f'<text x="{dx0-7}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" fill="#475569">{tk}</text>')

    parts.append(f'<line x1="{dx0}" y1="{dy0}" x2="{dx0}" y2="{dy0+dh}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<line x1="{dx0}" y1="{dy0+dh}" x2="{dx0+dw}" y2="{dy0+dh}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<text x="{dx0+dw/2}" y="{dy0+dh+36}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="600" fill="#334155">Actual Holdout SOFA Score</text>')
    parts.append(f'<text x="442" y="{dy0+dh/2}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="600" fill="#334155" transform="rotate(-90 442 {dy0+dh/2})">Predicted SOFA Score</text>')

    # Scatter points with tiny horizontal jitter on discrete integer SOFA scores
    rng = np.random.default_rng(42)
    jitter = rng.uniform(-0.18, 0.18, size=len(y_true_sofa))
    for yt, yp, jit in zip(y_true_sofa, y_pred_sofa, jitter):
        cx = map_xd(yt + jit)
        cy = map_yd(yp)
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.2" fill="#2563eb" fill-opacity="0.38"/>')

    # Identity line y = x
    parts.append(
        f'<line x1="{map_xd(0):.1f}" y1="{map_yd(0):.1f}" x2="{map_xd(20):.1f}" y2="{map_yd(20):.1f}" '
        f'stroke="#dc2626" stroke-width="1.8" stroke-dasharray="5,4"/>'
    )

    # Stats box in top-left of Panel D
    rm = reg["metrics"]
    parts.append(f'<rect x="{dx0+10}" y="{dy0+10}" width="192" height="64" rx="5" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1"/>')
    parts.append(
        f'<text x="{dx0+19}" y="{dy0+27}" font-family="{FONT}" font-size="10.2" font-weight="700" fill="#0f172a">'
        f'RMSE = {rm["rmse"]["point"]:.3f} pts</text>'
    )
    parts.append(
        f'<text x="{dx0+19}" y="{dy0+44}" font-family="{FONT}" font-size="10.2" font-weight="700" fill="#0f172a">'
        f'MAE  = {rm["mae"]["point"]:.3f} pts</text>'
    )
    parts.append(
        f'<text x="{dx0+19}" y="{dy0+61}" font-family="{FONT}" font-size="10.2" font-weight="700" fill="#1d4ed8">'
        f'R&#178; = {rm["r2"]["point"]:.4f} (95% CI {rm["r2"]["ci_low"]:.2f}&#8211;{rm["r2"]["ci_high"]:.2f})</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    data = json.loads(RESULTS_PATH.read_text())
    svg = build_fig8_final_test(data)
    out_svg = FIGURES_DIR / "fig8_final_test_evaluation.svg"
    out_svg.write_text(svg)
    print(f"Wrote {out_svg}")


if __name__ == "__main__":
    main()
