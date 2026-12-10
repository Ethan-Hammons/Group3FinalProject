"""
Generate `data/feature_cost_invasiveness.csv` ranking all 117 raw clinical
features (excluding `recordid`, `SOFA`, and `SAPS-I`) by clinical acquisition
cost and invasiveness from Rank 1 (cheapest / non-invasive bedside) to Rank 4
(most invasive / resource-intensive ICU monitoring).

Missingness percentages in the CSV are computed strictly on the 80% development
set (`X_dev`) so zero holdout test information leaks into metadata.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from preprocess import SOFA_DEFINING_COLS, SOFA_PROXY_COLS, load_classification_splits


# Mapping from base clinical measurement prefix -> (rank, tier_label, category, rationale)
BASE_RANK_SPECS: dict[str, tuple[int, str, str, str]] = {
    # ---------------- RANK 1: Non-Invasive Bedside, Demographics & Urine Output ----------------
    "Age": (1, "Rank 1: Non-Invasive Bedside", "Demographics & Unit", "Routine patient intake record; zero cost and zero invasiveness."),
    "Gender": (1, "Rank 1: Non-Invasive Bedside", "Demographics & Unit", "Routine patient intake record; zero cost and zero invasiveness."),
    "Height": (1, "Rank 1: Non-Invasive Bedside", "Demographics & Unit", "Simple bedside tape/intake measurement; zero invasiveness."),
    "Weight": (1, "Rank 1: Non-Invasive Bedside", "Demographics & Unit", "Bed scale or intake measurement; non-invasive and routine."),
    "CCU": (1, "Rank 1: Non-Invasive Bedside", "Demographics & Unit", "Administrative ICU unit assignment (Coronary Care Unit)."),
    "CSRU": (1, "Rank 1: Non-Invasive Bedside", "Demographics & Unit", "Administrative ICU unit assignment (Cardiac Surgery Recovery Unit)."),
    "SICU": (1, "Rank 1: Non-Invasive Bedside", "Demographics & Unit", "Administrative ICU unit assignment (Surgical ICU)."),
    "HR": (1, "Rank 1: Non-Invasive Bedside", "Non-Invasive Vitals", "Continuous surface ECG/pulse-oximeter heart rate; non-invasive and standard."),
    "Temp": (1, "Rank 1: Non-Invasive Bedside", "Non-Invasive Vitals", "Standard oral/tympanic/surface thermometer; cheap and non-invasive."),
    "RespRate": (1, "Rank 1: Non-Invasive Bedside", "Non-Invasive Vitals", "Bedside respiratory count or thoracic impedance; non-invasive."),
    "NISysABP": (1, "Rank 1: Non-Invasive Bedside", "Non-Invasive Vitals", "Standard external oscillometric blood-pressure cuff (systolic); non-invasive."),
    "NIDiasABP": (1, "Rank 1: Non-Invasive Bedside", "Non-Invasive Vitals", "Standard external oscillometric blood-pressure cuff (diastolic); non-invasive."),
    "NIMAP": (1, "Rank 1: Non-Invasive Bedside", "Non-Invasive Vitals", "Standard external oscillometric blood-pressure cuff (mean arterial); non-invasive."),
    "GCS": (1, "Rank 1: Non-Invasive Bedside", "Bedside Neuro Exam", "Glasgow Coma Scale bedside neurological exam; zero equipment cost, non-invasive."),
    "UrineOutputSum": (1, "Rank 1: Non-Invasive Bedside", "Bedside Output", "Simple bedside urine volume measurement; cheap and easy to obtain."),

    # ---------------- RANK 2: Routine Venous Blood Draw (Standard BMP / CBC) ----------------
    "Na": (2, "Rank 2: Routine Venous Labs (BMP/CBC)", "Basic Metabolic Panel", "Standard venous serum sodium on routine automated chemistry panel."),
    "K": (2, "Rank 2: Routine Venous Labs (BMP/CBC)", "Basic Metabolic Panel", "Standard venous serum potassium on routine automated chemistry panel."),
    "HCO3": (2, "Rank 2: Routine Venous Labs (BMP/CBC)", "Basic Metabolic Panel", "Standard venous serum bicarbonate on routine chemistry panel."),
    "Glucose": (2, "Rank 2: Routine Venous Labs (BMP/CBC)", "Basic Metabolic Panel", "Routine venous/point-of-care glucose assay; inexpensive and ubiquitous."),
    "BUN": (2, "Rank 2: Routine Venous Labs (BMP/CBC)", "Basic Metabolic Panel", "Routine blood urea nitrogen on standard chemistry panel."),
    "Creatinine": (2, "Rank 2: Routine Venous Labs (BMP/CBC)", "Basic Metabolic Panel", "Routine serum creatinine on standard chemistry panel."),
    "Mg": (2, "Rank 2: Routine Venous Labs (BMP/CBC)", "Basic Metabolic Panel", "Routine venous serum magnesium electrolyte assay."),
    "HCT": (2, "Rank 2: Routine Venous Labs (BMP/CBC)", "Complete Blood Count", "Routine venous hematocrit on automated CBC panel."),
    "WBC": (2, "Rank 2: Routine Venous Labs (BMP/CBC)", "Complete Blood Count", "Routine venous white blood cell count on automated CBC panel."),
    "Platelets": (2, "Rank 2: Routine Venous Labs (BMP/CBC)", "Complete Blood Count", "Routine venous platelet count on automated CBC panel."),

    # ---------------- RANK 3: Specialized / Targeted Venous Assays ----------------
    "Lactate": (3, "Rank 3: Specialized Venous Assays", "Perfusion / Shock Assay", "Targeted blood lactate assay requiring rapid processing/analyzer; ordered selectively."),
    "Albumin": (3, "Rank 3: Specialized Venous Assays", "Hepatic / Nutritional Panel", "Targeted hepatic/nutritional blood assay beyond basic BMP."),
    "ALP": (3, "Rank 3: Specialized Venous Assays", "Hepatic / Nutritional Panel", "Targeted alkaline phosphatase liver enzyme assay."),
    "ALT": (3, "Rank 3: Specialized Venous Assays", "Hepatic / Nutritional Panel", "Targeted alanine aminotransferase liver enzyme assay."),
    "AST": (3, "Rank 3: Specialized Venous Assays", "Hepatic / Nutritional Panel", "Targeted aspartate aminotransferase liver enzyme assay."),
    "Bilirubin": (3, "Rank 3: Specialized Venous Assays", "Hepatic / Nutritional Panel", "Targeted serum bilirubin liver panel assay."),
    "Cholesterol": (3, "Rank 3: Specialized Venous Assays", "Lipid Panel", "Specialized venous lipid panel; rarely needed for acute ICU triage."),
    "TroponinI": (3, "Rank 3: Specialized Venous Assays", "Cardiac Biomarker", "High-cost targeted cardiac injury immunoassay ordered for suspected ischemia."),
    "TroponinT": (3, "Rank 3: Specialized Venous Assays", "Cardiac Biomarker", "High-cost targeted cardiac injury immunoassay ordered for suspected ischemia."),

    # ---------------- RANK 4: Invasive Arterial Line, ABG & Mechanical Ventilation ----------------
    "SysABP": (4, "Rank 4: Invasive Arterial / ABG / Vent", "Invasive Arterial Line", "Requires invasive arterial catheterization (radial/femoral line) for systolic BP."),
    "DiasABP": (4, "Rank 4: Invasive Arterial / ABG / Vent", "Invasive Arterial Line", "Requires invasive arterial catheterization for diastolic BP."),
    "MAP": (4, "Rank 4: Invasive Arterial / ABG / Vent", "Invasive Arterial Line", "Requires invasive arterial catheterization for continuous mean arterial pressure."),
    "pH": (4, "Rank 4: Invasive Arterial / ABG / Vent", "Arterial Blood Gas", "Arterial blood gas pH requiring painful arterial puncture or indwelling arterial line."),
    "PaO2": (4, "Rank 4: Invasive Arterial / ABG / Vent", "Arterial Blood Gas", "Arterial partial pressure of oxygen requiring arterial blood gas sampling."),
    "PaCO2": (4, "Rank 4: Invasive Arterial / ABG / Vent", "Arterial Blood Gas", "Arterial partial pressure of CO2 requiring arterial blood gas sampling."),
    "SaO2": (4, "Rank 4: Invasive Arterial / ABG / Vent", "Arterial Blood Gas", "Arterial oxyhemoglobin saturation from ABG co-oximetry."),
    "FiO2": (4, "Rank 4: Invasive Arterial / ABG / Vent", "Respiratory Support / Vent", "Fraction of inspired oxygen tracked primarily on high-flow/ventilator circuits."),
    "MechVentDuration": (4, "Rank 4: Invasive Arterial / ABG / Vent", "Mechanical Ventilation", "Requires invasive endotracheal intubation and ICU ventilator management."),
    "MechVentStartTime": (4, "Rank 4: Invasive Arterial / ABG / Vent", "Mechanical Ventilation", "Requires invasive endotracheal intubation and ICU ventilator management."),
    "MechVentLast8Hour": (4, "Rank 4: Invasive Arterial / ABG / Vent", "Mechanical Ventilation", "Requires invasive endotracheal intubation and ICU ventilator management."),
}


def get_base_variable(col: str) -> str:
    """Map column name (e.g. `NISysABP_lowest`, `BUN_last`, `Age`) to base measurement."""
    if col in BASE_RANK_SPECS:
        return col
    prefix = col.split("_")[0]
    if prefix in BASE_RANK_SPECS:
        return prefix
    raise KeyError(f"Unmapped clinical feature: {col}")


def main() -> None:
    X_dev, _, _, _ = load_classification_splits(drop_severity_scores=True)
    dev_miss = (X_dev.isna().mean() * 100.0).to_dict()

    rows = []
    for col in X_dev.columns:
        base = get_base_variable(col)
        rank, tier_label, category, rationale = BASE_RANK_SPECS[base]
        rows.append({
            "feature": col,
            "base_variable": base,
            "rank": rank,
            "tier_label": tier_label,
            "category": category,
            "is_sofa_defining": col in SOFA_DEFINING_COLS,
            "is_sofa_proxy": col in SOFA_PROXY_COLS,
            "dev_missing_pct": round(float(dev_miss[col]), 2),
            "clinical_rationale": rationale,
        })

    df = pd.DataFrame(rows).sort_values(["rank", "category", "feature"]).reset_index(drop=True)
    out_path = Path("data/feature_cost_invasiveness.csv")
    df.to_csv(out_path, index=False)

    print(f"Wrote {out_path} ({len(df)} raw clinical features):\n")
    summary = df.groupby(["rank", "tier_label"]).agg(
        raw_features=("feature", "count"),
        retained_le50pct_miss=("dev_missing_pct", lambda s: int((s <= 50.0).sum())),
        sofa_defining=("is_sofa_defining", "sum"),
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()
