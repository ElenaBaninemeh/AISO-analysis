#!/usr/bin/env python3


import os
import argparse
import csv
from collections import Counter
from typing import Any, Dict, List


INPUT_CSV = os.getenv("AISO_MODEL_RESULTS_CSV", "outputs/Phase2B_Tables/model_level_results.csv")
OUTPUT_DIR = os.getenv("AISO_PAPER_TABLES_DIR", "outputs/Paper_Tables")

TOP_N = int(os.getenv("TOP_N", "10"))

ISO_CONTROLS = [
    ("A.5.21", "ICT supply chain security"),
    ("A.5.23", "Cloud services security"),
    ("A.5.31", "Legal / compliance requirements"),
    ("A.8.3", "Access control / authorization"),
    ("A.8.12", "Data leakage prevention"),
    ("A.8.15", "Logging"),
    ("A.8.16", "Monitoring"),
    ("A.8.24", "Cryptography"),
    ("A.8.29", "Security testing / vulnerability handling"),
]


def to_int(x: Any) -> int:
    try:
        return int(float(x))
    except Exception:
        return 0


def to_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return 0.0


def write_csv(path: str, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def level(count: int) -> str:
    if count <= 0:
        return ""
    if count >= 10:
        return "High"
    if count >= 3:
        return "Medium"
    return "Low"


def latex_escape(text: str) -> str:
    text = str(text or "")
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def write_latex_table(path: str, caption: str, label: str, rows: List[Dict[str, Any]], columns: List[str]) -> None:
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{" + caption + r"}")
    lines.append(r"\label{" + label + r"}")
    lines.append(r"\scriptsize")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{" + "l" + "r" * (len(columns) - 1) + r"}")
    lines.append(r"\hline")
    lines.append(" & ".join([r"\textbf{" + latex_escape(c) + r"}" for c in columns]) + r" \\")
    lines.append(r"\hline")

    for row in rows:
        lines.append(" & ".join(latex_escape(row.get(c, "")) for c in columns) + r" \\")

    lines.append(r"\hline")
    lines.append(r"\end{tabular}%")
    lines.append(r"}")
    lines.append(r"\end{table}")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    global INPUT_CSV, OUTPUT_DIR
    parser = argparse.ArgumentParser(description="Create paper-ready CSV and LaTeX tables from model-level results.")
    parser.add_argument("--input", dest="input_csv", default=INPUT_CSV, help="Path to model_level_results.csv.")
    parser.add_argument("--output", dest="output_dir", default=OUTPUT_DIR, help="Directory for paper table outputs.")
    args = parser.parse_args()
    INPUT_CSV = args.input_csv
    OUTPUT_DIR = args.output_dir

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(INPUT_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))


    total_models = len(rows)
    total_sentences = sum(to_int(r["total_sentences"]) for r in rows)
    positive = sum(to_int(r["positive_count"]) for r in rows)
    negative = sum(to_int(r["negative_count"]) for r in rows)
    iso_mapped = sum(to_int(r["sentences_with_iso_mapping"]) for r in rows)
    no_iso = sum(to_int(r["no_iso_mapping"]) for r in rows)
    total_iso_assignments = sum(to_int(r["total_iso_control_assignments"]) for r in rows)
    models_with_iso = sum(1 for r in rows if to_int(r["sentences_with_iso_mapping"]) > 0)
    models_without_iso = total_models - models_with_iso

    overall_rows = [
        {"Metric": "Models with sentiment-filtered evidence", "Value": total_models},
        {"Metric": "Sentiment-filtered sentences", "Value": total_sentences},
        {"Metric": "Positive sentences", "Value": positive},
        {"Metric": "Negative sentences", "Value": negative},
        {"Metric": "ISO-mapped sentences", "Value": iso_mapped},
        {"Metric": "Sentences without ISO mapping", "Value": no_iso},
        {"Metric": "Total ISO control assignments", "Value": total_iso_assignments},
        {"Metric": "Models with at least one ISO mapping", "Value": models_with_iso},
        {"Metric": "Models with no ISO mapping", "Value": models_without_iso},
    ]

    write_csv(
        os.path.join(OUTPUT_DIR, "table1_overall_model_summary.csv"),
        overall_rows,
        ["Metric", "Value"],
    )

    write_latex_table(
        os.path.join(OUTPUT_DIR, "table1_overall_model_summary.tex"),
        "Overall model-level summary",
        "tab:overall-model-summary",
        overall_rows,
        ["Metric", "Value"],
    )


    top_models = sorted(
        rows,
        key=lambda r: (
            to_int(r["sentences_with_iso_mapping"]),
            to_int(r["total_iso_control_assignments"]),
            to_int(r["total_sentences"]),
        ),
        reverse=True,
    )[:TOP_N]

    top_rows = []
    for r in top_models:
        top_rows.append({
            "ModelId": r["model_id"],
            "Total": r["total_sentences"],
            "Pos %": r["positive_percentage"],
            "Neg %": r["negative_percentage"],
            "ISO mapped": r["sentences_with_iso_mapping"],
            "ISO rate %": r["iso_mapping_rate_percentage"],
            "ISO assignments": r["total_iso_control_assignments"],
            "Unique controls": r["unique_iso_controls_used"],
            "Top control": r["top_iso_control"],
        })

    top_cols = [
        "ModelId",
        "Total",
        "Pos %",
        "Neg %",
        "ISO mapped",
        "ISO rate %",
        "ISO assignments",
        "Unique controls",
        "Top control",
    ]

    write_csv(
        os.path.join(OUTPUT_DIR, f"table2_top{TOP_N}_models_by_iso_mapping.csv"),
        top_rows,
        top_cols,
    )

    write_latex_table(
        os.path.join(OUTPUT_DIR, f"table2_top{TOP_N}_models_by_iso_mapping.tex"),
        f"Top {TOP_N} models by ISO-mapped discussion evidence",
        "tab:top-models-iso-mapping",
        top_rows,
        top_cols,
    )


    profile_rows = []
    for r in top_models:
        out = {"ModelId": r["model_id"]}
        for cid, label_name in ISO_CONTROLS:
            out[cid] = level(to_int(r.get(cid, 0)))
        profile_rows.append(out)

    profile_cols = ["ModelId"] + [cid for cid, _ in ISO_CONTROLS]

    write_csv(
        os.path.join(OUTPUT_DIR, f"table3_top{TOP_N}_iso_profile_matrix.csv"),
        profile_rows,
        profile_cols,
    )


    iso_rows = []
    for cid, label_name in ISO_CONTROLS:
        total = sum(to_int(r.get(cid, 0)) for r in rows)


        iso_rows.append({
            "Control": cid,
            "Label": label_name,
            "Total assignments": total,
            "Share of all ISO assignments %": round(total / max(total_iso_assignments, 1) * 100, 4),
            "Share of all sentences %": round(total / max(total_sentences, 1) * 100, 4),
        })

    iso_rows.sort(key=lambda r: to_float(r["Total assignments"]), reverse=True)

    iso_cols = [
        "Control",
        "Label",
        "Total assignments",
        "Share of all ISO assignments %",
        "Share of all sentences %",
    ]

    write_csv(
        os.path.join(OUTPUT_DIR, "table4_iso_control_distribution.csv"),
        iso_rows,
        iso_cols,
    )

    write_latex_table(
        os.path.join(OUTPUT_DIR, "table4_iso_control_distribution.tex"),
        "Distribution of ISO/IEC 27001-aligned control assignments",
        "tab:iso-control-distribution",
        iso_rows,
        iso_cols,
    )


    top_per_control_rows = []

    for cid, label_name in ISO_CONTROLS:
        sorted_for_control = sorted(rows, key=lambda r: to_int(r.get(cid, 0)), reverse=True)
        top3 = [r for r in sorted_for_control if to_int(r.get(cid, 0)) > 0][:3]

        row = {
            "Control": cid,
            "Label": label_name,
            "Top model 1": "",
            "Count 1": "",
            "Top model 2": "",
            "Count 2": "",
            "Top model 3": "",
            "Count 3": "",
        }

        for i, r in enumerate(top3, start=1):
            row[f"Top model {i}"] = r["model_id"]
            row[f"Count {i}"] = r.get(cid, 0)

        top_per_control_rows.append(row)

    top_per_control_cols = [
        "Control",
        "Label",
        "Top model 1",
        "Count 1",
        "Top model 2",
        "Count 2",
        "Top model 3",
        "Count 3",
    ]

    write_csv(
        os.path.join(OUTPUT_DIR, "table5_top_models_per_iso_control.csv"),
        top_per_control_rows,
        top_per_control_cols,
    )

    write_latex_table(
        os.path.join(OUTPUT_DIR, "table5_top_models_per_iso_control.tex"),
        "Top models per ISO/IEC 27001-aligned control family",
        "tab:top-models-per-control",
        top_per_control_rows,
        top_per_control_cols,
    )

    print("Done.")
    print(f"Paper tables written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
