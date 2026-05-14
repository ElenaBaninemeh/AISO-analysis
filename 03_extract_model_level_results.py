#!/usr/bin/env python3


"""
Extract model-level result table from Script 2 output.

Input:
  data/Reviews_ISO27001_GPT_From_Filtered/*.json

Output:
  outputs/Phase2B_Tables/model_level_results.csv

Purpose:
  One row per model, including:
  - polarity counts
  - sentiment agreement counts
  - ISO mapping counts
  - ISO control-family counts
  - ISO domain counts
"""

import os
import argparse
import csv
import json
from collections import Counter, defaultdict
from typing import Any, Dict, List


INPUT_DIR = os.getenv("AISO_ISO_MAPPING_DIR", "data/Reviews_ISO27001_GPT_From_Filtered")
OUTPUT_DIR = os.getenv("AISO_TABLES_DIR", "outputs/Phase2B_Tables")

ISO_CONTROLS = [
    "A.5.21",
    "A.5.23",
    "A.5.31",
    "A.8.3",
    "A.8.12",
    "A.8.15",
    "A.8.16",
    "A.8.24",
    "A.8.29",
]

ISO_LABELS = {
    "A.5.21": "ICT supply chain security",
    "A.5.23": "Cloud services security",
    "A.5.31": "Legal / compliance requirements",
    "A.8.3": "Access control / authorization",
    "A.8.12": "Data leakage prevention",
    "A.8.15": "Logging",
    "A.8.16": "Monitoring",
    "A.8.24": "Cryptography",
    "A.8.29": "Security testing / vulnerability handling",
}


def norm(value: Any) -> str:
    return str(value or "").strip()


def safe_pct(num: int, den: int) -> float:
    if den == 0:
        return 0.0
    return round((num / den) * 100, 4)


def get_winning_votes(row: Dict[str, Any]) -> int:
    polarity = norm(row.get("polarity"))
    vote_counts = row.get("sentiment_vote_counts", {})

    if not isinstance(vote_counts, dict):
        return 0

    try:
        return int(vote_counts.get(polarity, 0))
    except Exception:
        return 0


def main():
    global INPUT_DIR, OUTPUT_DIR
    parser = argparse.ArgumentParser(description="Aggregate ISO-mapped sentence records into model-level result tables.")
    parser.add_argument("--input", dest="input_dir", default=INPUT_DIR, help="Directory containing ISO-mapped JSON files.")
    parser.add_argument("--output", dest="output_dir", default=OUTPUT_DIR, help="Directory for model-level CSV outputs.")
    args = parser.parse_args()
    INPUT_DIR = args.input_dir
    OUTPUT_DIR = args.output_dir

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    files = [
        f for f in os.listdir(INPUT_DIR)
        if f.endswith(".json") and not f.startswith("_run_summary")
    ]
    files.sort()

    model_rows = []

    for fname in files:
        path = os.path.join(INPUT_DIR, fname)

        try:
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
        except Exception as e:
            print(f"Skip {fname}: {e}")
            continue

        model_id = norm(obj.get("ModelId") or obj.get("modelId"))
        model_url = norm(obj.get("Url") or obj.get("url"))

        analysis = obj.get("Analysis", {})
        sentences = analysis.get("Sentences", [])

        if not isinstance(sentences, list):
            continue

        polarity_counts = Counter()
        source_counts = Counter()

        iso_control_counts = Counter()
        iso_domain_counts = Counter()

        full_agreement_count = 0
        majority_agreement_count = 0
        unknown_agreement_count = 0
        agreement_sum = 0.0

        total_sentences = 0
        sentences_with_iso_mapping = 0
        no_iso_mapping = 0
        total_iso_control_assignments = 0

        for row in sentences:
            if not isinstance(row, dict):
                continue

            total_sentences += 1

            polarity = norm(row.get("polarity"))
            source = norm(row.get("source"))

            polarity_counts[polarity] += 1
            source_counts[source] += 1

            winning_votes = get_winning_votes(row)

            if winning_votes == 3:
                full_agreement_count += 1
                agreement_sum += 1.0
            elif winning_votes == 2:
                majority_agreement_count += 1
                agreement_sum += 2 / 3
            else:
                unknown_agreement_count += 1
                agreement_sum += 0.0

            controls = row.get("iso27001_controls", [])
            domains = row.get("iso27001_domains", [])

            if not isinstance(controls, list):
                controls = []

            if not isinstance(domains, list):
                domains = []

            if controls:
                sentences_with_iso_mapping += 1
            else:
                no_iso_mapping += 1

            for control in controls:
                control = norm(control)
                if control:
                    iso_control_counts[control] += 1
                    total_iso_control_assignments += 1

            for domain in domains:
                domain = norm(domain)
                if domain:
                    iso_domain_counts[domain] += 1

        if total_sentences == 0:
            continue

        positive_count = polarity_counts.get("pos", 0)
        negative_count = polarity_counts.get("neg", 0)

        github_count = source_counts.get("GitHub", 0)
        hf_count = source_counts.get("HF", 0)
        hackernews_count = source_counts.get("HackerNews", 0)

        unique_iso_controls = sum(
            1 for c in ISO_CONTROLS if iso_control_counts.get(c, 0) > 0
        )


        if iso_control_counts:
            top_control, top_control_count = iso_control_counts.most_common(1)[0]
            top_control_label = ISO_LABELS.get(top_control, "")
        else:
            top_control = ""
            top_control_count = 0
            top_control_label = ""

        result = {
            "model_id": model_id,
            "model_url": model_url,

            "total_sentences": total_sentences,

            "positive_count": positive_count,
            "negative_count": negative_count,
            "positive_percentage": safe_pct(positive_count, total_sentences),
            "negative_percentage": safe_pct(negative_count, total_sentences),

            "full_agreement_3_of_3": full_agreement_count,
            "majority_agreement_2_of_3": majority_agreement_count,
            "unknown_agreement": unknown_agreement_count,
            "full_agreement_percentage": safe_pct(full_agreement_count, total_sentences),
            "majority_agreement_percentage": safe_pct(majority_agreement_count, total_sentences),
            "average_sentiment_agreement": round(agreement_sum / total_sentences, 4),

            "github_sentences": github_count,
            "hf_sentences": hf_count,
            "hackernews_sentences": hackernews_count,

            "sentences_with_iso_mapping": sentences_with_iso_mapping,
            "no_iso_mapping": no_iso_mapping,
            "iso_mapping_rate_percentage": safe_pct(sentences_with_iso_mapping, total_sentences),

            "total_iso_control_assignments": total_iso_control_assignments,
            "unique_iso_controls_used": unique_iso_controls,

            "top_iso_control": top_control,
            "top_iso_control_label": top_control_label,
            "top_iso_control_count": top_control_count,

            "Organizational": iso_domain_counts.get("Organizational", 0),
            "Technological": iso_domain_counts.get("Technological", 0),
        }

        for control in ISO_CONTROLS:
            result[control] = iso_control_counts.get(control, 0)

        model_rows.append(result)


    model_rows.sort(
        key=lambda r: (
            int(r["sentences_with_iso_mapping"]),
            int(r["total_iso_control_assignments"]),
            int(r["total_sentences"]),
        ),
        reverse=True,
    )

    fieldnames = [
        "model_id",
        "model_url",

        "total_sentences",

        "positive_count",
        "negative_count",
        "positive_percentage",
        "negative_percentage",

        "full_agreement_3_of_3",
        "majority_agreement_2_of_3",
        "unknown_agreement",
        "full_agreement_percentage",
        "majority_agreement_percentage",
        "average_sentiment_agreement",

        "github_sentences",
        "hf_sentences",
        "hackernews_sentences",

        "sentences_with_iso_mapping",
        "no_iso_mapping",
        "iso_mapping_rate_percentage",

        "total_iso_control_assignments",
        "unique_iso_controls_used",

        "top_iso_control",
        "top_iso_control_label",
        "top_iso_control_count",

        "A.5.21",
        "A.5.23",
        "A.5.31",
        "A.8.3",
        "A.8.12",
        "A.8.15",
        "A.8.16",
        "A.8.24",
        "A.8.29",

        "Organizational",
        "Technological",
    ]

    out_path = os.path.join(OUTPUT_DIR, "model_level_results.csv")

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(model_rows)

    print("Done.")
    print(f"Models written: {len(model_rows)}")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
