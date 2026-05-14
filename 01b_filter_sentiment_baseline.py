#!/usr/bin/env python3


"""
Baseline sentiment script for evaluation.

Input:
  data/Reviews_Collection/*.json

Output:
  data/Reviews_Filtered_Sentiment-BaselineMethods/*.json

Purpose:
  Baseline comparison against Hugging Face 3-model sentiment ensemble.

Methods:
  1. VADER standalone package
  2. TextBlob
  3. AFINN

Voting:
  - 2 or more methods vote pos -> keep as pos
  - 2 or more methods vote neg -> keep as neg
  - otherwise -> skip as neutral_or_uncertain

Important:
  - This is for evaluation/baseline.
  - Main method can still be Hugging Face ensemble.
  - No GPT.
  - No ISO mapping.
"""

import os
import argparse
import re
import json
from collections import Counter
from typing import Any, Dict, List, Tuple

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
from afinn import Afinn


INPUT_DIR = os.getenv("AISO_REVIEWS_DIR", "data/Reviews_Collection")
OUTPUT_DIR = os.getenv("AISO_BASELINE_SENTIMENT_DIR", "data/Reviews_Filtered_Sentiment-BaselineMethods")

MIN_CHARS = 8

MAX_FILES = int(os.getenv("MAX_FILES", "0"))
MAX_SENTENCES_PER_FILE = int(os.getenv("MAX_SENTENCES_PER_FILE", "0"))
PROGRESS_EVERY = int(os.getenv("PROGRESS_EVERY", "500"))

ENGLISH_LETTER_RATIO_THRESHOLD = float(
    os.getenv("ENGLISH_LETTER_RATIO_THRESHOLD", "0.90")
)


VADER_POS_THRESHOLD = float(os.getenv("VADER_POS_THRESHOLD", "0.05"))
VADER_NEG_THRESHOLD = float(os.getenv("VADER_NEG_THRESHOLD", "-0.05"))

TEXTBLOB_POS_THRESHOLD = float(os.getenv("TEXTBLOB_POS_THRESHOLD", "0.10"))
TEXTBLOB_NEG_THRESHOLD = float(os.getenv("TEXTBLOB_NEG_THRESHOLD", "-0.10"))

AFINN_POS_THRESHOLD = float(os.getenv("AFINN_POS_THRESHOLD", "1.0"))
AFINN_NEG_THRESHOLD = float(os.getenv("AFINN_NEG_THRESHOLD", "-1.0"))


NOISE_PATTERNS = re.compile(
    r"(<details>|</details>|<summary>|</summary>|codecov|coverage|build status|"
    r"coderabbit|auto-generated comment|summary by|review skipped|"
    r"^\|.*\|$|badge|!\[|<img|</?table|</?tr|</?td|</?th|<!--.*?-->|```|"
    r"^\s*[-=]{3,}\s*$)",
    re.I,
)

BOILERPLATE_PATTERNS = re.compile(
    r"("
    r"\bto clone this repository\b|"
    r"\bthen install dependencies\b|"
    r"\bthe app will open\b|"
    r"\bstreamlit run\b|"
    r"\bpip install\b|"
    r"\bnpm install\b|"
    r"\bconda install\b|"
    r"\bdependencies\s*:|"
    r"\bcore components\s*:|"
    r"\bdata structure\s*:|"
    r"\bml architecture\s*:|"
    r"\bdeployment\s*:|"
    r"\bfolder structure\b|"
    r"\bstarter files\b|"
    r"\bquickstart\b|"
    r"\barchitecture\b|"
    r"\btable of contents\b|"
    r"\blicense\s*:|"
    r"\busage\s*:|"
    r"\bexample\s*:|"
    r"\bconfiguration\s*:|"
    r"\binstallation\s*:|"
    r"\bgetting started\b|"
    r"\bsee translation\b|"
    r"\bchanged discussion status\b|"
    r"\bopened\b.*\bdiscussion\b"
    r")",
    re.I,
)

REVIEW_EVIDENCE_WORDS = re.compile(
    r"\b("
    r"good|great|excellent|works|working|useful|helpful|improve|improved|better|"
    r"bad|poor|worse|broken|bug|issue|problem|fail|failed|failure|crash|error|"
    r"missing|incorrect|wrong|slow|latency|not responding|outage|unavailable|"
    r"security|vulnerability|cve|exploit|patch|mitigation|threat|attack|"
    r"leak|leaked|leakage|pii|personal data|secret|token|api key|credential|"
    r"compliance|legal|gdpr|eu ai act|license|copyright|privacy|liability|"
    r"auth|authentication|authorization|rbac|permission|access control|"
    r"logging|log|audit trail|monitoring|alert|metrics|observability|"
    r"encrypt|encryption|tls|ssl|certificate|hash|checksum|signature|"
    r"sbom|aibom|cyclonedx|spdx|provenance|dependency|package|library|"
    r"verified|validated|codeql|dependency audit|test suite|security scan"
    r")\b",
    re.I,
)


def norm_space(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def counter_to_dict(counter: Counter) -> Dict[str, int]:
    return {str(k): int(v) for k, v in counter.items()}


def is_noise_sentence(text: str) -> bool:
    t = norm_space(text)

    if not t:
        return True

    if NOISE_PATTERNS.search(t):
        return True

    alnum = sum(ch.isalnum() for ch in t)
    if len(t) >= 8 and alnum / max(len(t), 1) < 0.45:
        return True

    return False


try:
    from langdetect import detect, DetectorFactory

    DetectorFactory.seed = 0
    HAS_LANGDETECT = True
except Exception:
    HAS_LANGDETECT = False


def english_letter_ratio(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]

    if not letters:
        return 0.0

    english_letters = [
        ch for ch in letters
        if "a" <= ch.lower() <= "z"
    ]

    return len(english_letters) / max(len(letters), 1)


def is_english(text: str) -> bool:
    t = norm_space(text)

    if not t:
        return False

    ratio = english_letter_ratio(t)

    if ratio < ENGLISH_LETTER_RATIO_THRESHOLD:
        return False

    if len(t) >= 20 and HAS_LANGDETECT:
        try:
            return detect(t) == "en"
        except Exception:
            return ratio >= ENGLISH_LETTER_RATIO_THRESHOLD

    return True


def is_meaningful_candidate(text: str) -> bool:
    t = norm_space(text)

    if not t or len(t) < MIN_CHARS:
        return False

    if is_noise_sentence(t):
        return False

    has_evidence = bool(REVIEW_EVIDENCE_WORDS.search(t))
    is_boilerplate = bool(BOILERPLATE_PATTERNS.search(t))

    if is_boilerplate and not has_evidence:
        return False

    if t.endswith("?") and not has_evidence:
        return False

    if re.match(r"^\s*#{1,6}\s+", t) and not has_evidence:
        return False

    if re.match(r"^\s*(fix|update|add|remove|clean up|modify|implement)\b", t, re.I):
        if not re.search(
            r"\b(bug|broken|fail|failed|error|security|vulnerability|leak|compliance|issue|problem|incorrect|wrong|missing)\b",
            t,
            re.I,
        ):
            return False

    return True


def normalize_final_score(polarity: str, scores: List[float]) -> float:
    if not scores:
        return 0.0

    avg = sum(scores) / len(scores)


    avg = max(-1.0, min(1.0, avg))

    if polarity == "pos":
        return round(abs(avg), 4)

    if polarity == "neg":
        return round(-abs(avg), 4)

    return 0.0


def iter_review_sentences(model_obj: Dict[str, Any]):
    reviews = (model_obj or {}).get("Reviews") or {}

    if not isinstance(reviews, dict):
        return

    for source, items in reviews.items():
        if not isinstance(items, list):
            continue

        for it in items:
            post = (it or {}).get("Post") or {}
            url = post.get("url") or ""
            sent = post.get("sentence") or ""

            if sent:
                yield source, url, sent


class BaselineSentimentEnsemble:
    def __init__(self) -> None:
        self.vader = SentimentIntensityAnalyzer()
        self.afinn = Afinn()

    @staticmethod
    def label_from_thresholds(score: float, pos_threshold: float, neg_threshold: float) -> str:
        if score >= pos_threshold:
            return "pos"
        if score <= neg_threshold:
            return "neg"
        return "neutral"

    def predict_one(self, text: str) -> Dict[str, Any]:
        t = norm_space(text)


        vader_score = float(self.vader.polarity_scores(t).get("compound", 0.0))
        vader_label = self.label_from_thresholds(
            vader_score,
            VADER_POS_THRESHOLD,
            VADER_NEG_THRESHOLD,
        )


        textblob_score = float(TextBlob(t).sentiment.polarity)
        textblob_label = self.label_from_thresholds(
            textblob_score,
            TEXTBLOB_POS_THRESHOLD,
            TEXTBLOB_NEG_THRESHOLD,
        )


        raw_afinn_score = float(self.afinn.score(t))
        afinn_label = self.label_from_thresholds(
            raw_afinn_score,
            AFINN_POS_THRESHOLD,
            AFINN_NEG_THRESHOLD,
        )


        afinn_normalized = max(-1.0, min(1.0, raw_afinn_score / 5.0))

        votes = {
            "vader": {
                "raw_score": round(vader_score, 4),
                "mapped_label": vader_label,
                "mapped_score": round(vader_score, 4),
            },
            "textblob": {
                "raw_score": round(textblob_score, 4),
                "mapped_label": textblob_label,
                "mapped_score": round(textblob_score, 4),
            },
            "afinn": {
                "raw_score": round(raw_afinn_score, 4),
                "mapped_label": afinn_label,
                "mapped_score": round(afinn_normalized, 4),
            },
        }

        vote_counts = Counter(v["mapped_label"] for v in votes.values())

        if vote_counts["pos"] >= 2:
            polarity = "pos"
        elif vote_counts["neg"] >= 2:
            polarity = "neg"
        else:
            polarity = "neutral"

        relevant_scores = [
            v["mapped_score"]
            for v in votes.values()
            if v["mapped_label"] == polarity
        ]

        polarity_score = normalize_final_score(polarity, relevant_scores)

        return {
            "polarity": polarity,
            "polarity_score": polarity_score,
            "baseline_votes": votes,
            "baseline_vote_counts": counter_to_dict(vote_counts),
        }


def make_file_summary(
    total_seen: int,
    out_rows: List[Dict[str, Any]],
    skipped_counts: Counter,
    source_counts: Counter,
    polarity_counts: Counter,
) -> Dict[str, Any]:
    skipped_not_meaningful = int(skipped_counts.get("not_meaningful_local", 0))
    skipped_non_english = int(skipped_counts.get("non_english", 0))
    skipped_noise_or_markup = int(skipped_counts.get("noise_or_markup", 0))
    skipped_too_short = int(skipped_counts.get("too_short", 0))
    skipped_neutral = int(skipped_counts.get("neutral_or_uncertain", 0))

    total_preprocessing_skipped = (
        skipped_not_meaningful
        + skipped_non_english
        + skipped_noise_or_markup
    )

    return {
        "total_sentences_seen": int(total_seen),
        "total_sentences_out": int(len(out_rows)),

        "skipped_not_meaningful": skipped_not_meaningful,
        "skipped_non_english": skipped_non_english,
        "skipped_noise_or_markup": skipped_noise_or_markup,
        "total_preprocessing_skipped": int(total_preprocessing_skipped),

        "skipped_neutral_or_uncertain": skipped_neutral,
        "skipped_too_short": skipped_too_short,
        "total_skipped": int(sum(skipped_counts.values())),

        "by_source": counter_to_dict(source_counts),
        "polarity_counts": counter_to_dict(polarity_counts),
    }


def make_run_summary(run_summary: Dict[str, Any]) -> Dict[str, Any]:
    skipped_counts = run_summary["skipped_counts"]

    skipped_not_meaningful = int(skipped_counts.get("not_meaningful_local", 0))
    skipped_non_english = int(skipped_counts.get("non_english", 0))
    skipped_noise_or_markup = int(skipped_counts.get("noise_or_markup", 0))
    skipped_too_short = int(skipped_counts.get("too_short", 0))
    skipped_neutral = int(skipped_counts.get("neutral_or_uncertain", 0))

    total_preprocessing_skipped = (
        skipped_not_meaningful
        + skipped_non_english
        + skipped_noise_or_markup
    )

    return {
        "input_dir": run_summary["input_dir"],
        "output_dir": run_summary["output_dir"],
        "files_found": run_summary["files_found"],
        "files_written": run_summary["files_written"],
        "files_skipped": run_summary["files_skipped"],
        "files_skipped_no_reviews": run_summary["files_skipped_no_reviews"],
        "files_skipped_no_pos_neg": run_summary["files_skipped_no_pos_neg"],

        "total_sentences_seen": run_summary["total_sentences_seen"],
        "total_after_local_filter": run_summary["total_after_local_filter"],
        "total_kept_pos_neg": run_summary["total_kept_pos_neg"],

        "skipped_not_meaningful": skipped_not_meaningful,
        "skipped_non_english": skipped_non_english,
        "skipped_noise_or_markup": skipped_noise_or_markup,
        "total_preprocessing_skipped": int(total_preprocessing_skipped),

        "skipped_neutral_or_uncertain": skipped_neutral,
        "skipped_too_short": skipped_too_short,
        "total_skipped": int(sum(skipped_counts.values())),

        "polarity_counts": counter_to_dict(run_summary["polarity_counts"]),
        "by_source": counter_to_dict(run_summary["by_source"]),

        "method": run_summary["method"],
    }


def main():
    global INPUT_DIR, OUTPUT_DIR
    parser = argparse.ArgumentParser(description="Run VADER/TextBlob/AFINN baseline sentiment ensemble.")
    parser.add_argument("--input", dest="input_dir", default=INPUT_DIR, help="Directory containing collected review JSON files.")
    parser.add_argument("--output", dest="output_dir", default=OUTPUT_DIR, help="Directory for baseline sentiment-filtered JSON output.")
    args = parser.parse_args()
    INPUT_DIR = args.input_dir
    OUTPUT_DIR = args.output_dir

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    files = [f for f in os.listdir(INPUT_DIR) if f.endswith(".json")]
    files.sort()

    if MAX_FILES > 0:
        files = files[:MAX_FILES]

    print(f"Input dir: {INPUT_DIR}")
    print(f"Output dir: {OUTPUT_DIR}")
    print(f"Files: {len(files)}")
    print("Baseline sentiment: VADER + TextBlob + AFINN majority voting")
    print("GPT: not used")
    print("ISO mapping: not done in this script")

    baseline = BaselineSentimentEnsemble()

    run_summary = {
        "input_dir": INPUT_DIR,
        "output_dir": OUTPUT_DIR,
        "files_found": len(files),
        "files_written": 0,
        "files_skipped": 0,
        "files_skipped_no_reviews": 0,
        "files_skipped_no_pos_neg": 0,

        "total_sentences_seen": 0,
        "total_after_local_filter": 0,
        "total_kept_pos_neg": 0,

        "skipped_counts": Counter(),
        "polarity_counts": Counter(),
        "by_source": Counter(),

        "method": {
            "filtering": "local_noise_english_meaningful_filter",
            "sentiment": "baseline_vader_textblob_afinn_majority_vote",
            "models": ["vaderSentiment", "TextBlob", "AFINN"],
            "kept_labels": ["pos", "neg"],
            "skipped_labels": ["neutral", "uncertain"],
            "english_filter": {
                "type": "general_english_letter_ratio_plus_langdetect",
                "english_letter_ratio_threshold": ENGLISH_LETTER_RATIO_THRESHOLD,
            },
            "thresholds": {
                "vader_pos": VADER_POS_THRESHOLD,
                "vader_neg": VADER_NEG_THRESHOLD,
                "textblob_pos": TEXTBLOB_POS_THRESHOLD,
                "textblob_neg": TEXTBLOB_NEG_THRESHOLD,
                "afinn_pos": AFINN_POS_THRESHOLD,
                "afinn_neg": AFINN_NEG_THRESHOLD,
            },
        },
    }

    for file_idx, fname in enumerate(files, start=1):
        in_path = os.path.join(INPUT_DIR, fname)

        try:
            with open(in_path, "r", encoding="utf-8") as f:
                obj = json.load(f)
        except Exception as e:
            print(f"[{file_idx}/{len(files)}] Skip {fname}: {e}")
            run_summary["files_skipped"] += 1
            continue

        model_id = obj.get("ModelId") or obj.get("modelId") or ""
        model_url = obj.get("Url") or obj.get("url") or (
            f"https://huggingface.co/{model_id}" if model_id else ""
        )

        if not model_id:
            print(f"[{file_idx}/{len(files)}] Skip {fname}: missing ModelId")
            run_summary["files_skipped"] += 1
            continue

        print(f"[{file_idx}/{len(files)}] Start {fname}")

        out_rows: List[Dict[str, Any]] = []

        skipped_counts = Counter()
        polarity_counts = Counter()
        source_counts = Counter()

        total_seen = 0

        for source, url, sent in iter_review_sentences(obj):
            total_seen += 1
            run_summary["total_sentences_seen"] += 1

            if MAX_SENTENCES_PER_FILE > 0 and total_seen > MAX_SENTENCES_PER_FILE:
                break

            if PROGRESS_EVERY > 0 and total_seen % PROGRESS_EVERY == 0:
                print(
                    f"  {fname}: seen={total_seen}, kept={len(out_rows)}, "
                    f"skipped={sum(skipped_counts.values())}"
                )

            sent = norm_space(sent)

            if not sent or len(sent) < MIN_CHARS:
                skipped_counts["too_short"] += 1
                run_summary["skipped_counts"]["too_short"] += 1
                continue

            if is_noise_sentence(sent):
                skipped_counts["noise_or_markup"] += 1
                run_summary["skipped_counts"]["noise_or_markup"] += 1
                continue

            if not is_english(sent):
                skipped_counts["non_english"] += 1
                run_summary["skipped_counts"]["non_english"] += 1
                continue

            if not is_meaningful_candidate(sent):
                skipped_counts["not_meaningful_local"] += 1
                run_summary["skipped_counts"]["not_meaningful_local"] += 1
                continue

            run_summary["total_after_local_filter"] += 1

            pred = baseline.predict_one(sent)
            pol = pred["polarity"]

            if pol == "neutral":
                skipped_counts["neutral_or_uncertain"] += 1
                run_summary["skipped_counts"]["neutral_or_uncertain"] += 1
                continue

            polarity_counts[pol] += 1
            run_summary["polarity_counts"][pol] += 1

            source_counts[source] += 1
            run_summary["by_source"][source] += 1

            out_rows.append({
                "source": source,
                "url": url,
                "sentence": sent,
                "polarity": pol,
                "polarity_score": pred["polarity_score"],
                "sentiment_method": "baseline_vader_textblob_afinn_majority_vote",
                "baseline_votes": pred["baseline_votes"],
                "baseline_vote_counts": pred["baseline_vote_counts"],
            })

            run_summary["total_kept_pos_neg"] += 1

        if total_seen == 0:
            print(f"[{file_idx}/{len(files)}] Skip {fname}: no review sentences")
            run_summary["files_skipped"] += 1
            run_summary["files_skipped_no_reviews"] += 1
            continue

        if len(out_rows) == 0:
            print(f"[{file_idx}/{len(files)}] Skip {fname}: no pos/neg baseline evidence")
            run_summary["files_skipped"] += 1
            run_summary["files_skipped_no_pos_neg"] += 1
            continue

        out_obj = {
            "ModelId": model_id,
            "Url": model_url,
            "Analysis": {
                "Sentences": out_rows,
                "Summary": make_file_summary(
                    total_seen=total_seen,
                    out_rows=out_rows,
                    skipped_counts=skipped_counts,
                    source_counts=source_counts,
                    polarity_counts=polarity_counts,
                ),
            },
        }

        out_path = os.path.join(OUTPUT_DIR, fname)

        try:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(out_obj, f, indent=2, ensure_ascii=False)

            run_summary["files_written"] += 1

            print(
                f"[{file_idx}/{len(files)}] Wrote {fname} "
                f"(seen: {total_seen}, kept: {len(out_rows)}, skipped: {sum(skipped_counts.values())})"
            )

        except Exception as e:
            print(f"[{file_idx}/{len(files)}] Failed write {fname}: {e}")
            run_summary["files_skipped"] += 1

    final_summary = make_run_summary(run_summary)

    summary_path = os.path.join(
        OUTPUT_DIR,
        "_run_summary_baseline_vader_textblob_afinn.json",
    )

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2, ensure_ascii=False)

    print("\nDone.")
    print(f"Run summary written to: {summary_path}")
    print(json.dumps(final_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
