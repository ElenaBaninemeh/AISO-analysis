#!/usr/bin/env python3


"""
Phase 2A: Local filtering + Hugging Face sentiment ensemble.

Input:
  data/Reviews_Collection/*.json

Output:
  data/Reviews_Filtered_Sentiment-HFMethods/*.json

Purpose:
  Prepare filtered positive/negative review evidence before GPT ISO/IEC 27001 mapping.

What this script does:
  1. Removes obvious noise / markup.
  2. Removes non-English reviews using a general English-letter filter.
  3. Removes non-meaningful / README / boilerplate text.
  4. Runs 3 Hugging Face sentiment models locally.
  5. Uses majority voting:
       - 2 or more models vote pos -> keep as pos
       - 2 or more models vote neg -> keep as neg
       - otherwise -> skip as neutral_or_uncertain
  6. Writes one filtered JSON file per model only if useful pos/neg evidence exists.

Important:
  - No GPT.
  - No OpenAI API key.
  - No NLTK.
  - No ISO/IEC 27001 mapping.
  - No ISO/IEC 27005.
"""

import os
import argparse


os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import re
import json
import warnings
from collections import Counter
from typing import Any, Dict, List, Tuple, Optional

warnings.filterwarnings("ignore")


INPUT_DIR = os.getenv("AISO_REVIEWS_DIR", "data/Reviews_Collection")
OUTPUT_DIR = os.getenv("AISO_SENTIMENT_DIR", "data/Reviews_Filtered_Sentiment-HFMethods")

MIN_CHARS = 8


LOCAL_SENTIMENT_BATCH_SIZE = int(os.getenv("LOCAL_SENTIMENT_BATCH_SIZE", "32"))


MAX_FILES = int(os.getenv("MAX_FILES", "0"))
MAX_SENTENCES_PER_FILE = int(os.getenv("MAX_SENTENCES_PER_FILE", "0"))

PROGRESS_EVERY = int(os.getenv("PROGRESS_EVERY", "500"))


BINARY_MODEL_CONFIDENCE_THRESHOLD = float(
    os.getenv("BINARY_MODEL_CONFIDENCE_THRESHOLD", "0.70")
)


ENGLISH_LETTER_RATIO_THRESHOLD = float(
    os.getenv("ENGLISH_LETTER_RATIO_THRESHOLD", "0.90")
)


LOCAL_DEVICE = int(os.getenv("LOCAL_DEVICE", "-1"))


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


def clamp_float(value: Any, lo: float, hi: float, default: float = 0.0) -> float:
    try:
        x = float(value)
    except Exception:
        x = default
    return max(lo, min(hi, x))


def normalize_polarity_score(polarity: str, score: float) -> float:
    score = clamp_float(score, -1.0, 1.0, default=0.0)

    if polarity == "neg" and score > 0:
        score = -score

    if polarity == "pos" and score < 0:
        score = abs(score)

    return round(score, 4)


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


def silence_huggingface_logs() -> None:
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
    except Exception:
        pass

    try:
        from huggingface_hub.utils import disable_progress_bars
        disable_progress_bars()
    except Exception:
        pass


try:
    from langdetect import detect, DetectorFactory

    DetectorFactory.seed = 0
    HAS_LANGDETECT = True
except Exception:
    HAS_LANGDETECT = False


def english_letter_ratio(text: str) -> float:
    """
    Measures how many alphabetic characters are English A-Z letters.
    This avoids targeting any specific non-English language.
    """
    letters = [ch for ch in text if ch.isalpha()]

    if not letters:
        return 0.0

    english_letters = [
        ch for ch in letters
        if "a" <= ch.lower() <= "z"
    ]

    return len(english_letters) / max(len(letters), 1)


def is_english(text: str) -> bool:
    """
    Strict English filter.

    Keeps sentences that are mostly English alphabet text.
    Rejects mixed-language text when too many alphabetic characters are not A-Z.

    Allows:
      - punctuation
      - numbers
      - URLs
      - code tokens
      - error messages

    Rejects:
      - mostly non-English text
      - mixed-language text with many non-English letters
    """
    t = norm_space(text)

    if not t:
        return False

    ratio = english_letter_ratio(t)

    if ratio < ENGLISH_LETTER_RATIO_THRESHOLD:
        return False


    if len(t) >= 20 and HAS_LANGDETECT:
        try:
            detected = detect(t)
            if detected != "en":
                return False
        except Exception:
            return ratio >= ENGLISH_LETTER_RATIO_THRESHOLD

    return True


def is_meaningful_candidate(text: str) -> bool:
    """
    Strict local pre-filter.

    Assumes English has already been checked.
    Removes README/setup/project-description text unless it contains clear review evidence.
    """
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


class LocalSentimentEnsemble:
    """
    Uses 3 Hugging Face sentiment models.

    Voting:
      - 2+ pos => pos
      - 2+ neg => neg
      - otherwise => neutral_or_uncertain

    Important:
      RoBERTa/BERTweet need shorter max_length.
      Using 512 for all models can cause index errors.
    """

    def __init__(self) -> None:
        silence_huggingface_logs()

        try:
            from transformers import pipeline
        except Exception as e:
            raise RuntimeError(
                "transformers is not installed.\n"
                "Install dependencies with:\n"
                "python3 -m pip install --upgrade transformers torch langdetect"
            ) from e

        self.models = [
            {
                "name": "distilbert-sst2",
                "model": os.getenv(
                    "SENT_MODEL_1",
                    "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
                ),
                "max_length": 512,
            },
            {
                "name": "twitter-roberta",
                "model": os.getenv(
                    "SENT_MODEL_2",
                    "cardiffnlp/twitter-roberta-base-sentiment-latest",
                ),
                "max_length": 128,
            },
            {
                "name": "bertweet",
                "model": os.getenv(
                    "SENT_MODEL_3",
                    "finiteautomata/bertweet-base-sentiment-analysis",
                ),
                "max_length": 128,
            },
        ]

        self.pipes = []
        self.model_max_lengths: Dict[str, int] = {}

        print("Loading Hugging Face sentiment models once, because useful candidates were found...")

        for m in self.models:
            print(f"  Loading {m['name']}")

            clf = pipeline(
                "text-classification",
                model=m["model"],
                tokenizer=m["model"],
                device=LOCAL_DEVICE,
            )

            self.pipes.append((m["name"], clf))
            self.model_max_lengths[m["name"]] = int(m.get("max_length", 128))

        print("Sentiment models loaded.")

    @staticmethod
    def map_label(model_name: str, raw_label: str, score: float) -> Tuple[str, float]:
        label = str(raw_label or "").lower().strip()
        score = float(score or 0.0)

        if model_name == "distilbert-sst2":
            if score < BINARY_MODEL_CONFIDENCE_THRESHOLD:
                return "neutral", score
            if "positive" in label or label == "pos":
                return "pos", score
            if "negative" in label or label == "neg":
                return "neg", score
            return "neutral", score

        if model_name == "twitter-roberta":
            if label in {"label_0", "negative", "neg"}:
                return "neg", score
            if label in {"label_1", "neutral", "neu"}:
                return "neutral", score
            if label in {"label_2", "positive", "pos"}:
                return "pos", score
            return "neutral", score

        if model_name == "bertweet":
            if label in {"neg", "negative", "label_0"}:
                return "neg", score
            if label in {"neu", "neutral", "label_1"}:
                return "neutral", score
            if label in {"pos", "positive", "label_2"}:
                return "pos", score
            return "neutral", score

        return "neutral", score

    @staticmethod
    def one_best_output(raw_output: Any) -> Dict[str, Any]:
        if isinstance(raw_output, dict):
            return raw_output

        if isinstance(raw_output, list) and raw_output:
            if isinstance(raw_output[0], dict):
                return max(raw_output, key=lambda x: float(x.get("score", 0.0)))

        return {"label": "neutral", "score": 0.0}

    def predict_batch(self, sentences: List[str]) -> List[Dict[str, Any]]:
        all_outputs: Dict[str, List[Any]] = {}

        for model_name, clf in self.pipes:
            max_len = self.model_max_lengths.get(model_name, 128)

            outputs = clf(
                sentences,
                batch_size=LOCAL_SENTIMENT_BATCH_SIZE,
                truncation=True,
                max_length=max_len,
            )

            all_outputs[model_name] = outputs

        results = []

        for i, _sentence in enumerate(sentences):
            votes = {}
            vote_counts = Counter()

            for model_name, _clf in self.pipes:
                raw = self.one_best_output(all_outputs[model_name][i])
                raw_label = str(raw.get("label", ""))
                raw_score = float(raw.get("score", 0.0))

                mapped_label, mapped_score = self.map_label(
                    model_name,
                    raw_label,
                    raw_score,
                )

                votes[model_name] = {
                    "raw_label": raw_label,
                    "raw_score": round(raw_score, 4),
                    "mapped_label": mapped_label,
                    "mapped_score": round(mapped_score, 4),
                }

                vote_counts[mapped_label] += 1

            if vote_counts["pos"] >= 2:
                polarity = "pos"
            elif vote_counts["neg"] >= 2:
                polarity = "neg"
            else:
                polarity = "neutral"

            if polarity in {"pos", "neg"}:
                relevant_scores = [
                    v["mapped_score"]
                    for v in votes.values()
                    if v["mapped_label"] == polarity
                ]
                avg_conf = sum(relevant_scores) / max(len(relevant_scores), 1)
                signed_score = avg_conf if polarity == "pos" else -avg_conf
            else:
                signed_score = 0.0

            results.append({
                "polarity": polarity,
                "polarity_score": normalize_polarity_score(polarity, signed_score),
                "sentiment_votes": votes,
                "sentiment_vote_counts": counter_to_dict(vote_counts),
            })

        return results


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
    parser = argparse.ArgumentParser(description="Filter collected review data and apply Hugging Face sentiment ensemble.")
    parser.add_argument("--input", dest="input_dir", default=INPUT_DIR, help="Directory containing collected review JSON files.")
    parser.add_argument("--output", dest="output_dir", default=OUTPUT_DIR, help="Directory for sentiment-filtered JSON output.")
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
    print(f"Local sentiment batch size: {LOCAL_SENTIMENT_BATCH_SIZE}")
    print("Sentiment: 3 Hugging Face models, majority voting")
    print("GPT: not used")
    print("NLTK: not used")
    print("ISO mapping: not done in this script")

    sentiment_ensemble: Optional[LocalSentimentEnsemble] = None

    def get_sentiment_ensemble() -> LocalSentimentEnsemble:
        nonlocal sentiment_ensemble

        if sentiment_ensemble is None:
            sentiment_ensemble = LocalSentimentEnsemble()

        return sentiment_ensemble

    method_models = [
        os.getenv(
            "SENT_MODEL_1",
            "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        ),
        os.getenv(
            "SENT_MODEL_2",
            "cardiffnlp/twitter-roberta-base-sentiment-latest",
        ),
        os.getenv(
            "SENT_MODEL_3",
            "finiteautomata/bertweet-base-sentiment-analysis",
        ),
    ]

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
            "sentiment": "huggingface_3_model_majority_vote",
            "models": method_models,
            "kept_labels": ["pos", "neg"],
            "skipped_labels": ["neutral", "uncertain"],
            "english_filter": {
                "type": "general_english_letter_ratio_plus_langdetect",
                "english_letter_ratio_threshold": ENGLISH_LETTER_RATIO_THRESHOLD,
            },
            "model_max_lengths": {
                "distilbert-sst2": 512,
                "twitter-roberta": 128,
                "bertweet": 128,
            },
        },
    }

    global_sentence_index = 0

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
        local_candidates: List[Dict[str, Any]] = []

        skipped_counts = Counter()
        polarity_counts = Counter()
        source_counts = Counter()

        total_seen = 0

        def flush_sentiment_batch() -> None:
            nonlocal local_candidates

            if not local_candidates:
                return

            ensemble = get_sentiment_ensemble()

            sentences = [x["sentence"] for x in local_candidates]
            predictions = ensemble.predict_batch(sentences)

            for item, pred in zip(local_candidates, predictions):
                pol = pred["polarity"]

                if pol == "neutral":
                    skipped_counts["neutral_or_uncertain"] += 1
                    run_summary["skipped_counts"]["neutral_or_uncertain"] += 1
                    continue

                polarity_counts[pol] += 1
                run_summary["polarity_counts"][pol] += 1

                source = item["source"]
                source_counts[source] += 1
                run_summary["by_source"][source] += 1

                out_rows.append({
                    "source": source,
                    "url": item["url"],
                    "sentence": item["sentence"],
                    "polarity": pol,
                    "polarity_score": pred["polarity_score"],
                    "sentiment_method": "huggingface_3_model_majority_vote",
                    "sentiment_votes": pred["sentiment_votes"],
                    "sentiment_vote_counts": pred["sentiment_vote_counts"],
                })

                run_summary["total_kept_pos_neg"] += 1

            local_candidates = []

        for source, url, sent in iter_review_sentences(obj):
            total_seen += 1
            run_summary["total_sentences_seen"] += 1

            if MAX_SENTENCES_PER_FILE > 0 and total_seen > MAX_SENTENCES_PER_FILE:
                break

            if PROGRESS_EVERY > 0 and total_seen % PROGRESS_EVERY == 0:
                print(
                    f"  {fname}: seen={total_seen}, candidates={len(local_candidates)}, "
                    f"kept={len(out_rows)}, skipped={sum(skipped_counts.values())}"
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

            global_sentence_index += 1
            run_summary["total_after_local_filter"] += 1

            local_candidates.append({
                "index": global_sentence_index,
                "source": source,
                "url": url,
                "sentence": sent,
            })

            if len(local_candidates) >= LOCAL_SENTIMENT_BATCH_SIZE:
                flush_sentiment_batch()

        flush_sentiment_batch()

        if total_seen == 0:
            print(f"[{file_idx}/{len(files)}] Skip {fname}: no review sentences")
            run_summary["files_skipped"] += 1
            run_summary["files_skipped_no_reviews"] += 1
            continue

        if len(out_rows) == 0:
            print(f"[{file_idx}/{len(files)}] Skip {fname}: no pos/neg review evidence")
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
        "_run_summary_phase2a_local_sentiment_ensemble.json",
    )

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2, ensure_ascii=False)

    print("\nDone.")
    print(f"Run summary written to: {summary_path}")
    print(json.dumps(final_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
