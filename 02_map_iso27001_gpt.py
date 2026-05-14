#!/usr/bin/env python3


"""
Phase 2B: GPT ISO/IEC 27001 mapping only.

Input:
  data/Reviews_Filtered_Sentiment-HFMethods/*.json

Output:
  data/Reviews_ISO27001_GPT_From_Filtered/*.json

What this script does:
  1. Reads the filtered sentiment output from Script 1.
  2. Keeps existing polarity from Hugging Face majority voting.
  3. Sends batches of pos/neg review sentences to GPT.
  4. GPT maps each sentence to ISO/IEC 27001 controls only.
  5. GPT does NOT classify sentiment.
  6. GPT does NOT decide English/non-English.
  7. GPT does NOT decide meaningful/not meaningful.
  8. No ISO/IEC 27005.
  9. No iso_score.

Important:
  - Use SKIP_EXISTING_OUTPUT=1 to resume without paying again for completed files.
"""

import os
import argparse
import re
import json
import time
from collections import Counter
from typing import Dict, Any, List, Optional

from openai import OpenAI


INPUT_DIR = os.getenv("AISO_SENTIMENT_DIR", "data/Reviews_Filtered_Sentiment-HFMethods")
OUTPUT_DIR = os.getenv("AISO_ISO_MAPPING_DIR", "data/Reviews_ISO27001_GPT_From_Filtered")

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

GPT_BATCH_SIZE = int(os.getenv("GPT_BATCH_SIZE", "50"))

MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "8000"))

MAX_GPT_RETRIES = int(os.getenv("MAX_GPT_RETRIES", "3"))

GPT_SLEEP_SECONDS = float(os.getenv("GPT_SLEEP_SECONDS", "0"))


SKIP_EXISTING_OUTPUT = os.getenv("SKIP_EXISTING_OUTPUT", "1") == "1"


MAX_FILES = int(os.getenv("MAX_FILES", "0"))
MAX_SENTENCES_PER_FILE = int(os.getenv("MAX_SENTENCES_PER_FILE", "0"))

PROGRESS_EVERY = int(os.getenv("PROGRESS_EVERY", "100"))


ISO27001_CONTROL_META: Dict[str, Dict[str, str]] = {
    "A.5.21": {
        "domain": "Organizational",
        "label": "ICT supply chain security",
    },
    "A.5.23": {
        "domain": "Organizational",
        "label": "Cloud services security",
    },
    "A.5.31": {
        "domain": "Organizational",
        "label": "Legal / compliance requirements",
    },
    "A.8.3": {
        "domain": "Technological",
        "label": "Access control / authorization",
    },
    "A.8.12": {
        "domain": "Technological",
        "label": "Data leakage prevention",
    },
    "A.8.15": {
        "domain": "Technological",
        "label": "Logging",
    },
    "A.8.16": {
        "domain": "Technological",
        "label": "Monitoring",
    },
    "A.8.24": {
        "domain": "Technological",
        "label": "Cryptography",
    },
    "A.8.29": {
        "domain": "Technological",
        "label": "Security testing / vulnerability handling",
    },
}

ALLOWED_ISO_CONTROLS = set(ISO27001_CONTROL_META.keys())


def require_openai_client() -> OpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set.\n"
            "Set it in your terminal before running the script:\n"
            'export OPENAI_API_KEY="your_new_key_here"\n'
            "Do not paste the real key inside this Python file."
        )

    return OpenAI()


_CLIENT = require_openai_client()


def norm_space(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def counter_to_dict(counter: Counter) -> Dict[str, int]:
    return {str(k): int(v) for k, v in counter.items()}


def extract_response_text(response: Any) -> str:
    text = getattr(response, "output_text", None)

    if text:
        return str(text).strip()

    try:
        parts = []
        for item in response.output:
            for content in getattr(item, "content", []) or []:
                if getattr(content, "type", "") in {"output_text", "text"}:
                    parts.append(getattr(content, "text", ""))

        return "\n".join(parts).strip()

    except Exception:
        return ""


def add_usage_to_summary(response: Any, run_summary: Dict[str, Any]) -> None:
    usage = getattr(response, "usage", None)

    if not usage:
        return

    input_tokens = (
        getattr(usage, "input_tokens", None)
        or getattr(usage, "prompt_tokens", None)
        or 0
    )

    output_tokens = (
        getattr(usage, "output_tokens", None)
        or getattr(usage, "completion_tokens", None)
        or 0
    )

    try:
        input_tokens = int(input_tokens)
    except Exception:
        input_tokens = 0

    try:
        output_tokens = int(output_tokens)
    except Exception:
        output_tokens = 0

    run_summary["api_usage"]["input_tokens"] += input_tokens
    run_summary["api_usage"]["output_tokens"] += output_tokens
    run_summary["api_usage"]["total_tokens"] += input_tokens + output_tokens


    input_cost_per_1m = float(os.getenv("OPENAI_INPUT_COST_PER_1M", "0.15"))
    output_cost_per_1m = float(os.getenv("OPENAI_OUTPUT_COST_PER_1M", "0.60"))

    estimated_cost = (
        input_tokens / 1_000_000 * input_cost_per_1m
        + output_tokens / 1_000_000 * output_cost_per_1m
    )

    run_summary["api_usage"]["estimated_cost_usd"] += estimated_cost


GPT_ISO_MAPPING_PROMPT = """
You are mapping software/model review sentences to ISO/IEC 27001:2022 controls.

You will receive a JSON array of input review sentences.
Each sentence already has sentiment polarity from a separate local sentiment ensemble.

Your only task:
Map each sentence to zero or more ISO/IEC 27001 controls from the allowed list.

Important:
- Return exactly one result for every input sentence, using the same index.
- Do not classify sentiment.
- Do not change the given polarity.
- Do not decide English/non-English.
- Do not decide meaningful/not meaningful.
- Use only the allowed ISO control IDs listed below.
- Do not invent ISO control IDs.
- Do not output copyrighted ISO standard text.
- If no control clearly applies, return an empty iso27001_mappings list.
- A sentence may map to multiple controls.
- Prefer no ISO mapping over a weak or vague mapping.
- Keep each reason short: one sentence only.
- If the sentence is only general praise, thanks, apology, greeting, or social text, return no mapping.
- If the sentence is only a generic bug or quality complaint with no security, privacy, compliance,
  cloud, access-control, logging, monitoring, cryptography, or supply-chain relevance, return no mapping.
- Do not map generic software quality, README, installation, documentation, or feature-description text
  to ISO controls unless there is clear security, privacy, compliance, access-control, logging,
  monitoring, cryptography, cloud-service, or supply-chain relevance.
- Do not map to A.8.12 unless the sentence clearly mentions data leakage, PII, personal data,
  secrets, tokens, API keys, credentials, exfiltration, sensitive workflows with exposure risk,
  or sensitive data exposure.
- Do not map to A.8.29 unless the sentence clearly relates to security testing, vulnerability handling,
  CVEs, exploits, CodeQL/security scan results, threat modeling, security validation,
  security-relevant acceptance testing, or blocking attacks.
- Do not map ordinary bugs, crashes, errors, missing files, or quality problems to A.8.29 unless
  security testing or security validation is clearly involved.
- Do not map CodeQL results, dependency audit results, test suite results, or vulnerability scan
  statements to A.8.15 unless the sentence explicitly mentions logs, logging, audit logs, trace logs,
  or audit trails.
- For security scans, CodeQL, dependency audit, vulnerability testing, test suite security results,
  or security validation, use A.8.29 when security testing relevance is clear.

Allowed ISO/IEC 27001 controls:

A.5.21 - ICT supply chain security
Use for dependency risk, third-party package/library risk, SBOM, AIBOM, provenance,
remote code, untrusted artifacts, missing package/model files when artifact integrity is relevant,
package integrity, model artifact integrity, or supply chain concerns.

A.5.23 - Cloud services security
Use for cloud, SaaS, hosted service, managed service, service provider concerns,
external hosted APIs, API availability of a hosted service, hosted inference services,
or cloud-region concerns.

A.5.31 - Legal, statutory, regulatory, and contractual requirements
Use for license, copyright, GDPR, privacy policy, legal, compliance, terms of use,
EU AI Act, regulatory requirements, contractual requirements, or liability.

A.8.3 - Information access restriction / access control
Use for unauthorized access, authentication, authorization, RBAC, login, permission denied,
missing auth, API-key based access, credential-based access, authorization flows,
or access restrictions.

A.8.12 - Data leakage prevention
Use for data leaks, PII exposure, personal data exposure, token/key/credential/secret exposure,
exfiltration, accidental disclosure of sensitive data, unsafe handling of secrets,
or sensitive medical/AI workflow exposure risk.

A.8.15 - Logging
Use for logs, audit logs, trace logs, telemetry logs, missing logs, warnings,
audit trail, or auditability concerns.

A.8.16 - Monitoring activities
Use for monitoring, alerts, metrics, observability, health checks, outage detection,
slow response detection, availability monitoring, performance monitoring,
or real-time supervision/visualization when used for monitoring.

A.8.24 - Use of cryptography
Use for encryption, decryption, TLS, SSL, certificates, hashing, checksums, signatures,
signature verification, certificate validation, cryptographic proof, or cryptographic assurance.

A.8.29 - Security testing in development and acceptance
Use only for security-relevant testing, vulnerability handling, CVEs, exploits,
security validation, threat modeling, security test failures, CodeQL/security scan results,
blocking attacks, kill-switch testing, or security-related development/acceptance testing.

Return JSON only.
"""


GPT_ISO_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "index": {
                        "type": "integer"
                    },
                    "iso27001_mappings": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "control": {
                                    "type": "string",
                                    "enum": [
                                        "A.5.21",
                                        "A.5.23",
                                        "A.5.31",
                                        "A.8.3",
                                        "A.8.12",
                                        "A.8.15",
                                        "A.8.16",
                                        "A.8.24",
                                        "A.8.29",
                                    ],
                                },
                                "confidence": {
                                    "type": "string",
                                    "enum": ["low", "medium", "high"]
                                },
                                "reason": {
                                    "type": "string"
                                },
                            },
                            "required": ["control", "confidence", "reason"],
                        },
                    },
                    "iso_reason": {
                        "type": "string"
                    },
                },
                "required": [
                    "index",
                    "iso27001_mappings",
                    "iso_reason",
                ],
            },
        },
    },
    "required": ["results"],
}


def normalize_iso_result(data: Dict[str, Any]) -> Dict[str, Any]:
    raw_mappings = data.get("iso27001_mappings", [])

    if not isinstance(raw_mappings, list):
        raw_mappings = []

    mappings: List[Dict[str, str]] = []
    controls: List[str] = []
    seen_controls = set()

    for m in raw_mappings:
        if not isinstance(m, dict):
            continue

        cid = norm_space(m.get("control", ""))

        if cid not in ALLOWED_ISO_CONTROLS:
            continue

        if cid in seen_controls:
            continue

        confidence = norm_space(m.get("confidence", "medium")).lower()

        if confidence not in {"low", "medium", "high"}:
            confidence = "medium"

        reason = norm_space(m.get("reason", ""))[:500]

        seen_controls.add(cid)
        controls.append(cid)

        mappings.append({
            "control": cid,
            "domain": ISO27001_CONTROL_META[cid]["domain"],
            "label": ISO27001_CONTROL_META[cid]["label"],
            "confidence": confidence,
            "reason": reason,
        })

    domains = sorted({
        ISO27001_CONTROL_META[cid]["domain"]
        for cid in controls
        if cid in ISO27001_CONTROL_META
    })

    iso_reason = norm_space(data.get("iso_reason", ""))[:500]

    if not iso_reason and mappings:
        iso_reason = mappings[0].get("reason", "")

    if not iso_reason:
        iso_reason = "No clear ISO/IEC 27001 control mapping."

    return {
        "iso27001_controls": controls,
        "iso27001_domains": domains,
        "iso27001_mappings": mappings,
        "iso_reason": iso_reason,
    }


def gpt_iso_map_batch(
    batch: List[Dict[str, Any]],
    run_summary: Dict[str, Any],
) -> Dict[int, Dict[str, Any]]:
    compact_inputs = [
        {
            "index": int(item["index"]),
            "sentence": norm_space(item["sentence"])[:3000],
            "polarity": item.get("polarity", ""),
            "polarity_score": item.get("polarity_score", 0.0),
        }
        for item in batch
    ]

    user_payload = json.dumps(
        {"sentences": compact_inputs},
        ensure_ascii=False,
    )

    last_error: Optional[Exception] = None

    for attempt in range(MAX_GPT_RETRIES + 1):
        try:
            response = _CLIENT.responses.create(
                model=OPENAI_MODEL,
                instructions=GPT_ISO_MAPPING_PROMPT,
                input=user_payload,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "batched_iso27001_mapping_only",
                        "strict": True,
                        "schema": GPT_ISO_SCHEMA,
                    }
                },
                max_output_tokens=MAX_OUTPUT_TOKENS,
                store=False,
            )

            run_summary["api_usage"]["requests"] += 1
            add_usage_to_summary(response, run_summary)

            raw = extract_response_text(response)

            if not raw:
                raise ValueError("Empty GPT response")

            parsed = json.loads(raw)
            raw_results = parsed.get("results", [])

            if not isinstance(raw_results, list):
                raise ValueError("GPT response missing results list")

            normalized: Dict[int, Dict[str, Any]] = {}
            allowed_indices = {int(item["index"]) for item in batch}

            for r in raw_results:
                if not isinstance(r, dict):
                    continue

                try:
                    idx = int(r.get("index"))
                except Exception:
                    continue

                if idx not in allowed_indices:
                    continue

                normalized[idx] = normalize_iso_result(r)

            return normalized

        except Exception as e:
            last_error = e

            if attempt < MAX_GPT_RETRIES:
                time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"GPT ISO mapping failed: {last_error}")


def iter_filtered_sentences(obj: Dict[str, Any]):
    analysis = (obj or {}).get("Analysis") or {}
    sentences = analysis.get("Sentences") or []

    if not isinstance(sentences, list):
        return

    for row in sentences:
        if not isinstance(row, dict):
            continue

        sentence = norm_space(row.get("sentence", ""))

        if not sentence:
            continue

        polarity = norm_space(row.get("polarity", ""))

        if polarity not in {"pos", "neg"}:
            continue

        yield row


def process_iso_batch(
    batch_items: List[Dict[str, Any]],
    fname: str,
    out_rows: List[Dict[str, Any]],
    iso_counts: Counter,
    iso_domain_counts: Counter,
    no_iso_count: Counter,
    src_counts: Counter,
    polarity_counts: Counter,
    skipped_counts: Counter,
    run_summary: Dict[str, Any],
) -> None:
    if not batch_items:
        return

    try:
        iso_by_index = gpt_iso_map_batch(batch_items, run_summary)

    except Exception as e:
        skipped_counts["gpt_iso_error"] += len(batch_items)
        run_summary["skipped_counts"]["gpt_iso_error"] += len(batch_items)
        run_summary["api_usage"]["batch_errors"] += 1
        print(f"  GPT ISO batch error in {fname}: {str(e)[:250]}")
        return

    if GPT_SLEEP_SECONDS > 0:
        time.sleep(GPT_SLEEP_SECONDS)

    for item in batch_items:
        idx = int(item["index"])

        iso_result = iso_by_index.get(idx)

        if not iso_result:
            skipped_counts["gpt_iso_error"] += 1
            run_summary["skipped_counts"]["gpt_iso_error"] += 1
            continue

        source = item.get("source", "")
        polarity = item.get("polarity", "")

        src_counts[source] += 1
        run_summary["by_source"][source] += 1

        polarity_counts[polarity] += 1
        run_summary["polarity_counts"][polarity] += 1

        cids = iso_result["iso27001_controls"]
        domains = iso_result["iso27001_domains"]

        if not cids:
            no_iso_count["no_iso_mapping"] += 1
            run_summary["no_iso_mapping"] += 1

        for cid in cids:
            iso_counts[cid] += 1
            run_summary["iso27001_control_counts"][cid] += 1

        for domain in domains:
            iso_domain_counts[domain] += 1
            run_summary["iso27001_domain_counts"][domain] += 1

        out_rows.append({
            "source": source,
            "url": item.get("url", ""),
            "sentence": item.get("sentence", ""),


            "polarity": polarity,
            "polarity_score": item.get("polarity_score", 0.0),
            "sentiment_method": item.get("sentiment_method", ""),
            "sentiment_votes": item.get("sentiment_votes", {}),
            "sentiment_vote_counts": item.get("sentiment_vote_counts", {}),


            "iso_reason": iso_result["iso_reason"],
            "iso27001_controls": cids,
            "iso27001_domains": domains,
            "iso27001_mappings": iso_result["iso27001_mappings"],
        })


def make_file_summary(
    total_seen: int,
    out_rows: List[Dict[str, Any]],
    skipped_counts: Counter,
    src_counts: Counter,
    polarity_counts: Counter,
    iso_counts: Counter,
    iso_domain_counts: Counter,
    no_iso_count: Counter,
) -> Dict[str, Any]:
    return {
        "total_filtered_sentences_seen": int(total_seen),
        "total_sentences_out": int(len(out_rows)),
        "total_skipped": int(sum(skipped_counts.values())),
        "skipped_gpt_iso_error": int(skipped_counts.get("gpt_iso_error", 0)),

        "no_iso_mapping": int(no_iso_count.get("no_iso_mapping", 0)),

        "by_source": counter_to_dict(src_counts),
        "polarity_counts": counter_to_dict(polarity_counts),

        "iso27001_control_counts": counter_to_dict(iso_counts),
        "iso27001_domain_counts": counter_to_dict(iso_domain_counts),

        "iso27001_controls_used": {
            cid: {
                "domain": ISO27001_CONTROL_META[cid]["domain"],
                "label": ISO27001_CONTROL_META[cid]["label"],
            }
            for cid in sorted(iso_counts.keys())
        },
    }


def main():
    global INPUT_DIR, OUTPUT_DIR
    parser = argparse.ArgumentParser(description="Map sentiment-filtered sentences to selected ISO/IEC 27001 control families using GPT.")
    parser.add_argument("--input", dest="input_dir", default=INPUT_DIR, help="Directory containing sentiment-filtered JSON files.")
    parser.add_argument("--output", dest="output_dir", default=OUTPUT_DIR, help="Directory for ISO-mapped JSON output.")
    args = parser.parse_args()
    INPUT_DIR = args.input_dir
    OUTPUT_DIR = args.output_dir

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    files = [
        f for f in os.listdir(INPUT_DIR)
        if f.endswith(".json") and not f.startswith("_run_summary")
    ]

    files.sort()

    if MAX_FILES > 0:
        files = files[:MAX_FILES]

    print(f"Input dir: {INPUT_DIR}")
    print(f"Output dir: {OUTPUT_DIR}")
    print(f"Found {len(files)} filtered sentiment files")
    print(f"Using OpenAI model: {OPENAI_MODEL}")
    print(f"GPT batch size: {GPT_BATCH_SIZE}")
    print(f"Max output tokens: {MAX_OUTPUT_TOKENS}")
    print(f"Skip existing output: {SKIP_EXISTING_OUTPUT}")
    print("Sentiment: kept from Script 1")
    print("GPT task: ISO/IEC 27001 mapping only")
    print("ISO/IEC 27005: removed")
    print("iso_score: removed")

    run_summary = {
        "input_dir": INPUT_DIR,
        "output_dir": OUTPUT_DIR,
        "model": OPENAI_MODEL,
        "batch_size": GPT_BATCH_SIZE,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "skip_existing_output": SKIP_EXISTING_OUTPUT,

        "files_found": len(files),
        "files_written": 0,
        "files_skipped": 0,
        "files_skipped_existing_output": 0,
        "files_skipped_no_sentences": 0,

        "total_filtered_sentences_seen": 0,
        "total_sentences_out": 0,
        "no_iso_mapping": 0,

        "skipped_counts": Counter(),
        "polarity_counts": Counter(),
        "iso27001_control_counts": Counter(),
        "iso27001_domain_counts": Counter(),
        "by_source": Counter(),

        "api_usage": {
            "requests": 0,
            "batch_errors": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
        },

        "method": {
            "sentiment": "from_script_1_huggingface_3_model_majority_vote",
            "iso_mapping": "gpt_iso27001_only",
            "openai_model": OPENAI_MODEL,
            "iso27005": "removed",
            "iso_score": "removed",
        },
    }

    global_sentence_index = 0

    for file_idx, fname in enumerate(files, start=1):
        in_path = os.path.join(INPUT_DIR, fname)
        out_path = os.path.join(OUTPUT_DIR, fname)

        if SKIP_EXISTING_OUTPUT and os.path.exists(out_path):
            print(f"[{file_idx}/{len(files)}] Skip {fname}: output already exists")
            run_summary["files_skipped"] += 1
            run_summary["files_skipped_existing_output"] += 1
            continue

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

        iso_counts = Counter()
        iso_domain_counts = Counter()
        no_iso_count = Counter()
        src_counts = Counter()
        polarity_counts = Counter()
        skipped_counts = Counter()

        total_seen = 0
        batch_items: List[Dict[str, Any]] = []

        for row in iter_filtered_sentences(obj):
            if MAX_SENTENCES_PER_FILE > 0 and total_seen >= MAX_SENTENCES_PER_FILE:
                break

            total_seen += 1
            run_summary["total_filtered_sentences_seen"] += 1

            if PROGRESS_EVERY > 0 and total_seen % PROGRESS_EVERY == 0:
                print(
                    f"  {fname}: seen={total_seen}, written={len(out_rows)}, "
                    f"pending_batch={len(batch_items)}, skipped={sum(skipped_counts.values())}"
                )

            global_sentence_index += 1

            batch_items.append({
                "index": global_sentence_index,
                "source": row.get("source", ""),
                "url": row.get("url", ""),
                "sentence": row.get("sentence", ""),
                "polarity": row.get("polarity", ""),
                "polarity_score": row.get("polarity_score", 0.0),
                "sentiment_method": row.get("sentiment_method", ""),
                "sentiment_votes": row.get("sentiment_votes", {}),
                "sentiment_vote_counts": row.get("sentiment_vote_counts", {}),
            })

            if len(batch_items) >= GPT_BATCH_SIZE:
                process_iso_batch(
                    batch_items=batch_items,
                    fname=fname,
                    out_rows=out_rows,
                    iso_counts=iso_counts,
                    iso_domain_counts=iso_domain_counts,
                    no_iso_count=no_iso_count,
                    src_counts=src_counts,
                    polarity_counts=polarity_counts,
                    skipped_counts=skipped_counts,
                    run_summary=run_summary,
                )

                batch_items = []

        if batch_items:
            process_iso_batch(
                batch_items=batch_items,
                fname=fname,
                out_rows=out_rows,
                iso_counts=iso_counts,
                iso_domain_counts=iso_domain_counts,
                no_iso_count=no_iso_count,
                src_counts=src_counts,
                polarity_counts=polarity_counts,
                skipped_counts=skipped_counts,
                run_summary=run_summary,
            )

            batch_items = []

        if total_seen == 0:
            print(f"[{file_idx}/{len(files)}] Skip {fname}: no filtered sentiment sentences")
            run_summary["files_skipped"] += 1
            run_summary["files_skipped_no_sentences"] += 1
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
                    src_counts=src_counts,
                    polarity_counts=polarity_counts,
                    iso_counts=iso_counts,
                    iso_domain_counts=iso_domain_counts,
                    no_iso_count=no_iso_count,
                ),
            },
        }

        try:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(out_obj, f, indent=2, ensure_ascii=False)

            run_summary["files_written"] += 1
            run_summary["total_sentences_out"] += len(out_rows)

            print(
                f"[{file_idx}/{len(files)}] Wrote {fname} "
                f"(seen: {total_seen}, written: {len(out_rows)}, "
                f"gpt_errors: {skipped_counts.get('gpt_iso_error', 0)}, "
                f"no_iso: {no_iso_count.get('no_iso_mapping', 0)})"
            )

        except Exception as e:
            print(f"[{file_idx}/{len(files)}] Failed write {fname}: {e}")
            run_summary["files_skipped"] += 1

    final_summary = {
        "input_dir": run_summary["input_dir"],
        "output_dir": run_summary["output_dir"],
        "model": run_summary["model"],
        "batch_size": run_summary["batch_size"],
        "max_output_tokens": run_summary["max_output_tokens"],
        "skip_existing_output": run_summary["skip_existing_output"],

        "files_found": run_summary["files_found"],
        "files_written": run_summary["files_written"],
        "files_skipped": run_summary["files_skipped"],
        "files_skipped_existing_output": run_summary["files_skipped_existing_output"],
        "files_skipped_no_sentences": run_summary["files_skipped_no_sentences"],

        "total_filtered_sentences_seen": run_summary["total_filtered_sentences_seen"],
        "total_sentences_out": run_summary["total_sentences_out"],

        "total_skipped": int(sum(run_summary["skipped_counts"].values())),
        "skipped_gpt_iso_error": int(run_summary["skipped_counts"].get("gpt_iso_error", 0)),

        "no_iso_mapping": int(run_summary["no_iso_mapping"]),

        "polarity_counts": counter_to_dict(run_summary["polarity_counts"]),
        "by_source": counter_to_dict(run_summary["by_source"]),

        "iso27001_control_counts": counter_to_dict(run_summary["iso27001_control_counts"]),
        "iso27001_domain_counts": counter_to_dict(run_summary["iso27001_domain_counts"]),

        "api_usage": {
            "requests": run_summary["api_usage"]["requests"],
            "batch_errors": run_summary["api_usage"]["batch_errors"],
            "input_tokens": run_summary["api_usage"]["input_tokens"],
            "output_tokens": run_summary["api_usage"]["output_tokens"],
            "total_tokens": run_summary["api_usage"]["total_tokens"],
            "estimated_cost_usd": round(run_summary["api_usage"]["estimated_cost_usd"], 6),
        },

        "method": run_summary["method"],
    }

    summary_path = os.path.join(
        OUTPUT_DIR,
        "_run_summary_phase2b_gpt_iso27001_mapping_only.json",
    )

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2, ensure_ascii=False)

    print("\nDone.")
    print(f"Run summary written to: {summary_path}")
    print(json.dumps(final_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
