#!/usr/bin/env python3


"""
Review collector for HF models (updated to preserve full GitHub content, with API/HTML fallbacks).

Inputs (model JSON files with "modelId"):
    data/models_metadata

Output (one file per model):
    data/Reviews_Collection/<model-name>_reviews.json

Output format:
{
    "ModelId": "org/name",
    "Url": "https://huggingface.co/org/name",
    "Reviews": {
        "HF": [ { "Post": { "url": "...", "sentence": "..." } } ],
        "StackOverflow": [ ... ],
        "GitHub": [ ... ],
        "HackerNews": [ ... ],
        "Devto": [ ... ],
        "CodeProject": [ ... ],
        "alternativeto": [ ... ],
        "slant": [ ... ]
    }
}
"""

import os
import argparse
import re
import json
import time
import random
import requests
import nltk
from bs4 import BeautifulSoup
from urllib.parse import urljoin, quote
from typing import Optional
from collections import deque
try:
    from langdetect import detect, DetectorFactory

    DetectorFactory.seed = 0
except ImportError:
    detect = None

_SEARCH_CALLS = deque()

def _search_rate_guard(max_per_min=28):
    """Keep GitHub Search API calls below 30/min with a small safety margin."""
    now = time.time()
    while _SEARCH_CALLS and now - _SEARCH_CALLS[0] > 60:
        _SEARCH_CALLS.popleft()
    if len(_SEARCH_CALLS) >= max_per_min:
        sleep_for = 61 - (now - _SEARCH_CALLS[0])
        if sleep_for > 0:
            time.sleep(sleep_for)
            return _search_rate_guard(max_per_min)
    _SEARCH_CALLS.append(time.time())

def _build_combined_terms(terms, max_terms=4):
    uniq, seen = [], set()
    for t in terms:
        k = t.strip().lower()
        if k and k not in seen:
            uniq.append(t)
            seen.add(k)
    return uniq[:max_terms]

def _make_search_q(terms):

    parts = []
    for t in terms:
        if any(ch in t for ch in (' ', '/', '-', '_')):
            parts.append(f"\"{t}\"")
        else:
            parts.append(t)
    return f"({' OR '.join(parts)}) in:title,body"


INPUT_DIR = os.getenv("AISO_MODEL_METADATA_DIR", "data/models_metadata")
OUTPUT_DIR = os.getenv("AISO_REVIEWS_DIR", "data/Reviews_Collection")

USER_AGENT = "ReviewCollector/1.2 (+https://example.local)"
HEADERS = {"User-Agent": USER_AGENT}
REQ_TIMEOUT = 25

HF_THREADS_LIMIT = 40
HF_API_LIMIT = 100


GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()
if not GITHUB_TOKEN:
    print("[WARN] No GITHUB_TOKEN detected. You will be rate-limited by GitHub.")


GITHUB_FALLBACK_REPOS = [
    "vllm-project/vllm",
    "BerriAI/litellm",
]


MAX_SNIPPET_CHARS_DEFAULT = None
MAX_SNIPPET_CHARS_HF = None
MAX_SNIPPET_CHARS_GITHUB = None


nltk.download('punkt', quiet=True)
sent_tokenize = nltk.sent_tokenize


def norm_space(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


BOILERPLATE_PATTERNS = [
    r"\bLog In\b", r"\bSign Up\b",
    r"Upload images, audio, and videos",
    r"System theme", r"\bCompany\b",
    r"\bTOS\b", r"\bPrivacy\b", r"\bPricing\b",
    r"\bDocs\b", r"\bEnterprise\b",
    r"\bModels\b", r"\bDatasets\b", r"\bSpaces\b",
    r"Comment · Sign up or log in to comment",
    r"Tap or paste here to upload images",
    r"Edit Preview",
    r"Hugging Face Community",
    r"Translation Transformers PyTorch Safetensors",
    r"Model card Files Files and versions",
    r"Deploy Use this model",
    r"Follow AI4Bharat",
    r"xet Community \d+",
]

def strip_boilerplate(text: str) -> str:
    """Remove HF page furniture. Do NOT use this on GitHub content."""
    s = re.sub(r"\s+", " ", text or "").strip()
    for pat in BOILERPLATE_PATTERNS:
        s = re.sub(pat, " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def strong_terms_for_model(model_id: str):
    parts = (model_id or "").split("/")
    org = parts[0] if len(parts) > 1 else ""
    name = parts[-1] if parts else model_id

    variants = set([name])
    if "-" in name: variants.add(name.replace("-", "_"))
    if "_" in name: variants.add(name.replace("_", "-"))

    clean = set()
    for t in variants:
        if len(re.sub(r"[^A-Za-z0-9]", "", t)) >= 3:
            clean.add(t)

    terms = {model_id} | clean
    if org and len(re.sub(r"[^A-Za-z0-9]", "", org)) >= 2:
        terms.add(f"{org}/{name}")
        terms.add(f"{org} {name}")
    return list(terms)

def compile_terms_regex(terms):
    if not terms:
        return None
    escaped = [re.escape(t) for t in terms if t]
    pattern = r"(?i)\b(?:" + "|".join(escaped) + r")\b"
    try:
        return re.compile(pattern)
    except re.error:
        longest = max(terms, key=len)
        return re.compile(r"(?i)\b" + re.escape(longest) + r"\b")


def parse_markdown_blocks(text: str):
    """
    Yield logical blocks preserving structure:
      - fenced code blocks (``` ... ```)
      - paragraphs separated by blank lines
      - list blocks / headings kept in their paragraph
    Keeps newlines inside code blocks.
    """
    if not text:
        return

    lines = text.splitlines()
    in_code = False
    fence = None
    buf = []

    def flush_block(as_kind=None):
        nonlocal buf
        if not buf:
            return None
        block = "\n".join(buf).rstrip()
        buf = []
        if not block:
            return None
        kind = as_kind if as_kind is not None else ("code" if in_code else "para")
        return kind, block

    for ln in lines:
        m = re.match(r"^(\s*)(`{3,}|~{3,})(.*)$", ln)
        if m:
            ticks = m.group(2)

            if not in_code:

                flushed = flush_block(as_kind="para")
                if flushed:
                    yield flushed


                in_code = True
                fence = ticks
                buf.append(ln)
            else:

                buf.append(ln)
                in_code = False
                fence = None
                flushed = flush_block(as_kind="code")
                if flushed:
                    yield flushed
            continue

        buf.append(ln)


        if not in_code and ln.strip() == "":
            flushed = flush_block(as_kind="para")
            if flushed:
                yield flushed

    flushed = flush_block(as_kind=("code" if in_code else "para"))
    if flushed:
        yield flushed


def looks_like_stacktrace(block: str) -> bool:
    return (
        "Traceback (most recent call last):" in block
        or re.search(r'File ".*", line \d+', block)
        or re.search(r"^\[rank\d+\]:", block, re.MULTILINE)
        or "RuntimeError:" in block
        or "KeyError:" in block
        or "Error:" in block
        or "Exception" in block
    )

def block_to_snippets(kind: str, block: str):
    if not block:
        return []


    if kind == "code":
        return []


    para = block.strip()


    if looks_like_stacktrace(para):
        lines = para.splitlines()
        kept = []
        for ln in lines:
            if ("Traceback (most recent call last):" in ln
                or re.search(r"^\[rank\d+\]:", ln)
                or "RuntimeError:" in ln
                or "TypeError:" in ln
                or "KeyError:" in ln
                or "Exception" in ln):
                break
            kept.append(ln)
        para = "\n".join(kept).strip()
        if not para:
            return []

    stripped = para.lstrip()


    if stripped.startswith(("#", "*", "-", "1.", "2.", "3.")):
        words = stripped.lstrip("#*-123.").strip().split()
        if len(words) < 3:
            return []
        if any(c.isalpha() for c in para):
            return [para]


    out = []
    for s in sent_tokenize(para):
        s = s.strip()
        if len(s.split()) >= 5:
            out.append(s)
    return out


def truncate_segment(seg: str, max_len: int | None) -> str:

    if max_len is None or max_len <= 0:
        return seg
    if len(seg) <= max_len:
        return seg
    return seg[: max_len - 1].rstrip() + "…"

def extract_snippets_md(
    text: str,
    url: str,
    require_match: bool,
    terms_regex,
    source: str = "Other",
    max_len_override: int | None = None,
    strip_boiler: bool = False,
    as_single: bool = False,
):
    """
    Clean (optionally), split into markdown-aware blocks, and produce Posts.

    require_match:
      - If True: we require that the *document as a whole* matches terms_regex
        at least once. Once that is satisfied, we do NOT require each sentence
        to contain the term. This lets us keep all meaningful sentences from a
        relevant issue / discussion.
      - If False: we skip this document-level check.

    If as_single=True, return at most ONE Post with the whole cleaned text,
    still passing through is_noise_snippet().
    """
    out = []

    working = strip_boilerplate(text) if strip_boiler else (text or "")

    if max_len_override is not None:
        max_len = max_len_override
    elif source == "GitHub":
        max_len = MAX_SNIPPET_CHARS_GITHUB
    elif source == "HF":
        max_len = MAX_SNIPPET_CHARS_HF
    else:
        max_len = MAX_SNIPPET_CHARS_DEFAULT


    if require_match and terms_regex and not terms_regex.search(working):
        return out


    if as_single:
        seg = norm_space(working)
        if not seg:
            return out
        seg = truncate_segment(seg, max_len)
        if is_noise_snippet(seg):
            return out
        out.append({"Post": {"url": url, "sentence": seg}})
        return out


    for kind, block in parse_markdown_blocks(working):
        for seg in block_to_snippets(kind, block):
            seg = seg.strip()
            if not seg:
                continue

            seg = truncate_segment(seg, max_len)


            if source != "GitHub" and is_noise_snippet(seg):
                continue
            out.append({"Post": {"url": url, "sentence": seg}})
    return out


NOISE_HTML_RE = re.compile(r'<(img|div|span|p|a|br|code|pre|/)', re.IGNORECASE)
GIT_DIFF_RE = re.compile(
    r'^(diff --git|index [0-9a-f]{7,}|@@ -\d+,\d+ \+\d+,\d+ @@|--- a/|\+\+\+ b/)',
    re.MULTILINE
)
LOG_LINE_RE = re.compile(
    r'^\s*(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(,\d+)?|\[\w+\]|\w+\s+(INFO|WARN|ERROR|DEBUG|TRACE))',
    re.IGNORECASE
)
FILE_EXT_RE = re.compile(r'\.(py|cpp|cc|c|js|ts|json|yaml|yml|toml|ini|cfg|conf|txt|md|log)\b')
VERSION_LINE_RE = re.compile(
    r'^\s*[\w\-.]+(?:==|>=|<=|~=|=)\s*\d+(\.\d+){0,3}\s*$'
)

UI_NOISE_PATTERNS = [

    r"\bSign up\b",
    r"\bLog in\b",
    r"\bLogin\b",
    r"\bRegister\b",
    r"\bCreate an account\b",
    r"\bYour profile\b",


    r"^\s*Add (a )?comment\b",
    r"^\s*Write (a )?comment\b",
    r"^\s*Post (a )?comment\b",
    r"\bto comment\b",


    r"^\s*Share\b",
    r"\bShare on (Twitter|X|Facebook|LinkedIn)\b",


    r"\bAbout\b.*\b(Website|Company)\b",
    r"\bTerms of Service\b",
    r"\bPrivacy Policy\b",
    r"\bCookie(s)? Policy\b",
    r"\bBack to top\b",
    r"^\s*Related (articles|questions|posts)\b",


    r"^\s*Click here\b",
    r"^\s*Read more\b",
    r"^\s*View more\b",
    r"^\s*Load more\b",
]


def build_github_terms(model_id: str):
    """
    Build search and strict terms for GitHub based on model_id.
    - search_terms: can be a bit looser (like your current strong_terms_for_model).
    - strict_terms: used to decide if an issue is really about this model.
    """
    model_id = (model_id or "").strip()
    if not model_id:
        return {"search_terms": [], "strict_terms": []}


    search_terms = strong_terms_for_model(model_id)

    parts = model_id.split("/")
    org = parts[0].strip() if len(parts) == 2 else ""
    name = parts[-1].strip() if parts else model_id

    strict = set()


    if org and name:
        strict.add(f"{org}/{name}")
        strict.add(f"{org} {name}")


    strict.add(f"https://huggingface.co/{model_id}")


    def name_looks_distinctive(n: str) -> bool:
        letters_only = re.sub(r"[^A-Za-z]", "", n)

        if len(letters_only) >= 8:
            return True

        if re.search(r"\d", n):
            return True

        if "-" in n or "_" in n:
            return True

        if not (n.islower() or n.isupper()):
            return True
        return False

    if name and name_looks_distinctive(name):

        strict.add(name)

    return {
        "search_terms": search_terms,
        "strict_terms": list(strict),
    }


try:
    from langdetect import detect, DetectorFactory
    DetectorFactory.seed = 0
except ImportError:
    detect = None

def looks_like_config_block(s: str) -> bool:
    """
    Multi-line key:value / key=value blocks: likely config, not review text.
    """
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if len(lines) < 2:
        return False

    kv_like = 0
    for ln in lines:
        if re.search(r"\b\w+\s*[:=]\s*\S+", ln):
            kv_like += 1

    return kv_like >= max(2, len(lines) - 1)


def is_noise_snippet(seg: str) -> bool:
    s = (seg or "").strip()
    if not s:
        return True


    has_non_latin = any(
        ch.isalpha() and not ("a" <= ch.lower() <= "z")
        for ch in s
    )
    if has_non_latin:
        return True


    if looks_like_config_block(s):
        return True

    low = s.lower()


    ui_words = [
        "sign up", "log in", "login", "register", "create an account",
        "your profile", "add a comment", "write a comment", "post a comment",
        "to comment", "share on", "cookie policy", "privacy policy",
        "terms of service", "back to top", "related articles", "related questions",
    ]
    if any(w in low for w in ui_words):
        return True


    meta_words = [
        "pull request", "pr #", "files changed", "commit", "hash", "branch",
        "base: refs/heads/", "from: refs/pr/", "merged into", "ready to merge",
        "automated pr", "this is an automated", "bot", "ci pipeline",
        "convert model to", "converted this model", "variant of this model",
        "code review", "diff --git",
    ]
    if any(w in low for w in meta_words):
        return True

    if "dragging in the text input, pasting, or clicking here" in low:
        return True
    if "ignore this pr" in low:
        return True

    if "See translation by dragging in the text input" in s:
        return True
    if "Comment ·" in s and "comment" in s:
        return True
    if "About Jobs Website" in s:
        return True

    for pat in UI_NOISE_PATTERNS:
        if re.search(pat, s, re.IGNORECASE):
            return True


    if looks_like_stacktrace(s):
        return True


    if GIT_DIFF_RE.search(s):
        return True


    if LOG_LINE_RE.search(s):
        return True

    if re.search(r"\bmerge(d|s)?\b", s, re.IGNORECASE):
        return True


    if NOISE_HTML_RE.search(s) and "<" in s:
        return True


    if len(s.split()) <= 4:
        if FILE_EXT_RE.search(s):
            return True
        if "/" in s or "\\" in s:
            return True
        if re.fullmatch(r"[\w\-/\\\.:]+", s):
            return True


    if VERSION_LINE_RE.match(s):
        return True


    if "```" in s:
        return True

    lines = s.splitlines()
    quoted = sum(1 for ln in lines if ln.lstrip().startswith(">"))
    if quoted >= 3 and len(lines) >= 4:
        return True

    code_like_patterns = [
        r"\bdef\s+\w+\s*\(",
        r"\bclass\s+\w+\s*[:\(]",
        r"\bimport\s+\w+",
        r"\bfrom\s+\w+\s+import\b",
        r"\breturn\s+[\w\"']",
        r"\bcurl\s+-X\b",
        r"\bpython3?\b",
        r"\basync\s+def\b",
        r"\bfor\s+\w+\s+in\s+",
    ]
    for pat in code_like_patterns:
        if re.search(pat, s):
            return True


    letters = sum(ch.isalpha() for ch in s)
    if letters and letters / max(len(s), 1) < 0.3:
        return True

    return False


def fetch_hf_discussions_api(model_id: str):
    posts = []
    url = f"https://huggingface.co/api/models/{model_id}/discussions"
    params = {"full": "true", "limit": HF_API_LIMIT}
    try:
        r = requests.get(url, params=params, headers=HEADERS, timeout=REQ_TIMEOUT)
        if not r.ok:
            print(f"[HF API] {model_id}: {r.status_code} {r.text[:200]}")
            return posts
        data = r.json()
        if not isinstance(data, list):
            print(f"[HF API] {model_id}: unexpected payload type {type(data).__name__}")
            return posts
        for disc in data:
            if not isinstance(disc, dict):
                continue
            num = disc.get("num")
            title = disc.get("title") or ""
            parts = [title] if title else []
            events = disc.get("events") or []
            if isinstance(events, list):
                for ev in events:
                    if isinstance(ev, dict):
                        content = ev.get("content") or ev.get("title") or ""
                        if content:
                            parts.append(content)
            text = "\n\n".join(p for p in parts if p)
            if not text:
                continue
            turl = (
                f"https://huggingface.co/{model_id}/discussions/{num}"
                if num is not None else
                f"https://huggingface.co/{model_id}/discussions"
            )
            posts.append({"text": text, "url": turl})
    except Exception as e:
        print(f"[HF API] {model_id}: {e}")
    return posts

def fetch_hf_discussions_html(model_id: str, threads_limit: int = HF_THREADS_LIMIT):
    posts = []
    base = f"https://huggingface.co/{model_id}"
    disc_url = f"{base}/discussions"
    try:
        r = requests.get(disc_url, headers=HEADERS, timeout=REQ_TIMEOUT)
        if not r.ok:
            return posts
        soup = BeautifulSoup(r.text, "html.parser")
        hrefs = set()
        for a in soup.find_all("a", href=True):
            full = urljoin("https://huggingface.co", a["href"])
            if f"/{model_id}/discussions/" in full and re.search(r"/discussions/\d+", full):
                hrefs.add(full)
        thread_urls = sorted(hrefs)[:threads_limit]
        for turl in thread_urls:
            try:
                tr = requests.get(turl, headers=HEADERS, timeout=REQ_TIMEOUT)
                if not tr.ok:
                    continue
                tsoup = BeautifulSoup(tr.text, "html.parser")
                article = tsoup.find("article")
                text = article.get_text("\n") if article else tsoup.get_text("\n")
                if text:
                    posts.append({"text": text, "url": turl})
            except Exception:
                continue
    except Exception as e:
        print(f"[HF HTML] {model_id}: {e}")
    return posts

def fetch_hf_discussion_items(model_id: str):
    items = fetch_hf_discussions_api(model_id)
    if items:
        return items
    return fetch_hf_discussions_html(model_id)


def _gh_headers():
    h = {
        "Accept": "application/vnd.github+json",
        "User-Agent": USER_AGENT
    }
    if GITHUB_TOKEN:
        h["Authorization"] = f"token {GITHUB_TOKEN}"
    return h

def _github_search_issues_html(query: str, max_results: int = 25):
    """
    HTML fallback for GitHub search (issues). Returns shallow items with URLs.
    """
    try:
        url = "https://github.com/search"
        params = {"q": query, "type": "issues"}
        r = requests.get(url, params=params, headers=HEADERS, timeout=REQ_TIMEOUT)
        if not r.ok:
            print(f"[GitHub HTML search] {query}: {r.status_code} {r.text[:200]}")
            return []
        soup = BeautifulSoup(r.text, "html.parser")
        links = []

        for a in soup.select("a.v-align-middle"):
            href = a.get("href", "")
            if not href:
                continue
            full = urljoin("https://github.com", href)
            if re.search(r"/(issues|pull)/\d+$", full):
                links.append(full)
            if len(links) >= max_results:
                break
        return [{"text": "", "url": u} for u in links]
    except Exception as e:
        print(f"[GitHub HTML search err] {query}: {e}")
        return []

def fetch_github_search_items(terms):
    """
    One or two GitHub searches per model:
      - 1 global combined query
      - repo-scoped fallbacks only if global hits are too few
    Falls back to HTML on 401/403. Uses per_page=100. Rate-limited to <30/min.
    """
    posts, seen = [], set()
    base_terms = _build_combined_terms(terms, max_terms=4)
    if not base_terms:
        return posts

    def run_query(q, note=""):
        _search_rate_guard()
        try:
            url = "https://api.github.com/search/issues"
            params = {"q": q, "per_page": 100, "sort": "updated", "order": "desc"}
            r = requests.get(url, params=params, headers=_gh_headers(), timeout=REQ_TIMEOUT)

            if r.status_code in (401, 403):
                print(f"[GitHub search{note}] {r.status_code} for q='{q}'. Falling back to HTML search.")
                html_hits = _github_search_issues_html(q, max_results=25)
                for hit in html_hits:
                    link = hit.get("url", "")
                    if link and link not in seen:
                        seen.add(link)
                        posts.append(hit)
                return

            if not r.ok:
                body = ""
                try:
                    body = r.text
                except Exception:
                    pass
                print(f"[GitHub search{note}] q='{q}': {r.status_code} {body[:300]}")
                return

            for item in r.json().get("items", []):
                link = item.get("html_url", "")
                if not link or link in seen:
                    continue
                seen.add(link)
                posts.append({"text": (item.get("body") or item.get("title") or ""), "url": link})
        except Exception as e:
            print(f"[GitHub search err{note}] {e}")


    q_global = _make_search_q(base_terms)
    run_query(q_global, note=" (global)")


    MIN_GLOBAL_HITS = 10
    if len(posts) < MIN_GLOBAL_HITS:
        for repo in GITHUB_FALLBACK_REPOS:
            q_repo = f"repo:{repo} " + _make_search_q(base_terms)
            run_query(q_repo, note=f" (repo:{repo})")

    return posts

def _parse_github_issue_url(url):
    m = re.search(r"github\.com/([^/]+)/([^/]+)/(issues|pull)/(\d+)", url)
    if not m:
        return None
    owner, repo, _, num = m.group(1), m.group(2), m.group(3), int(m.group(4))
    return owner, repo, num

def deep_fetch_github_thread_html(url):
    """
    HTML fallback to extract issue/PR title, main body, and all comments as text.
    This keeps replies like "I'm facing the same issue. How can I resolve it?"
    even when the API is rate-limited.
    """
    try:
        r = requests.get(url, headers=HEADERS, timeout=REQ_TIMEOUT)
        if not r.ok:
            print(f"[GitHub deep HTML] {url}: {r.status_code}")
            return []
        soup = BeautifulSoup(r.text, "html.parser")

        parts = []


        title = ""

        h1 = soup.select_one("h1.gh-header-title .js-issue-title, h1.gh-header-title bdi, h1.gh-header-title span.js-issue-title")
        if h1:
            title = h1.get_text(strip=True)
        else:

            h1bdi = soup.select_one("h1 > bdi")
            if h1bdi:
                title = h1bdi.get_text(strip=True)
        if title:
            parts.append(title)


        main_body = None

        for sel in [
            "div[data-testid='issue-content'] .comment-body",
            "div.gh-header-meta ~ div .comment-body",
            "div.js-comment-container .comment-body",
            "td.comment-body",
            ".edit-comment-hide .comment-body"
        ]:
            main_body = soup.select_one(sel)
            if main_body:
                break
        if main_body:
            parts.append(main_body.get_text("\n", strip=True))


        comment_elems = soup.select(".js-timeline-item .comment-body, .js-comment-container .comment-body, .review-comment .comment-body")
        for c in comment_elems:
            txt = c.get_text("\n", strip=True)
            if txt:
                parts.append(txt)

        text = "\n\n".join([p for p in parts if p and p.strip()])
        return [{"text": text, "url": url}] if text else []
    except Exception as e:
        print(f"[GitHub deep HTML err] {url}: {e}")
        return []

def deep_fetch_github_thread(url):
    """
    Prefer API deep fetch; if 403/non-OK, fall back to HTML parsing.
    """
    ids = _parse_github_issue_url(url)
    if not ids:
        return deep_fetch_github_thread_html(url)

    owner, repo, num = ids
    try:
        issue = requests.get(
            f"https://api.github.com/repos/{owner}/{repo}/issues/{num}",
            headers=_gh_headers(), timeout=REQ_TIMEOUT
        )
        if issue.status_code == 403:
            return deep_fetch_github_thread_html(url)
        if not issue.ok:
            print(f"[GitHub deep] {url}: {issue.status_code} {issue.text[:200]}")
            return deep_fetch_github_thread_html(url)

        issue = issue.json()
        title = issue.get("title") or ""
        body = issue.get("body") or ""
        parts = [title, body]

        comments = requests.get(
            f"https://api.github.com/repos/{owner}/{repo}/issues/{num}/comments",
            headers=_gh_headers(), timeout=REQ_TIMEOUT
        )
        if comments.status_code == 403:

            html_fallback = deep_fetch_github_thread_html(url)
            if html_fallback:
                return html_fallback
        if comments.ok:
            for c in comments.json():
                txt = c.get("body") or ""
                if txt:
                    parts.append(txt)


        if "pull_request" in issue:
            pr_comments = requests.get(
                f"https://api.github.com/repos/{owner}/{repo}/pulls/{num}/comments",
                headers=_gh_headers(), timeout=REQ_TIMEOUT
            )
            if pr_comments.status_code == 403:
                html_fallback = deep_fetch_github_thread_html(url)
                if html_fallback:
                    return html_fallback
            if pr_comments.ok:
                for c in pr_comments.json():
                    txt = c.get("body") or ""
                    if txt:
                        parts.append(txt)

        text = "\n\n".join(p for p in parts if p and p.strip())
        return [{"text": text, "url": url}] if text else []
    except Exception as e:
        print(f"[GitHub deep] {url}: {e}")
        return deep_fetch_github_thread_html(url)


def fetch_stackoverflow_items(terms):
    """
    StackOverflow: fetch full question + top-voted answers, then wrap the
    whole thing in a single code-fenced block so downstream splitting keeps
    it as one snippet.
    """
    NL = chr(10)

    def _html_to_text(html):
        return BeautifulSoup(html or '', 'html.parser').get_text(NL)

    def _fetch_full_q_and_answers(qid, link):
        try:

            q_url = 'https://api.stackexchange.com/2.3/questions/' + str(qid)
            q_params = {'site': 'stackoverflow', 'filter': 'withbody'}
            qr = requests.get(q_url, params=q_params, headers=HEADERS, timeout=REQ_TIMEOUT)
            if not qr.ok:
                return None
            items = (qr.json() or {}).get('items', [])
            if not items:
                return None
            q = items[0]
            title = (q.get('title') or '').strip()
            q_text = _html_to_text(q.get('body') or '').strip()


            a_url = q_url + '/answers'
            a_params = {
                'site': 'stackoverflow',
                'filter': 'withbody',
                'pagesize': 50,
                'order': 'desc',
                'sort': 'votes',
            }
            ar = requests.get(a_url, params=a_params, headers=HEADERS, timeout=REQ_TIMEOUT)
            answers_text = []
            if ar.ok:
                for idx, ans in enumerate((ar.json() or {}).get('items', []), start=1):
                    a_txt = _html_to_text(ans.get('body') or '').strip()
                    if a_txt:
                        answers_text.append('Answer ' + str(idx) + ':' + NL + a_txt)

            parts = []
            if title:
                parts.append(title)
            if q_text:
                parts.append(q_text)
            if answers_text:
                parts.append((NL + NL).join(answers_text))

            full_text = (NL + NL).join([p for p in parts if p])
            if not full_text:
                return None

            fence = '`' * 3
            wrapped = fence + NL + full_text + NL + fence
            return {'text': wrapped, 'url': link}
        except Exception:
            return None

    posts = []
    for term in terms:
        try:

            url = 'https://api.stackexchange.com/2.3/search/advanced'
            params = {
                'order': 'desc',
                'sort': 'relevance',
                'q': term,
                'site': 'stackoverflow',
                'filter': 'withbody',
                'pagesize': 25,
            }
            r = requests.get(url, params=params, headers=HEADERS, timeout=REQ_TIMEOUT)
            if not r.ok:
                continue

            for item in r.json().get('items', []):
                link = item.get('link') or ''
                qid = item.get('question_id')
                if not link or not qid:
                    continue

                full_item = _fetch_full_q_and_answers(qid, link)
                if full_item:
                    posts.append(full_item)
                else:

                    body_html = item.get('body') or ''
                    text = _html_to_text(body_html)
                    if text and link:
                        fence = '`' * 3
                        wrapped = fence + NL + text + NL + fence
                        posts.append({'text': wrapped, 'url': link})
        except Exception as e:
            print(f'[StackOverflow] {e}')
    return posts


def fetch_hn_items(terms):
    posts = []
    for term in terms:
        try:
            url = "http://hn.algolia.com/api/v1/search"
            params = {"query": term, "tags": "story", "hitsPerPage": 25}
            r = requests.get(url, params=params, headers=HEADERS, timeout=REQ_TIMEOUT)
            if not r.ok:
                continue
            for hit in r.json().get("hits", []):
                title = hit.get("title") or ""
                story = hit.get("story_text") or ""
                text = f"{title}\n\n{story}".strip()
                object_id = hit.get("objectID")
                hn_url = f"https://news.ycombinator.com/item?id={object_id}" if object_id else ""
                if text and hn_url:
                    posts.append({"text": text, "url": hn_url})
        except Exception as e:
            print(f"[HN] {e}")
    return posts

def fetch_devto_items():
    posts = []
    try:
        url = "https://dev.to/api/articles"
        r = requests.get(url, params={"per_page": 50}, headers=HEADERS, timeout=REQ_TIMEOUT)
        if not r.ok:
            return posts
        for article in r.json():
            title = article.get("title", "") or ""
            desc = article.get("description", "") or ""
            text = f"{title}\n\n{desc}".strip()
            link = article.get("url", "")
            if text and link:
                posts.append({"text": text, "url": link})
    except Exception as e:
        print(f"[Devto] {e}")
    return posts

def fetch_codeproject_items(terms):
    posts = []
    for term in terms:
        try:
            url = f"https://www.codeproject.com/search.aspx?q={quote(term)}"
            r = requests.get(url, headers=HEADERS, timeout=REQ_TIMEOUT)
            if not r.ok:
                continue
            soup = BeautifulSoup(r.text, "html.parser")
            for res in soup.find_all("div", class_="searchResult"):
                a = res.find("a", href=True)
                if not a:
                    continue
                text = res.get_text("\n", strip=True)
                link = "https://www.codeproject.com" + a["href"]
                if text and link:
                    posts.append({"text": text, "url": link})
        except Exception as e:
            print(f"[CodeProject] {e}")
    return posts

def fetch_alternativeto_items(terms):
    posts = []
    for term in terms:
        try:
            url = f"https://alternativeto.net/browse/search/?q={quote(term)}"
            r = requests.get(url, headers=HEADERS, timeout=REQ_TIMEOUT)
            if not r.ok:
                continue
            soup = BeautifulSoup(r.text, "html.parser")
            for card in soup.find_all("div", class_="platform-card"):
                title = card.find("h3")
                desc = card.find("div", class_="item-description")
                a = card.find("a", href=True)
                if title and desc and a:
                    text = f"{title.get_text(strip=True)}\n\n{desc.get_text(strip=True)}"
                    link = "https://alternativeto.net" + a["href"]
                    posts.append({"text": text, "url": link})
        except Exception as e:
            print(f"[AlternativeTo] {e}")
    return posts

def fetch_slant_items(terms):
    posts = []
    for term in terms:
        try:
            url = f"https://www.slant.co/search?query={quote(term)}"
            r = requests.get(url, headers=HEADERS, timeout=REQ_TIMEOUT)
            if not r.ok:
                continue
            soup = BeautifulSoup(r.text, "html.parser")
            for res in soup.find_all("a", class_="search_result_title"):
                text = res.get_text(strip=True)
                link = "https://www.slant.co" + res["href"]
                if text and link:
                    posts.append({"text": text, "url": link})
        except Exception as e:
            print(f"[Slant] {e}")
    return posts


def collect_reviews_for_model(model_id: str):
    """
    Build dict of lists per platform with {"Post": {"url","sentence"}}.
    HF discussions: do not require explicit term match (the thread is *for* the model).
    GitHub: keep ALL text from the selected thread (title, body, comments, PR reviews).
    All other sources: require term match to avoid noise.
    """
    terms = strong_terms_for_model(model_id)
    terms_re = compile_terms_regex(terms)


    hf_items = fetch_hf_discussion_items(model_id)
    hf_posts = []
    for it in hf_items:
        hf_posts.extend(
            extract_snippets_md(
                it["text"], it["url"],
                require_match=False, terms_regex=terms_re,
                source="HF", strip_boiler=True
            )
        )


    so_items = fetch_stackoverflow_items(terms)
    so_posts = []
    for it in so_items:
        so_posts.extend(
            extract_snippets_md(
                it["text"], it["url"],
                require_match=True, terms_regex=terms_re,
                source="StackOverflow", strip_boiler=False
            )
        )


    gh_term_info = build_github_terms(model_id)
    gh_search_terms = gh_term_info["search_terms"]
    gh_terms_re_strict = compile_terms_regex(gh_term_info["strict_terms"])

    gh_search_items = fetch_github_search_items(gh_search_terms)
    gh_posts = []
    for it in gh_search_items:
        url = it["url"]
        deep_items = deep_fetch_github_thread(url)
        items_to_use = deep_items if deep_items else [it]
        for dit in items_to_use:
            gh_posts.extend(
                extract_snippets_md(
                    dit["text"], url,
                    require_match=True,
                    terms_regex=gh_terms_re_strict,
                    source="GitHub",
                    strip_boiler=False,
                    max_len_override=MAX_SNIPPET_CHARS_GITHUB,
                )
            )


    hn_items = fetch_hn_items(terms)
    hn_posts = []
    for it in hn_items:
        hn_posts.extend(
            extract_snippets_md(
                it["text"], it["url"],
                require_match=True, terms_regex=terms_re,
                source="HackerNews", strip_boiler=False
            )
        )


    dt_items = fetch_devto_items()
    dt_posts = []
    for it in dt_items:
        dt_posts.extend(
            extract_snippets_md(
                it["text"], it["url"],
                require_match=True, terms_regex=terms_re,
                source="Devto", strip_boiler=False
            )
        )


    cp_items = fetch_codeproject_items(terms)
    cp_posts = []
    for it in cp_items:
        cp_posts.extend(
            extract_snippets_md(
                it["text"], it["url"],
                require_match=True, terms_regex=terms_re,
                source="CodeProject", strip_boiler=False
            )
        )


    at_items = fetch_alternativeto_items(terms)
    at_posts = []
    for it in at_items:
        at_posts.extend(
            extract_snippets_md(
                it["text"], it["url"],
                require_match=True, terms_regex=terms_re,
                source="alternativeto", strip_boiler=False
            )
        )


    sl_items = fetch_slant_items(terms)
    sl_posts = []
    for it in sl_items:
        sl_posts.extend(
            extract_snippets_md(
                it["text"], it["url"],
                require_match=True, terms_regex=terms_re,
                source="slant", strip_boiler=False
            )
        )

    return {
        "HF": hf_posts,
        "StackOverflow": so_posts,
        "GitHub": gh_posts,
        "HackerNews": hn_posts,
        "Devto": dt_posts,
        "CodeProject": cp_posts,
        "alternativeto": at_posts,
        "slant": sl_posts,
    }


def main():
    global INPUT_DIR, OUTPUT_DIR
    parser = argparse.ArgumentParser(description="Collect public discussion evidence for Hugging Face models.")
    parser.add_argument("--input", dest="input_dir", default=INPUT_DIR, help="Directory containing filtered model metadata JSON files.")
    parser.add_argument("--output", dest="output_dir", default=OUTPUT_DIR, help="Directory where collected review JSON files will be written.")
    args = parser.parse_args()
    INPUT_DIR = args.input_dir
    OUTPUT_DIR = args.output_dir

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    files = [f for f in os.listdir(INPUT_DIR) if f.endswith(".json")]
    print(f"Found {len(files)} model files in {INPUT_DIR}")

    t0 = time.time()
    updated = skipped = 0

    for idx, fname in enumerate(files, start=1):
        in_path = os.path.join(INPUT_DIR, fname)
        try:
            with open(in_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"[{idx}/{len(files)}] Skip {fname}: read error ({e})")
            skipped += 1
            continue

        model_id = data.get("modelId") or data.get("model_id") or ""
        if not model_id:
            print(f"[{idx}/{len(files)}] Skip {fname}: missing modelId")
            skipped += 1
            continue

        model_url = data.get("url") or f"https://huggingface.co/{model_id}"
        print(f"[{idx}/{len(files)}] Collecting: {model_id}")


        manual_gh_urls = data.get("github_urls") or []

        reviews = collect_reviews_for_model(model_id)


        if manual_gh_urls:
            for u in manual_gh_urls:
                deep_items = deep_fetch_github_thread(u)
                for dit in deep_items:
                    reviews["GitHub"].extend(
                        extract_snippets_md(
                            dit["text"], u,
                            require_match=False,
                            terms_regex=None,
                            source="GitHub",
                            max_len_override=MAX_SNIPPET_CHARS_GITHUB
                        )
                    )

        out_obj = {
            "ModelId": model_id,
            "Url": model_url,
            "Reviews": {
                "HF": reviews.get("HF", []),
                "StackOverflow": reviews.get("StackOverflow", []),
                "GitHub": reviews.get("GitHub", []),
                "HackerNews": reviews.get("HackerNews", []),
                "Devto": reviews.get("Devto", []),
                "CodeProject": reviews.get("CodeProject", []),
                "alternativeto": reviews.get("alternativeto", []),
                "slant": reviews.get("slant", []),
            }
        }

        base_name = os.path.splitext(fname)[0]
        out_name = f"{base_name}.json"
        out_path = os.path.join(OUTPUT_DIR, out_name)
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(out_obj, f, indent=4, ensure_ascii=False)
            non_empty = [k for k, v in out_obj["Reviews"].items() if v]
            print(f"  -> Saved {out_name}. Non-empty: {', '.join(non_empty) if non_empty else 'none'}")
            updated += 1
        except Exception as e:
            print(f"Failed to write {out_name}: {e}")
            skipped += 1

    elapsed = time.time() - t0
    print(f"\nDone. Updated: {updated}, Skipped: {skipped}, Elapsed: {int(elapsed)}s")


if __name__ == "__main__":
    main()
