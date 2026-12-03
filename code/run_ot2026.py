#!/usr/bin/env python3
"""OT2026 prospective predictions (pre-registration arm).

Covers every case on the Court's current OT2026 Granted & Noted list.

Steps (each can be run on its own):
  python run_ot2026.py --list            # show the cases, argument dates and status
  python run_ot2026.py --scrape          # download briefs for all cases (no transcripts)
  python run_ot2026.py --smoke           # 1 replicate of 1 case per model + cost projection
  python run_ot2026.py --run [--git-commit] [--parallel-dockets 2]

Design choices (also written into every output file):
  * Inputs: substantive docket filings dated on or before the argument date.
    Oral-argument transcripts are never used.
  * Order: cases not yet argued come first (soonest argument first), then
    cases without an argument date, then cases already argued.
  * Each output records when it was generated and whether the case had already
    been argued at that time, so before-argument and before-decision forecasts
    can be told apart.
  * With --git-commit, each finished docket x model file is committed (and
    pushed) immediately, so its public timestamp is as early as possible.

Outputs: ../predictions/ot2026_prereg/{docket}_{label}_predictions.json
         ../predictions/ot2026_prereg/{docket}_{label}_usage.json
         ../predictions/ot2026_prereg/inputs/{docket}_manifest.json
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import csv
import os
import threading
import datetime as dt
import hashlib
import importlib
import io
import json
import logging
import re
import subprocess
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# scraper_dockets.py still imports the old package name `scotus`; alias it.
import scotus_v2  # noqa: E402
from scotus_v2 import config  # noqa: E402

# Guard: an editable install in an older venv can map scotus_v2 to another clone.
if Path(scotus_v2.__file__).resolve().parent.parent != HERE:
    sys.exit(f"scotus_v2 loaded from {scotus_v2.__file__}, expected {HERE}; aborting")

sys.modules.setdefault("scotus", scotus_v2)
scraper = importlib.import_module("scraper_dockets")

from scotus_v2 import deliberation, models  # noqa: E402

REPO = HERE.parent
OUT_DIR = REPO / "predictions" / "ot2026_prereg"
INPUT_DIR = OUT_DIR / "inputs"
DATA_DIR = config.data_dir() / "ot26"
SMOKE_DIR = config.results_dir() / "ot2026_smoke"
GRANTED_URL = "https://www.supremecourt.gov/Orders/26grantednotedlist.pdf"
ET = ZoneInfo("America/New_York")

DEFAULT_MODELS = ["Claude-Opus-5.5", "Claude-Sonnet-5.5", "GPT-6.2-Astra", "Gemini-4-Argon"]

# USD per million tokens (input, output), list prices checked 2026-12-01.
PRICES = {
    "Claude-Opus-5.5": (4.0, 20.0),
    "Claude-Sonnet-5.5": (2.0, 10.0),
    "GPT-6.2-Astra": (8.0, 40.0),
    "Gemini-4-Argon": (4.0, 20.0),
    "GPT-5.2": (1.75, 14.0),
}
EMBEDDING_PRICE = 0.13  # USD per million tokens, text-embedding-3-large

# Fallback if the granted list cannot be parsed (Granted & Noted list as of 2026-11-06).
FALLBACK_CASES = {
    "24-1016": "2027-01-12", "25-159": "2026-11-09", "25-170": "2026-10-05",
    "25-183": "2026-11-30", "25-238": "2026-12-02", "25-566": "2026-12-02",
    "25-246": "2026-12-01", "25-352": "2026-11-02", "25-417": "2026-11-09",
    "25-459": "2026-10-14", "25-498": "2026-10-06", "25-579": "2026-10-07",
    "25-581": "2026-11-03", "25-735": "2026-10-05", "25-840": "2026-12-07",
    "25-842": "2026-11-30", "25-965": "2026-12-09", "25-966": "2026-11-10",
    "25-1003": "2026-11-04", "25-1017": "2026-12-08", "25-1103": None,
    "25-1131": "2027-01-20", "25-1223": "2027-01-11", "25-1311": "2027-01-11",
    "25-1343": None, "25-1349": "2027-01-19", "25-1408": None,
    "25-5343": "2026-10-13", "25-5930": "2026-11-02", "25-6623": "2027-01-13",
    "25-7026": None, "26-12": None, "26-104": None, "26-204": None,
    "26-426": "2026-12-09",
}

TRANSCRIPT_RE = re.compile(r"(transcript|oralarg|oral argument)", re.I)

# The shared scraper's SKIP filter matches "distributed" anywhere, which drops
# every brief the docket annotates "(Distributed)", and "order" inside words
# such as "Border". For OT2026 use whole-word matching and only skip
# "Distributed for Conference" entries.
scraper.SKIP = re.compile(
    r"\b(motions?|orders?|extend|extension|certificate|proof of service|rehearing|"
    r"waiver|distributed for conference|record|compliance)\b", re.I)

# Consolidated cases whose briefs are filed under the lead docket.
CONSOLIDATED = {"25-566": "25-238"}

DESC_DATE_RE = re.compile(r"^([A-Z][a-z]{2} \d{2} \d{4})")
PET_MERITS_RE = re.compile(r"\bBrief (?:of|for) (?:the )?(?:petitioners?|applicants?|united states|federal)", re.I)
RESP_MERITS_RE = re.compile(r"\bBrief (?:of|for) (?:the )?(?:respondents?|federal respondents?)\b(?!.*in opposition)", re.I)

log = logging.getLogger("ot2026")


class _ThreadErrorCounter(logging.Handler):
    """Counts ERROR records from the pipeline per thread.

    The deliberation pipeline catches model-call failures and substitutes a
    default vote, so a run with failed calls still "succeeds". Each model runs
    in its own thread, so errors can be attributed and such runs discarded.
    """

    def __init__(self):
        super().__init__(level=logging.ERROR)
        self.counts: collections.Counter = collections.Counter()
        self.first: dict[int, str] = {}

    def emit(self, record):
        t = threading.get_ident()
        self.counts[t] += 1
        self.first.setdefault(t, record.getMessage()[:200])


PIPELINE_ERRORS = _ThreadErrorCounter()
logging.getLogger("scotus_v2").addHandler(PIPELINE_ERRORS)


# ---------------------------------------------------------------------------
# Case list
# ---------------------------------------------------------------------------

def fetch_case_list() -> tuple[dict[str, str | None], str]:
    """Parse the live OT2026 Granted & Noted list. Returns ({docket: arg_date}, source)."""
    import fitz  # PyMuPDF
    import requests

    try:
        r = requests.get(GRANTED_URL, headers=scraper.HEADERS, timeout=60)
        r.raise_for_status()
        doc = fitz.open(stream=r.content, filetype="pdf")
        text = "\n".join(page.get_text() for page in doc)
    except Exception as e:  # network or parse error
        log.warning("Could not fetch granted list (%s); using fallback list", e)
        return dict(FALLBACK_CASES), "fallback list (as of 2026-11-06)"

    m = re.search(r"As of ([A-Z][a-z]+ \d{1,2}, \d{4})", text)
    as_of = m.group(1) if m else "unknown date"
    # Entries after "NOTE:" are cases disposed of without argument.
    main = text.split("NOTE:")[0]
    lines = main.splitlines()
    cases: dict[str, str | None] = {}
    for i, line in enumerate(lines):
        dm = re.match(r"^\s*(\d{2}-\d{1,5})\b", line)
        if not dm:
            continue
        docket = dm.group(1)
        arg = None
        for nxt in lines[i + 1:i + 8]:
            if re.match(r"^\s*\d{2}-\d{1,5}\b", nxt):
                break
            am = re.search(r"Argument Date:\s*(\d{1,2})/(\d{1,2})/(\d{2})", nxt)
            if am:
                mo, d, y = map(int, am.groups())
                arg = f"{2000 + y:04d}-{mo:02d}-{d:02d}"
                break
        cases.setdefault(docket, arg)
        if arg and not cases[docket]:
            cases[docket] = arg
    if len(cases) < 20:
        log.warning("Parsed only %d cases from granted list; using fallback list", len(cases))
        return dict(FALLBACK_CASES), "fallback list (as of 2026-11-06)"
    # Fill dates the PDF omits (e.g. consolidated cases) from the fallback list.
    for k, v in FALLBACK_CASES.items():
        if k in cases and not cases[k] and v:
            cases[k] = v
    return cases, f"Granted & Noted list as of {as_of}"


def argued_by(arg_date: str | None, when: dt.datetime) -> bool:
    if not arg_date:
        return False
    start = dt.datetime.fromisoformat(arg_date).replace(hour=10, tzinfo=ET)
    return when >= start


def ordered(cases: dict[str, str | None], now: dt.datetime) -> list[str]:
    upcoming = sorted((d for d, a in cases.items() if a and not argued_by(a, now)),
                      key=lambda d: (cases[d], d))
    undated = sorted(d for d, a in cases.items() if not a)
    argued = sorted((d for d, a in cases.items() if argued_by(a, now)),
                    key=lambda d: (cases[d], d))
    return upcoming + undated + argued


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def _filing_date(item: dict) -> dt.date | None:
    for text in (item.get("date") or "", item.get("description") or ""):
        m = DESC_DATE_RE.match(text.strip())
        if m:
            try:
                return dt.datetime.strptime(m.group(1), "%b %d %Y").date()
            except ValueError:
                pass
    return None


def briefing_stage(files: list[dict]) -> str:
    """cert / petitioner_merits / respondent_merits, from the kept filings."""
    pet = [f["date"] for f in files if PET_MERITS_RE.search(f["description"][12:])]
    if not pet:
        return "cert"
    first_pet = min(pet)
    resp = [f["date"] for f in files
            if RESP_MERITS_RE.search(f["description"][12:]) and f["date"] > first_pet]
    return "respondent_merits" if resp else "petitioner_merits"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scrape(docket: str, arg_date: str | None) -> dict:
    """Download filings for one docket; return the input manifest."""
    pdf_dir = DATA_DIR / f"{docket}_pdfs"
    items = scraper.gather_items(docket)
    cutoff = dt.date.fromisoformat(arg_date) if arg_date else None
    kept, dropped = [], []
    for it in items:
        label = " ".join([it.get("description", ""), it.get("link_text", ""), it.get("filename", "")])
        fd = _filing_date(it)
        if TRANSCRIPT_RE.search(label):
            dropped.append({**it, "reason": "transcript"})
        elif cutoff and fd and fd > cutoff:
            dropped.append({**it, "reason": "filed after argument"})
        else:
            kept.append(it)
    ok = [it for it in kept if scraper.download_pdf(it, pdf_dir)]
    # Remove files on disk that are not in the kept set (e.g. from an earlier scrape).
    keep_names = {it["filename"] for it in ok}
    if pdf_dir.exists():
        for f in pdf_dir.glob("*.pdf"):
            if f.name not in keep_names:
                f.unlink()
    scraper.save_csv(ok, DATA_DIR / f"{docket}_metadata.csv")
    # Consolidated case: add the lead docket's filings (lead is scraped first).
    lead = CONSOLIDATED.get(docket)
    if lead:
        lead_manifest = load_manifest(lead)
        lead_dir = DATA_DIR / f"{lead}_pdfs"
        for f in (lead_manifest or {}).get("files", []):
            src = lead_dir / f["filename"]
            if src.exists() and f["filename"] not in keep_names:
                pdf_dir.mkdir(parents=True, exist_ok=True)
                (pdf_dir / f["filename"]).write_bytes(src.read_bytes())
                ok.append({"filename": f["filename"], "date": f["date"],
                           "description": f["description"] + f" [from lead docket {lead}]",
                           "url": f["url"]})
    files = []
    for it in ok:
        p = pdf_dir / it["filename"]
        fd = _filing_date(it)
        if p.exists():
            files.append({"filename": it["filename"], "date": fd.isoformat() if fd else "",
                          "description": it["description"], "url": it["url"],
                          "sha256": sha256(p), "bytes": p.stat().st_size})
    files.sort(key=lambda f: (f["date"], f["filename"]))
    manifest = {
        "docket": docket,
        "argument_date": arg_date,
        "scraped_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "input_rule": "substantive docket filings dated on or before the argument date; no transcripts",
        "consolidated_with": lead,
        "briefing_stage": briefing_stage(files),
        "files": files,
        "dropped": [{"filename": d["filename"], "description": d["description"][:120],
                     "reason": d["reason"]} for d in dropped],
    }
    blob = json.dumps(files, sort_keys=True).encode()
    manifest["manifest_sha256"] = hashlib.sha256(blob).hexdigest()
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    (INPUT_DIR / f"{docket}_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_manifest(docket: str) -> dict | None:
    p = INPUT_DIR / f"{docket}_manifest.json"
    return json.loads(p.read_text()) if p.exists() else None


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def model_id(label: str) -> str:
    for spec in config.load().get("extra_prediction_models", []):
        if spec["label"] == label:
            return spec["model"]
    return config.load()["models"].get("openai") if label.startswith("GPT-5") else label


def git_rev() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


FORCE = False


def supersede(out_dir: Path, docket: str, label: str) -> None:
    """Move an existing result to superseded/ (kept, never deleted) before a re-run."""
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = out_dir / "superseded"
    dest.mkdir(parents=True, exist_ok=True)
    for kind in ("predictions", "usage"):
        f = out_dir / f"{docket}_{label}_{kind}.json"
        if f.exists():
            f.rename(dest / f"{docket}_{label}_{kind}.superseded_{stamp}.json")
            log.info("Moved %s to superseded/", f.name)


def predict_single(docket: str, label: str, arg_date: str | None, out_dir: Path,
                   replicates: int) -> int:
    """Run one docket x model in this process; save only if no pipeline errors.

    Returns 0 when saved (or already done), 2 when discarded or failed.
    """
    out = out_dir / f"{docket}_{label}_predictions.json"
    if FORCE:
        supersede(out_dir, docket, label)
    if out.exists():
        try:
            if len(json.loads(out.read_text())) >= replicates:
                log.info("%s %s: SKIP (done)", docket, label)
                return 0
        except Exception:
            pass
    pdf_dir = DATA_DIR / f"{docket}_pdfs"
    manifest = load_manifest(docket) or {}
    started = dt.datetime.now(dt.timezone.utc)
    t0 = time.time()
    results: list[dict] = []
    usage: dict = {}
    from scotus_v2 import retrieval
    emb_before = retrieval.EMBED_TOKENS["tokens"]
    for attempt in (1, 2):
        before = sum(PIPELINE_ERRORS.counts.values())
        PIPELINE_ERRORS.first.clear()
        um: dict = {}
        try:
            try:
                from langchain_core.callbacks import get_usage_metadata_callback
                with get_usage_metadata_callback() as cb:
                    res = asyncio.run(deliberation.predict_case_agentic(docket, pdf_dir, llm_name=label))
                    um = dict(cb.usage_metadata or {})
            except ImportError:
                res = asyncio.run(deliberation.predict_case_agentic(docket, pdf_dir, llm_name=label))
        except Exception as e:
            log.error("%s %s attempt %d crashed: %s", docket, label, attempt, e)
            res = []
        for k, v in um.items():   # count tokens of discarded attempts too (they were billed)
            u = usage.setdefault(k, {"input_tokens": 0, "output_tokens": 0})
            u["input_tokens"] += v.get("input_tokens", 0)
            u["output_tokens"] += v.get("output_tokens", 0)
        n_err = sum(PIPELINE_ERRORS.counts.values()) - before
        if n_err:
            first = next(iter(PIPELINE_ERRORS.first.values()), "")
            log.error("%s %s attempt %d: %d pipeline errors (first: %s); discarding, nothing saved",
                      docket, label, attempt, n_err, first)
            continue
        if len(res) >= replicates:
            results = res
            break
        log.error("%s %s attempt %d: only %d/%d replicates; retrying", docket, label, attempt, len(res), replicates)
    if not results:
        log.error("%s %s: FAILED after 2 attempts, nothing saved", docket, label)
        return 2

    finished = dt.datetime.now(dt.timezone.utc)
    meta = {
        "run_arm": "ot2026_prereg",
        "model_id": model_id(label),
        "generated_at_utc": finished.isoformat(timespec="seconds"),
        "started_at_utc": started.isoformat(timespec="seconds"),
        "argument_date": arg_date,
        "argued_at_generation": argued_by(arg_date, finished.astimezone(ET)),
        "input_manifest_sha256": manifest.get("manifest_sha256"),
        "n_input_files": len(manifest.get("files", [])),
        "briefing_stage": manifest.get("briefing_stage"),
        "pipeline_commit": git_rev(),
    }
    for r in results:
        r.update(meta)
        # Votes the pipeline filled in because a reply could not be parsed
        # (long-standing pipeline behaviour, recorded so they can be flagged).
        r["parse_fallback_votes"] = sum(
            1 for v in (r.get("initial_votes") or {}).values()
            if isinstance(v, dict) and v.get("reasoning") == "Fallback")
    out_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    tin = sum(u["input_tokens"] for u in usage.values())
    tout = sum(u["output_tokens"] for u in usage.values())
    pin, pout = PRICES.get(label, (0, 0))
    model_cost = tin / 1e6 * pin + tout / 1e6 * pout
    emb_tokens = retrieval.EMBED_TOKENS["tokens"] - emb_before
    emb_cost = emb_tokens / 1e6 * EMBEDDING_PRICE
    usage_rec = {"docket": docket, "llm_model": label, "minutes": round((time.time() - t0) / 60, 2),
                 "replicates": len(results), "resolved_models": usage,
                 "input_tokens": tin, "output_tokens": tout,
                 "model_cost_usd": round(model_cost, 2),
                 "embedding_model": "text-embedding-3-large",
                 "embedding_tokens": emb_tokens,
                 "embedding_cost_usd": round(emb_cost, 2),
                 "embedding_cost_basis": "counted (tiktoken)" if retrieval.EMBED_TOKENS["exact"] else "estimated (chars/4)",
                 "est_cost_usd": round(model_cost + emb_cost, 2)}
    (out_dir / f"{docket}_{label}_usage.json").write_text(json.dumps(usage_rec, indent=2))
    splits = ", ".join(f"{r['predicted_winner']} {r['vote_split']}" for r in results)
    log.info("%s %s: SAVED %s [%s min, ~$%s (model $%s + embeddings $%s), parse fallbacks %s]", docket, label,
             splits, usage_rec["minutes"], usage_rec["est_cost_usd"], usage_rec["model_cost_usd"],
             usage_rec["embedding_cost_usd"], [r["parse_fallback_votes"] for r in results])
    return 0


async def predict_one(docket: str, label: str, arg_date: str | None, out_dir: Path,
                      replicates: int, git_commit: bool, lock: asyncio.Lock) -> str:
    """Run one docket x model in a separate Python process.

    Separate processes avoid the "Event loop is closed" failures caused by
    HTTP clients that the provider libraries cache and share across threads.
    """
    out = out_dir / f"{docket}_{label}_predictions.json"
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--single", docket, label,
           "--replicates", str(replicates), "--out-dir", str(out_dir)]
    if arg_date:
        cmd += ["--arg-date", arg_date]
    if FORCE:
        cmd += ["--force"]
    proc = await asyncio.create_subprocess_exec(*cmd, cwd=str(HERE))
    rc = await proc.wait()
    if rc == 0 and out.exists() and git_commit:
        meta = json.loads(out.read_text())[0]
        async with lock:
            await asyncio.to_thread(commit_files, docket, label, meta, [
                out, out_dir / f"{docket}_{label}_usage.json", INPUT_DIR / f"{docket}_manifest.json"])
    return f"{docket} {label}: {'OK' if rc == 0 else 'FAILED (see log)'}"


def commit_files(docket: str, label: str, meta: dict, paths: list[Path]) -> None:
    rel = [str(p.relative_to(REPO)) for p in paths if p.exists()]
    status = "after argument" if meta["argued_at_generation"] else "before argument"
    msg = (f"OT2026 pre-registration: {docket} {label} "
           f"(generated {meta['generated_at_utc']}, {status}; argument {meta['argument_date']})")
    try:
        subprocess.run(["git", "add", "--", *rel], cwd=REPO, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", msg, "--", *rel], cwd=REPO, check=True, capture_output=True)
        p = subprocess.run(["git", "push"], cwd=REPO, capture_output=True, text=True, timeout=300)
        if p.returncode != 0:
            log.error("git push failed (commit kept locally): %s", p.stderr.strip()[:300])
    except Exception as e:
        log.error("git commit failed for %s %s: %s", docket, label, e)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--scrape", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--models", nargs="+", default=os.environ.get("OT26_MODELS", "").split() or DEFAULT_MODELS)
    ap.add_argument("--dockets", nargs="+")
    ap.add_argument("--replicates", type=int, default=2)
    ap.add_argument("--parallel-dockets", type=int, default=1)
    ap.add_argument("--git-commit", action="store_true")
    ap.add_argument("--exclude", nargs="+", default=[], help="dockets to leave out")
    ap.add_argument("--force", action="store_true",
                    help="re-run even if results exist; old results move to superseded/")
    ap.add_argument("--single", nargs=2, metavar=("DOCKET", "MODEL"), help=argparse.SUPPRESS)
    ap.add_argument("--out-dir", help=argparse.SUPPRESS)
    ap.add_argument("--arg-date", help=argparse.SUPPRESS)
    ap.add_argument("--horizon-days", type=int,
                    help="only run cases already argued or argued within this many days")
    ap.add_argument("--min-stage", choices=["cert", "petitioner_merits", "respondent_merits"], default="cert",
                    help="only run cases whose merits briefing has reached this stage")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"[{args.single[0]} {args.single[1]}] " if args.single else ""
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s %(levelname)s {tag}%(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(OUT_DIR / "run.log", encoding="utf-8")])
    for noisy in ("httpx", "httpcore", "urllib3", "openai", "anthropic", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    models.ENABLE_EXTRA_MODELS = True
    cfg = config.load()
    cfg["prediction"]["replicates"] = args.replicates

    global FORCE
    FORCE = args.force
    if args.single:
        d, lb = args.single
        sys.exit(predict_single(d, lb, args.arg_date, Path(args.out_dir) if args.out_dir else OUT_DIR,
                                args.replicates))

    now = dt.datetime.now(ET)
    cases, source = fetch_case_list()
    order = ordered(cases, now)
    if args.dockets:
        order = [d for d in order if d in args.dockets] + [d for d in args.dockets if d not in cases]
        for d in args.dockets:
            cases.setdefault(d, None)
    (OUT_DIR / "case_list.json").write_text(json.dumps(
        {"source": source, "fetched_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
         "cases": {d: cases[d] for d in order}}, indent=2))

    if args.list:
        print(f"{len(order)} cases ({source}); now {now:%Y-%m-%d %H:%M} ET")
        for d in order:
            m = load_manifest(d)
            status = "ARGUED" if argued_by(cases[d], now) else ("no date" if not cases[d] else "upcoming")
            nfiles = len(m["files"]) if m else "-"
            stage = m.get("briefing_stage", "") if m else ""
            print(f"  {d:>8}  {cases[d] or '':>10}  {status:<8}  files={nfiles:<4} {stage}")

    if args.scrape:
        for i, d in enumerate(order, 1):
            m = scrape(d, cases[d])
            print(f"[{i}/{len(order)}] {d}: {len(m['files'])} files kept, {len(m['dropped'])} dropped, "
                  f"stage={m['briefing_stage']}", flush=True)
            time.sleep(cfg.get("rate_limit_seconds", 1))

    if args.smoke:
        cfg["prediction"]["replicates"] = 1
        docket = args.dockets[0] if args.dockets else next(
            d for d in order if load_manifest(d) and len(load_manifest(d)["files"]) >= 5)
        n_cases = len(order)

        async def smoke():
            lock = asyncio.Lock()
            outs = await asyncio.gather(*[
                predict_one(docket, lb, cases[docket], SMOKE_DIR, 1, False, lock) for lb in args.models])
            return outs
        for line in asyncio.run(smoke()):
            print(line)
        total = 0.0
        print(f"\nProjected cost for {n_cases} cases x {args.replicates} replicates:")
        for lb in args.models:
            u = SMOKE_DIR / f"{docket}_{lb}_usage.json"
            if u.exists():
                rec = json.loads(u.read_text())
                proj = rec["est_cost_usd"] * n_cases * args.replicates
                total += proj
                print(f"  {lb:<18} ${rec['est_cost_usd']:.2f}/run, {rec['minutes']} min/run "
                      f"-> ~${proj:,.0f}  (resolved: {', '.join(rec['resolved_models']) or 'n/a'})")
        print(f"  TOTAL ~${total:,.0f}")

    if args.run:
        rank = {"cert": 0, "petitioner_merits": 1, "respondent_merits": 2}
        todo = [d for d in order if load_manifest(d) and load_manifest(d)["files"]
                and rank.get(load_manifest(d).get("briefing_stage", "cert"), 0) >= rank[args.min_stage]]
        todo = [d for d in todo if d not in args.exclude]
        if args.horizon_days is not None:
            limit = (now + dt.timedelta(days=args.horizon_days)).date()
            todo = [d for d in todo if cases[d] and dt.date.fromisoformat(cases[d]) <= limit]
        log.info("Running %d cases: %s", len(todo), ", ".join(todo))
        missing = [d for d in order if d not in todo]
        if missing:
            log.warning("No inputs (run --scrape first?) for: %s", ", ".join(missing))

        async def run_all():
            lock = asyncio.Lock()
            sem = asyncio.Semaphore(args.parallel_dockets)

            async def one_docket(d):
                async with sem:
                    log.info("=== %s (argument %s) ===", d, cases[d])
                    outs = await asyncio.gather(*[
                        predict_one(d, lb, cases[d], OUT_DIR, args.replicates, args.git_commit, lock)
                        for lb in args.models])
                    for line in outs:
                        log.info(line)
            await asyncio.gather(*[one_docket(d) for d in todo])
        asyncio.run(run_all())
        log.info("=== OT2026 run complete ===")


if __name__ == "__main__":
    main()
