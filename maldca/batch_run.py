# batch_run.py — MALDCA Batch Analysis Runner
#
# Runs all N×(N-1)/2 country pairs for every PDF found in PDF_DIR.
# Outputs:
#   results/mdcs_matrix.csv      — N×N symmetric MDCS score matrix
#   results/dimensions_all.csv   — per-pair FE/PS/OS/CC/NF + metadata
#   results/pair_results.json    — full output for every pair (all fields)
#   results/summary.txt          — tier distribution, flag counts, top divergences
#
# Usage:
#   python batch_run.py                       # run all discovered pairs
#   python batch_run.py --dry-run             # show pairs without running
#   python batch_run.py --force               # ignore cache, re-run everything
#   python batch_run.py --countries USA UAE   # run only pairs involving these

import argparse
import csv
import json
import logging
import sys
import time
from datetime import datetime
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import PDF_DIR, RESULTS_DIR, CACHE_DB
from core.state import make_initial_state
from agents.orchestrator import get_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("batch_run")

# ─────────────────────────────────────────────────────────────────────────────
# PDF filename → country name mapping
# Add new countries here as PDFs become available.
# ─────────────────────────────────────────────────────────────────────────────

PDF_COUNTRY_MAP: dict[str, str] = {
    "UDRP_Policy_ICANN_2024.txt":      "UDRP",
    "dominica_dmdrp.pdf":              "Dominica",
    "italy_itdrp.pdf":                 "Italy",
    "poland_pldrp.pdf":                "Poland",
    "uae_aedrp.pdf":                   "UAE",
    "usa_usdrp.pdf":                   "USA",
    "2016-01-audrp-29sept2022.pdf":    "Australia",
    "Dispute-Resolution-Policy-WIPO-1.pdf": "Ireland",
    "cdrppolicy_-_en.pdf":             "Canada",
    "Dispute-Resolution-Service-Policy-post-1st-Oct-2016.pdf": "UK",
    "Dispute_Resolution_Regulations_for_.nl_Domain_Names.pdf": "Netherlands",
    "Taiwan_Domain_Name_Dispute_Resolution_Policy_EN.txt":     "Taiwan",
    "india_indrp.pdf":                 "India",
    "malaysia_mydrp.pdf":              "Malaysia",
    "turkey_iaaucm.pdf":               "Turkey",
    "southafrica_zadna_adr_ocr.txt":   "SouthAfrica",
    "hongkong_hkdrp_policy.txt":       "HongKong",
    "saudi_sdrp.txt":                  "SaudiArabia",
    "switzerland_chdrp.txt":           "Switzerland",
    "kazakhstan_kzdrp.txt":            "Kazakhstan",
    "vietnam_vndrp.txt":               "Vietnam",
    "serbia_rs_pravilnik.pdf":         "Serbia",
    "isleoeman_iomdrp.txt":            "IsleOfMan",
    "estonia_eerdr.txt":               "Estonia",
    "iceland_isdrp.txt":               "Iceland",
    "slovenia_sidrp.txt":              "Slovenia",
    "kuwait_complaints.txt":           "Kuwait",
}

# Convergence tier thresholds (mirrors reasoning.py)
TIERS = [
    (0.80, "strong convergence"),
    (0.65, "moderate convergence"),
    (0.50, "partial convergence"),
    (0.35, "limited convergence"),
    (0.00, "structural divergence"),
]


def convergence_tier(mdcs: float) -> str:
    for threshold, label in TIERS:
        if mdcs >= threshold:
            return label
    return "structural divergence"


# ─────────────────────────────────────────────────────────────────────────────
# Pair discovery
# ─────────────────────────────────────────────────────────────────────────────

def discover_available_countries(filter_list: list[str] | None = None) -> dict[str, str]:
    """
    Scan PDF_DIR for known PDFs and return {country: file_url}.
    If filter_list is given, only return countries in that list.
    """
    available = {}
    for filename, country in PDF_COUNTRY_MAP.items():
        path = PDF_DIR / filename
        if path.exists():
            available[country] = f"file://{path.resolve()}"
        else:
            logger.debug("PDF not found, skipping: %s", path)

    if filter_list:
        available = {k: v for k, v in available.items() if k in filter_list}

    return available


def generate_pairs(
    available: dict[str, str],
) -> list[tuple[str, str, str, str]]:
    """
    Return all unique unordered pairs as (country1, country2, url1, url2).
    N countries → N*(N-1)/2 pairs.
    """
    countries = sorted(available.keys())
    pairs = []
    for c1, c2 in combinations(countries, 2):
        pairs.append((c1, c2, available[c1], available[c2]))
    return pairs


# ─────────────────────────────────────────────────────────────────────────────
# Cache helpers
# ─────────────────────────────────────────────────────────────────────────────

def _cached_countries(cache_db: Path) -> set[tuple[str, str]]:
    """Return set of (country1, country2) pairs already in the cache."""
    try:
        import sqlite3
        conn = sqlite3.connect(cache_db)
        rows = conn.execute(
            "SELECT country1, country2 FROM pair_results"
        ).fetchall()
        conn.close()
        # Store both orderings so the lookup works regardless of pair order
        cached = set()
        for c1, c2 in rows:
            cached.add((c1, c2))
            cached.add((c2, c1))
        return cached
    except Exception:
        return set()


# ─────────────────────────────────────────────────────────────────────────────
# Single-pair runner
# ─────────────────────────────────────────────────────────────────────────────

def run_pair(
    graph,
    country1: str,
    country2: str,
    url1: str,
    url2: str,
) -> dict:
    """
    Run the pipeline for one pair. Returns the final state dict.
    Adds elapsed_seconds to the returned dict.
    Catches all exceptions — returns an error dict so batch never aborts.
    """
    t0 = time.time()
    try:
        state = make_initial_state(url1, url2, country1, country2)
        final = graph.invoke(state)
        final["elapsed_seconds"] = round(time.time() - t0, 1)
        return final
    except Exception as e:
        logger.error("FAILED (%s, %s): %s", country1, country2, e, exc_info=True)
        return {
            "country1": country1,
            "country2": country2,
            "errors":   [str(e)],
            "mdcs_result": None,
            "elapsed_seconds": round(time.time() - t0, 1),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Output writers
# ─────────────────────────────────────────────────────────────────────────────

def write_matrix_csv(results: list[dict], out_dir: Path):
    """
    Write symmetric N×N MDCS score matrix.
    Diagonal = 1.0 (self-comparison).
    Empty cells for pairs that failed.
    """
    countries = sorted({r["country1"] for r in results} | {r["country2"] for r in results})
    # Build lookup: (c1,c2) → mdcs
    scores: dict[tuple, float] = {}
    for r in results:
        mdcs = (r.get("mdcs_result") or {}).get("mdcs")
        if mdcs is not None:
            scores[(r["country1"], r["country2"])] = mdcs
            scores[(r["country2"], r["country1"])] = mdcs

    path = out_dir / "mdcs_matrix.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + countries)
        for c1 in countries:
            row = [c1]
            for c2 in countries:
                if c1 == c2:
                    row.append("1.0000")
                else:
                    v = scores.get((c1, c2))
                    row.append(f"{v:.4f}" if v is not None else "")
            w.writerow(row)
    logger.info("Matrix CSV → %s", path)


def write_dimensions_csv(results: list[dict], out_dir: Path):
    """
    Write one row per pair with all MDCS dimensions + metadata.
    """
    path = out_dir / "dimensions_all.csv"
    fieldnames = [
        "country1", "country2",
        "mdcs", "mdcs_raw",
        "fe", "ps", "os", "cc", "nf",
        "mechanism_guard_fired", "mechanism_penalty",
        "wang_cosine", "fpr", "is_false_positive",
        "severity", "tier",
        "elapsed_seconds", "errors",
    ]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in results:
            mr = r.get("mdcs_result") or {}
            dims = mr.get("dimensions") or {}
            w.writerow({
                "country1":               r.get("country1", ""),
                "country2":               r.get("country2", ""),
                "mdcs":                   mr.get("mdcs", ""),
                "mdcs_raw":               mr.get("mdcs_raw", ""),
                "fe":                     dims.get("fe", ""),
                "ps":                     dims.get("ps", ""),
                "os":                     dims.get("os", ""),
                "cc":                     dims.get("cc", ""),
                "nf":                     dims.get("nf", ""),
                "mechanism_guard_fired":  mr.get("mechanism_guard_fired", ""),
                "mechanism_penalty":      mr.get("mechanism_penalty", ""),
                "wang_cosine":            mr.get("wang_cosine", ""),
                "fpr":                    mr.get("fpr", ""),
                "is_false_positive":      mr.get("is_semantic_false_positive", ""),
                "severity":               mr.get("severity", ""),
                "tier":                   convergence_tier(mr.get("mdcs", 0.0)) if mr else "",
                "elapsed_seconds":        r.get("elapsed_seconds", ""),
                "errors":                 "; ".join(r.get("errors") or []),
            })
    logger.info("Dimensions CSV → %s", path)


def write_pair_json(results: list[dict], out_dir: Path):
    """
    Write full pipeline output for every pair (serializable fields only).
    """
    serializable = []
    for r in results:
        serializable.append({
            "country1":    r.get("country1"),
            "country2":    r.get("country2"),
            "mdcs_result": r.get("mdcs_result"),
            "explanation": r.get("explanation"),
            "errors":      r.get("errors", []),
            "cache_hit":   r.get("cache_hit", False),
            "elapsed_seconds": r.get("elapsed_seconds"),
        })

    path = out_dir / "pair_results.json"
    with open(path, "w") as f:
        json.dump(serializable, f, indent=2)
    logger.info("Pair JSON → %s", path)


def write_summary(results: list[dict], out_dir: Path, elapsed_total: float):
    """
    Write a human-readable summary: tier distribution, guard stats, top scores.
    """
    successful = [r for r in results if r.get("mdcs_result")]
    failed     = [r for r in results if not r.get("mdcs_result")]

    tier_counts: dict[str, int] = {}
    guard_count = 0
    fpr_count   = 0
    scored = []

    for r in successful:
        mr   = r["mdcs_result"]
        mdcs = mr.get("mdcs", 0.0)
        tier = convergence_tier(mdcs)
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        if mr.get("mechanism_guard_fired"):
            guard_count += 1
        if mr.get("is_semantic_false_positive"):
            fpr_count += 1
        scored.append((r["country1"], r["country2"], mdcs, tier))

    scored.sort(key=lambda x: x[2], reverse=True)

    lines = [
        "=" * 60,
        f"  MALDCA Batch Run Summary",
        f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "=" * 60,
        "",
        f"Total pairs run:       {len(results)}",
        f"  Successful:          {len(successful)}",
        f"  Failed:              {len(failed)}",
        f"  Mechanism guard:     {guard_count} pairs ({guard_count/max(len(successful),1)*100:.0f}%)",
        f"  Semantic FPR flag:   {fpr_count} pairs",
        f"  Total wall time:     {elapsed_total:.0f}s",
        "",
        "Convergence Tier Distribution:",
    ]
    for _, label in TIERS:
        count = tier_counts.get(label, 0)
        bar = "█" * count
        lines.append(f"  {label:<26}  {count:2d}  {bar}")

    lines += ["", "Ranked Pairs (highest → lowest MDCS):"]
    for c1, c2, mdcs, tier in scored:
        lines.append(f"  {c1:<12} vs {c2:<12}  {mdcs:.4f}  ({tier})")

    if failed:
        lines += ["", "Failed Pairs:"]
        for r in failed:
            err = "; ".join(r.get("errors") or ["unknown"])
            lines.append(f"  {r['country1']} vs {r['country2']}: {err}")

    text = "\n".join(lines)
    path = out_dir / "summary.txt"
    path.write_text(text)
    print("\n" + text + "\n")
    logger.info("Summary → %s", path)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Run MALDCA on all available country pairs"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="List pairs that would be run without executing them"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Ignore cache — re-run and overwrite all pairs"
    )
    parser.add_argument(
        "--countries", nargs="+", metavar="COUNTRY",
        help="Restrict to pairs involving these countries only"
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable DEBUG logging"
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # ── Discover PDFs ─────────────────────────────────────────────────────
    available = discover_available_countries(args.countries)
    if not available:
        print("No PDFs found in", PDF_DIR)
        print("Expected files:", list(PDF_COUNTRY_MAP.keys()))
        sys.exit(1)

    pairs = generate_pairs(available)
    print(f"\nDiscovered {len(available)} countries: {', '.join(sorted(available))}")
    print(f"Pairs to run: {len(pairs)}\n")

    if args.dry_run:
        for c1, c2, u1, u2 in pairs:
            print(f"  {c1} vs {c2}")
        return

    # ── Filter out cached pairs (unless --force) ──────────────────────────
    if not args.force:
        cached = _cached_countries(CACHE_DB)
        skipped = [(c1, c2) for c1, c2, _, _ in pairs if (c1, c2) in cached]
        pairs_to_run = [(c1, c2, u1, u2) for c1, c2, u1, u2 in pairs
                        if (c1, c2) not in cached]
        if skipped:
            print(f"Skipping {len(skipped)} cached pairs "
                  f"(use --force to re-run): {[f'{a} vs {b}' for a, b in skipped]}\n")
    else:
        pairs_to_run = pairs

    # ── Prepare output directory ─────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load graph once ───────────────────────────────────────────────────
    logger.info("Initialising pipeline…")
    graph, _ = get_pipeline()

    if not pairs_to_run:
        print("All pairs already cached — loading from cache to regenerate outputs…")

    # ── Run pairs ─────────────────────────────────────────────────────────
    results = []
    t_total_start = time.time()

    for i, (c1, c2, u1, u2) in enumerate(pairs_to_run, 1):
        print(f"[{i}/{len(pairs_to_run)}] {c1} vs {c2} …", end=" ", flush=True)
        result = run_pair(graph, c1, c2, u1, u2)
        results.append(result)

        mr = result.get("mdcs_result") or {}
        if mr:
            mdcs = mr.get("mdcs", 0.0)
            tier = convergence_tier(mdcs)
            guard = "⚠ guard" if mr.get("mechanism_guard_fired") else ""
            fpr   = "⚠ FPR"  if mr.get("is_semantic_false_positive") else ""
            flags = " ".join(filter(None, [guard, fpr]))
            print(f"MDCS={mdcs:.4f} ({tier}) {flags}  [{result.get('elapsed_seconds', '?')}s]")
        else:
            errs = result.get("errors") or ["unknown error"]
            print(f"FAILED: {errs[0]}")

    # Also include pairs that were in cache (load from cache for complete matrix)
    if not args.force:
        for c1, c2, u1, u2 in pairs:
            if (c1, c2) in cached:
                # Re-run to get cached result via pipeline (cache hit path)
                result = run_pair(graph, c1, c2, u1, u2)
                results.append(result)

    elapsed_total = round(time.time() - t_total_start, 1)

    # ── Write outputs ─────────────────────────────────────────────────────
    print(f"\nWriting results to {RESULTS_DIR}/…")
    write_matrix_csv(results, RESULTS_DIR)
    write_dimensions_csv(results, RESULTS_DIR)
    write_pair_json(results, RESULTS_DIR)
    write_summary(results, RESULTS_DIR, elapsed_total)


if __name__ == "__main__":
    main()
