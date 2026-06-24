# pipeline.py — Entry point for running MALDCA on a single document pair
#
# Usage:
#   python pipeline.py
#   python pipeline.py --country1 USA --country2 UDRP
#
# Or as a library:
#   from pipeline import run
#   result = run("https://...", "https://...", "USA", "UDRP")

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from core.state import make_initial_state
from agents.orchestrator import get_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Test document URLs (Wang et al. known documents) ─────────────────────────
# Replace with real URLs from the CSV corpus files when available.
SAMPLE_PAIRS = {
    ("USA", "UDRP"): {
        "doc1_url": "file:///Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/maldca/data/wang_10_countries/usa_usdrp.txt",
        "doc2_url": "file:///Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/maldca/data/udrp.txt",
    },
    ("Dominica", "UDRP"): {
        "doc1_url": "file:///Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/maldca/data/wang_10_countries/dominica_dmdrp.txt",
        "doc2_url": "file:///Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/maldca/data/udrp.txt",
    },
}


def run(
    doc1_url: str,
    doc2_url: str,
    country1: str,
    country2: str,
    verbose: bool = False,
) -> dict:
    """
    Run the full MALDCA pipeline on a document pair.
    Returns the final state dict.
    """
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    graph, cache = get_pipeline()

    initial_state = make_initial_state(
        doc1_url=doc1_url,
        doc2_url=doc2_url,
        country1=country1,
        country2=country2,
    )

    logger.info("Starting MALDCA pipeline: (%s, %s)", country1, country2)
    final_state = graph.invoke(initial_state)

    return final_state


def print_result(state: dict):
    """Pretty-print the pipeline result."""
    print("\n" + "=" * 60)
    print(f"  MALDCA Result: {state.get('country1')} vs {state.get('country2')}")
    print("=" * 60)

    mdcs = state.get("mdcs_result") or {}
    if mdcs:
        print(f"\n  MDCS Score:  {mdcs.get('mdcs', 'N/A'):.4f}")
        print(f"  Wang Cosine: {mdcs.get('wang_cosine', 'N/A'):.4f}")
        print(f"  FPR:         {mdcs.get('fpr', 'N/A'):.4f}")
        print(f"  False Positive: {mdcs.get('is_semantic_false_positive', False)}")
        print(f"  Mechanism Guard Fired: {mdcs.get('mechanism_guard_fired', False)}")

        dims = mdcs.get("dimensions", {})
        if dims:
            print("\n  Dimensions:")
            for name, val in dims.items():
                print(f"    {name.upper():4s}: {val:.4f}")

    expl = state.get("explanation")
    if expl:
        print(f"\n  Explanation:\n  {expl}")

    errs = state.get("errors", [])
    if errs:
        print(f"\n  Errors ({len(errs)}):")
        for e in errs:
            print(f"    - {e}")

    print()


def main():
    parser = argparse.ArgumentParser(description="Run MALDCA on a document pair")
    parser.add_argument("--country1", default="USA",  help="First country/policy name")
    parser.add_argument("--country2", default="UDRP", help="Second country/policy name")
    parser.add_argument("--url1",  default=None, help="URL/path for document 1")
    parser.add_argument("--url2",  default=None, help="URL/path for document 2")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--json-out", action="store_true", help="Print result as JSON")
    args = parser.parse_args()

    pair_key = (args.country1, args.country2)
    if args.url1 and args.url2:
        doc1_url = args.url1
        doc2_url = args.url2
    elif pair_key in SAMPLE_PAIRS:
        doc1_url = SAMPLE_PAIRS[pair_key]["doc1_url"]
        doc2_url = SAMPLE_PAIRS[pair_key]["doc2_url"]
    else:
        print(f"No URLs provided and no sample pair for ({args.country1}, {args.country2}).")
        print("Provide --url1 and --url2, or add the pair to SAMPLE_PAIRS in pipeline.py")
        sys.exit(1)

    state = run(doc1_url, doc2_url, args.country1, args.country2, args.verbose)

    if args.json_out:
        # Only serializable fields
        output = {
            "country1":    state.get("country1"),
            "country2":    state.get("country2"),
            "mdcs_result": state.get("mdcs_result"),
            "explanation": state.get("explanation"),
            "errors":      state.get("errors", []),
            "cache_hit":   state.get("cache_hit", False),
        }
        print(json.dumps(output, indent=2))
    else:
        print_result(state)


if __name__ == "__main__":
    main()
