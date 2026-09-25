# ig_run.py — Entry point for running the IG 2.0 Coding Agent on a statute section
#
# Usage:
#   python ig_run.py --file data/cyberlaw/dpdp_2023_section9.txt --label "DPDP-9"
#   python ig_run.py --text "..." --label "DPDP-9"

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from agents.ig_agent import IGCodingAgent, render_report
from config import RESULTS_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run the IG 2.0 Coding Agent on a statute section")
    parser.add_argument("--file", help="Path to a text file containing the statute section")
    parser.add_argument("--text", help="Statute section text (inline)")
    parser.add_argument("--label", required=True, help="Section label, e.g. 'DPDP-9'")
    parser.add_argument("--out-prefix", default=None, help="Output filename prefix (default: label)")
    args = parser.parse_args()

    if args.file:
        section_text = Path(args.file).read_text()
    elif args.text:
        section_text = args.text
    else:
        print("Provide --file or --text")
        sys.exit(1)

    agent = IGCodingAgent()
    result = agent.code_section(section_text, args.label)

    report = render_report(result)
    print("\n" + report)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = args.out_prefix or args.label.replace(" ", "_")
    json_path = RESULTS_DIR / f"ig_coding_{prefix}.json"
    md_path = RESULTS_DIR / f"ig_coding_{prefix}.md"

    json_path.write_text(json.dumps(result, indent=2))
    md_path.write_text(report)

    logger.info("Wrote %s and %s", json_path, md_path)


if __name__ == "__main__":
    main()
