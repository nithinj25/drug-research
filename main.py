"""
CLI entry point for the drug repurposing pipeline.

Runs the same 2-phase pipeline the API serves at POST /discover, without
needing a web server:

    Phase 1  DrugProfiler (ChEMBL) -> IndicationDiscovery (Open Targets)
                                   -> ABC discovery (DRKG)  -> merged candidates
    Phase 2  10-stage evaluation per candidate -> tier + composite score

Usage (from agent_only/):
    python main.py sildenafil
    python main.py metformin --population elderly
    python main.py aspirin --json results.json

Requires a populated .env and `pip install -r requirements.txt`. The pipeline
makes live calls to ChEMBL, Open Targets, PubMed and ClinicalTrials.gov, so a
cold run takes a few minutes; results are cached afterwards.
"""

import argparse
import json
import logging
import sys


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Discover and evaluate repurposing candidates for a drug."
    )
    parser.add_argument("drug", help="drug name, e.g. sildenafil")
    parser.add_argument("--population", default="general_adult",
                        help="target population (default: general_adult)")
    parser.add_argument("--json", metavar="PATH",
                        help="write the full result dict to this file")
    parser.add_argument("--quiet", action="store_true",
                        help="suppress per-stage progress logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(levelname)s  %(message)s",
    )

    # Imported here so --help works even when heavy deps are missing.
    from agents.master_agent import MasterAgent
    from utils.http_client import get_http_stats, log_http_stats

    agent = MasterAgent()
    result = agent.discover_and_evaluate(
        args.drug, options={"population": args.population}
    )

    # Per-API call counts: what the API-budget claim is measured from, and how
    # you tell a cache-warm run from a cold one.
    log_http_stats()
    result["http_stats"] = get_http_stats()

    # Every agent falls back to a lexicon when its LLM call fails, so a dead
    # provider produces a full, plausible-looking result set and no complaint.
    # Run 20260818-aspirin-sildenafil is what that looks like: 35 scored
    # candidates, 373 failed LLM calls, nothing in the output saying so.
    from utils.llm_client import llm_health
    health = llm_health()
    result["llm_health"] = health
    if health["failed"]:
        print(f"\nWARNING: {health['failed']} of {health['calls']} LLM calls failed; "
              f"those steps used lexicon/regex fallbacks.", file=sys.stderr)
        for message, count in health["errors"].items():
            print(f"  {count}x {message}", file=sys.stderr)

    if result.get("error"):
        print(f"\nFAILED: {result['error']}", file=sys.stderr)
        return 1

    candidates = result.get("candidates", [])
    print(f"\n{'=' * 78}")
    print(f"{args.drug.upper()} — {len(candidates)} candidate(s) evaluated")
    print(f"{'=' * 78}")

    if not candidates:
        print("  No candidates produced.")

    for c in candidates:
        score = c.get("composite_score")
        score_text = f"{score:.3f}" if isinstance(score, (int, float)) else "n/a"
        print(f"\n  {c.get('indication', '?')}")
        print(f"    tier   : {c.get('tier', '?')}")
        print(f"    score  : {score_text}")
        print(f"    source : {c.get('source', 'opentargets')}")
        if c.get("exit_reason"):
            print(f"    exited : {c['exit_reason']}")
        ml = c.get("ml_scores") or {}
        if ml and not ml.get("error"):
            print(f"    ml     : kg={ml.get('kg_score')} meta={ml.get('meta_score')} "
                  f"models={ml.get('models_used', 0)} "
                  f"affects_score={ml.get('affects_composite', False)}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, default=str)
        print(f"\nFull result written to {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
