#!/usr/bin/env python3
"""
run_forensics.py
================
Command-line entry point for the Digital Forensics Agent.

Usage
-----
    # Analyse specific files
    python run_forensics.py --logs auth.log access.log --output ./evidence_out

    # Analyse all *.log files in sample_logs/
    python run_forensics.py --logs sample_logs/ --output ./evidence_out

    # Verify integrity after the fact
    python run_forensics.py --logs auth.log --output ./evidence_out --verify
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running from the repo root without installing the package
sys.path.insert(0, str(Path(__file__).parent))

from forensics.forensic_agent import ForensicAgent


def _collect_logs(targets: list[str]) -> list[Path]:
    """Expand directories to *.log files; keep plain file paths as-is."""
    collected: list[Path] = []
    for t in targets:
        p = Path(t).resolve()
        if p.is_dir():
            collected.extend(sorted(p.glob("*.log")))
        elif p.is_file():
            collected.append(p)
        else:
            print(f"[WARN] Path not found, skipping: {t}", file=sys.stderr)
    return collected


def _print_summary(evidence_path: Path) -> None:
    """Pretty-print key stats from evidence.json."""
    with evidence_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    print("\n" + "=" * 60)
    print("  FORENSIC ANALYSIS SUMMARY")
    print("=" * 60)
    print(f"  Case ID       : {data['case_id']}")
    print(f"  Completed at  : {data['created_at_utc']}")
    print(f"  Analyst host  : {data['analyst_host']}  ({data['analyst_user']})")
    print(f"  Files analysed: {len(data['files_analysed'])}")
    print(f"  Total events  : {data['total_events']}")
    print(f"    CRITICAL    : {data['critical_count']}")
    print(f"    HIGH        : {data['high_count']}")
    print(f"    MEDIUM      : {data['medium_count']}")
    print(f"    LOW         : {data['low_count']}")
    print("=" * 60 + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Digital Forensics Agent — log analysis and evidence preservation"
    )
    parser.add_argument(
        "--logs",
        nargs="+",
        required=True,
        metavar="PATH",
        help="Log file(s) or directory containing *.log files",
    )
    parser.add_argument(
        "--output",
        default="evidence",
        metavar="DIR",
        help="Output directory for evidence artefacts (default: ./evidence)",
    )
    parser.add_argument(
        "--case-id",
        default=None,
        metavar="ID",
        help="Optional case identifier (auto-generated if omitted)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Re-hash files and verify integrity against acquisition hashes",
    )

    args = parser.parse_args()

    log_files = _collect_logs(args.logs)
    if not log_files:
        print("[ERROR] No log files found.", file=sys.stderr)
        return 1

    print(f"\n[*] Digital Forensics Agent starting …")
    print(f"[*] Log files : {[str(f) for f in log_files]}")
    print(f"[*] Output dir: {args.output}\n")

    agent = ForensicAgent(
        log_files=log_files,
        output_dir=args.output,
        case_id=args.case_id,
    )

    paths = agent.run()

    if args.verify:
        print("\n[*] Verifying file integrity …")
        results = agent.verify_integrity()
        all_passed = all(results.values())
        status = "ALL PASSED ✓" if all_passed else "INTEGRITY VIOLATIONS DETECTED ✗"
        print(f"    → {status}")
        if not all_passed:
            return 2

    _print_summary(paths["evidence"])
    print(f"[*] Artefacts written to: {args.output}/")
    print(f"    evidence.json  → {paths['evidence']}")
    print(f"    hashes.json    → {paths['hashes']}")
    print(f"    timeline.json  → {paths['timeline']}")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
