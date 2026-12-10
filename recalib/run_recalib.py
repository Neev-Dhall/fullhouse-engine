#!/usr/bin/env python3
"""Day-1 recalibration entry point.

Usage:
    python recalib/run_recalib.py <histories_dir> [--bot bots/fullhouse_bot/bot.py] [--out report.md]

Reads every hand-history JSON under <histories_dir>, measures actual opponent
pool behavior, compares it against the shipped bot's hardcoded assumptions,
and writes a calibration report with recommended patch values.

Then validate before patching: apply any constant change to a copy of the bot,
run the arena harness (arena/run_arena.py) plus a paired bench, and only ship
changes that validate positive — the same discipline used all along.
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from recalib.ingest import ingest_dir
from recalib.measure import measure_all
from recalib.report import build_report, read_bot_constants


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("histories_dir")
    ap.add_argument("--bot", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "bots", "fullhouse_bot", "bot.py"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    hands, report = ingest_dir(args.histories_dir)
    recognized = sum(1 for _p, n, how in report if n)
    print("ingested %d hands from %d/%d files" % (len(hands), recognized, len(report)))
    for path, n, how in report:
        if not n:
            print("  skipped %s (%s)" % (path, how))
    if len(hands) < 200:
        print("WARNING: fewer than 200 hands — measurements will be noisy")

    meas = measure_all(hands)
    consts = read_bot_constants(args.bot)
    text, rows = build_report(meas, consts)

    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
        print("report written to %s" % args.out)
    else:
        print()
        print(text)

    n_bad = sum(1 for r in rows if r[3] != "ok")
    print()
    if n_bad:
        print("%d calibration drift(s) detected — see report. Do NOT patch blind:" % n_bad)
        print("apply to a copy, validate with arena/run_arena.py + paired bench first.")
    else:
        print("no calibration drift beyond tolerance — bot assumptions match the pool.")


if __name__ == "__main__":
    main()
