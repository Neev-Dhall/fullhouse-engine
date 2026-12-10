#!/usr/bin/env python3
"""Paired A/B benchmark: compare hero bot variants on identical deals.

Every variant plays every seed in the same rotating-seat lineup against the
same opponent pool, so per-seed differences cancel field strength and position
luck — the comparison noise floor is far below independent-match noise. This
is the validation harness used for every shipped iteration of the bot.

Usage:
    python recalib/paired_bench.py /path/to/botA_dir /path/to/botB_dir \
        --pool /path/to/opponent_pool --seeds 200 --start 20000 --out result.json

The pool directory holds one subdirectory per opponent bot (each with bot.py).
Lineups: HERO + the strongest anchor opponent + 4 sampled others; seats rotate
by seed. With fewer than 5 pool bots, all are seated every time.

Interpretation discipline (hard-won):
  - compare paired per-seed HERO differences, not raw means
  - trust sign balance and trimmed means over the raw t-stat: outcomes are
    heavy-tailed (one bust swings thousands of chips)
  - never ship a positive result from tuning seeds without re-validating on
    fresh seeds — Monte-Carlo time budgets make even same-seed matches noisy
"""

import argparse
import json
import os
import random
import statistics as st
import sys
from multiprocessing import Pool as MP

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sandbox.match import run_match


def lineup(seed, hero_path, pool_dir, names, anchor):
    others = [o for o in names if o != anchor]
    k = min(4, len(others))
    opp = random.Random(seed * 7 + 3).sample(others, k) if k else []
    bots = [("HERO", hero_path)]
    if anchor:
        bots.append((anchor, os.path.join(pool_dir, anchor)))
    bots += [(o, os.path.join(pool_dir, o)) for o in opp]
    filler = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bots", "shark")
    while len(bots) < 6:
        bots.append(("shark_fill%d" % len(bots), filler))
    rot = seed % len(bots)
    bots = bots[rot:] + bots[:rot]
    return dict(bots)


def one(args):
    tag, hero_path, seed, hands, pool_dir, names, anchor = args
    # same match id for every variant of a seed: the shipped bot seeds its
    # decision randomness from hand ids (derived from the match id), so
    # variant-dependent ids would give each variant different random draws
    # even at identical decision states, weakening the pairing. Working dirs
    # are unique per process regardless (tempfile.mkdtemp).
    r = run_match("b_%d" % seed, lineup(seed, hero_path, pool_dir, names, anchor),
                  n_hands=hands, seed=seed)
    errs = {b: len(e) for b, e in r["bot_errors"].items()}
    return tag, seed, r["chip_delta"], errs, r["n_hands"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("heroes", nargs="+", help="hero bot directories (first is the baseline)")
    ap.add_argument("--pool", required=True, help="directory of opponent bot subdirectories")
    ap.add_argument("--anchor", default=None, help="pool bot seated in every lineup (strongest opponent)")
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--start", type=int, default=20000)
    ap.add_argument("--hands", type=int, default=400)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    names = sorted(d for d in os.listdir(args.pool)
                   if os.path.isfile(os.path.join(args.pool, d, "bot.py")))
    if not names:
        print("no opponent bots found under %s" % args.pool)
        sys.exit(1)
    anchor = args.anchor or (names[0] if names else None)
    print("pool: %s | anchor: %s" % (", ".join(names), anchor))

    work = []
    for hero in args.heroes:
        tag = os.path.basename(os.path.normpath(hero))
        for seed in range(args.start, args.start + args.seeds):
            work.append((tag, hero, seed, args.hands, args.pool, names, anchor))

    results = {}
    with MP(args.procs) as pool:
        for i, (tag, seed, delta, errs, nh) in enumerate(pool.imap_unordered(one, work)):
            results.setdefault(tag, {})[str(seed)] = {
                "HERO": delta.get("HERO", 0), "errs": errs, "n_hands": nh,
                "delta": delta,
            }
            if (i + 1) % 20 == 0:
                print(".", end="", flush=True)
    print()

    base = os.path.basename(os.path.normpath(args.heroes[0]))
    for tag in sorted(results):
        rows = results[tag]
        hd = [v["HERO"] for v in rows.values()]
        busts = sum(1 for v in rows.values() if v["HERO"] <= -9999)
        err_total = sum(sum(v["errs"].values()) for v in rows.values())
        print("%-16s mean %+6.0f ± %4.0f  bust %d/%d  errors %d" % (
            tag, st.mean(hd), st.stdev(hd) / max(1, len(hd)) ** .5, busts, len(hd), err_total))
    print()
    for tag in sorted(results):
        if tag == base:
            continue
        seeds = sorted(set(results[tag]) & set(results[base]))
        diffs = [results[tag][s]["HERO"] - results[base][s]["HERO"] for s in seeds]
        n = len(diffs)
        if n < 10:
            continue
        m = st.mean(diffs)
        se = st.stdev(diffs) / n ** .5
        pos = sum(1 for x in diffs if x > 0)
        neg = sum(1 for x in diffs if x < 0)
        trim = st.mean(sorted(diffs)[int(n * 0.1):int(n * 0.9)])
        print("%-16s vs %s: %+6.0f ± %4.0f (t=%+.2f) sign %d/%d | trimmed %+5.0f" % (
            tag, base, m, se, m / se if se else 0, pos, neg, trim))

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f)
        print("saved to %s" % args.out)


if __name__ == "__main__":
    main()
