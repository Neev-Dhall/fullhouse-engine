"""Testing arena: run a fixed table of archetype bots across seeded matches.

Every match seats the same bots (plus one rotating reference-bot seat), so all
bots play identical games -- per-bot comparisons within a run are perfectly paired.

Usage (from the repo root):

    python arena/run_arena.py --seeds 100 --start 9000 --out arena_results.json

The table: your bot (bots/fullhouse_bot) + the three arena archetypes
(hand-reader, aggressor, defensive rock) + two rotating reference bots.
Use --hero to test a different version of your bot, --pool to add external
bot directories to the rotation (e.g. downloaded competition bots).
"""
import sys, os, json, argparse, statistics as st
from multiprocessing import Pool as MP

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from sandbox.match import run_match

ARENA_BOTS = os.path.join(REPO, "arena", "bots")
REPO_BOTS = os.path.join(REPO, "bots")
REFERENCE_ROTATION = ["shark", "aggressor", "mathematician", "ref_bot_2"]


def table(seed, hero_path, extra_pool):
    bots = [
        ("HERO", hero_path),
        ("reader", os.path.join(ARENA_BOTS, "reader")),
        ("aggro", os.path.join(ARENA_BOTS, "aggro")),
        ("rock", os.path.join(ARENA_BOTS, "rock")),
    ]
    rotation = [(name, os.path.join(REPO_BOTS, name)) for name in REFERENCE_ROTATION]
    if extra_pool:
        reserved = {n for n, _ in rotation} | {"HERO", "reader", "aggro", "rock"}
        for entry in sorted(os.listdir(extra_pool)):
            p = os.path.join(extra_pool, entry)
            valid = (os.path.isdir(p) and os.path.isfile(os.path.join(p, "bot.py"))) or \
                    (os.path.isfile(p) and entry.endswith((".py", ".zip")))
            if not valid:
                continue
            # stable, source-qualified ID: the same pool bot keeps the same seat
            # name across all matches whether or not its namesake plays too
            name = entry
            while name in reserved:
                name = name + "_pool"
            reserved.add(name)
            rotation.append((name, p))
    for i in range(2):
        name, path = rotation[(seed * 2 + i) % len(rotation)]
        taken = dict(bots)
        while name in taken:
            name = name + "_x"
        bots.append((name, path))
    k = seed % len(bots)
    bots = bots[k:] + bots[:k]
    return dict(bots)


def one(args):
    seed, hero_path, hands, extra_pool = args
    r = run_match("arena_%d" % seed, table(seed, hero_path, extra_pool), n_hands=hands, seed=seed)
    errs = {b: len(e) for b, e in r["bot_errors"].items()}
    return seed, r["chip_delta"], errs, r["n_hands"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=60)
    ap.add_argument("--start", type=int, default=9000)
    ap.add_argument("--hands", type=int, default=400)
    ap.add_argument("--hero", default=os.path.join(REPO_BOTS, "fullhouse_bot"))
    ap.add_argument("--pool", default=None, help="directory of extra bot folders for the rotation seats")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    hero_path = os.path.expanduser(a.hero)
    extra_pool = os.path.expanduser(a.pool) if a.pool else None
    jobs = [(s, hero_path, a.hands, extra_pool) for s in range(a.start, a.start + a.seeds)]
    res = {}
    with MP(a.procs) as p:
        for seed, delta, errs, nh in p.imap_unordered(one, jobs, chunksize=1):
            res[seed] = {"delta": delta, "errs": errs, "n_hands": nh}
            print(".", end="", flush=True)
    print()
    if a.out:
        json.dump({str(s): v for s, v in res.items()}, open(os.path.expanduser(a.out), "w"))

    fixed = ["HERO", "reader", "aggro", "rock"]
    print("%-12s %11s %8s %9s %8s" % ("bot", "mean/match", "busts", "1st-place", "errors"))
    for name in fixed:
        ds = [v["delta"].get(name, 0) for v in res.values()]
        busts = sum(1 for v in res.values() if v["delta"].get(name, 0) <= -9999)
        firsts = sum(1 for v in res.values() if v["delta"].get(name, 0) == max(v["delta"].values()))
        errs = sum(v["errs"].get(name, 0) for v in res.values())
        print("%-12s %+11.0f %4d/%-3d %5d/%-3d %8d" % (name, st.mean(ds), busts, len(ds), firsts, len(ds), errs))
    rot = {}
    for v in res.values():
        for b, d in v["delta"].items():
            if b not in fixed:
                rot.setdefault(b, []).append(d)
    for b, ds in sorted(rot.items()):
        print("%-12s %+11.0f (n=%d)" % (b, st.mean(ds), len(ds)))


if __name__ == "__main__":
    main()
