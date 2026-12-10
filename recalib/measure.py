"""Measure opponent-pool behavior from normalized hand data.

Every measurement exists to answer one question: does the shipped bot's
hardcoded assumption about the pool match reality? Each function returns
plain-data results that report.py renders and compares.
"""

from collections import defaultdict

try:
    import eval7
    HAVE_EVAL7 = True
except ImportError:
    HAVE_EVAL7 = False

RANKS = "23456789TJQKA"
BIGBET_POT_FRAC = 0.6   # a raise/bet is "big" at this fraction of the pot
BIGBET_MIN = 400        # or this absolute amount, whichever smaller triggers


def beta_shrink(k, n, prior_mean, strength):
    return (k + prior_mean * strength) / (n + strength) if n else prior_mean


def action_frequencies(hands):
    """Per-bot aggression / raise frequency / fold-to-bet, same definitions
    as the bot's opponent_profiles read."""
    stats = defaultdict(lambda: {"raise": 0, "call": 0, "check": 0, "fold": 0,
                                 "n": 0, "ftb_fold": 0, "ftb_cont": 0})
    for h in hands:
        facing = False
        for a in h["actions"]:
            act, bot = a["action"], a["bot"]
            if not bot:
                continue
            if act in ("small_blind",):
                continue
            if act == "big_blind":
                facing = True
                continue
            s = stats[bot]
            if act in ("raise", "all_in"):
                s["raise"] += 1
                s["n"] += 1
                if facing:
                    s["ftb_cont"] += 1
                facing = True
            elif act == "call":
                s["call"] += 1
                s["n"] += 1
                if facing:
                    s["ftb_cont"] += 1
            elif act == "check":
                s["check"] += 1
                s["n"] += 1
            elif act == "fold":
                s["fold"] += 1
                s["n"] += 1
                if facing:
                    s["ftb_fold"] += 1
    rows = []
    for bot, s in sorted(stats.items()):
        voluntary = s["raise"] + s["call"] + s["check"]
        agg = s["raise"] / voluntary if voluntary else 0.0
        rf = s["raise"] / s["n"] if s["n"] else 0.0
        opps = s["ftb_fold"] + s["ftb_cont"]
        ftb = s["ftb_fold"] / opps if opps else 0.0
        rows.append({"bot": bot, "aggression": agg, "raise_freq": rf,
                     "ftb": ftb, "n": s["n"], "ftb_opps": opps})
    return rows


def pool_means(rows, min_n=500):
    rows = [r for r in rows if r["n"] >= min_n]
    if not rows:
        return None
    return {
        "aggression": sum(r["aggression"] for r in rows) / len(rows),
        "raise_freq": sum(r["raise_freq"] for r in rows) / len(rows),
        "ftb": sum(r["ftb"] for r in rows) / len(rows),
        "bots": len(rows),
    }


def archetype_distribution(rows):
    """Classify each bot with the same thresholds the hero uses."""
    counts = {"maniac": 0, "station": 0, "nit": 0, "balanced": 0}
    for r in rows:
        if r["raise_freq"] > 0.33:
            counts["maniac"] += 1
        elif r["raise_freq"] < 0.10:
            counts["station"] += 1
        elif r["aggression"] < 0.12:
            counts["nit"] += 1
        else:
            counts["balanced"] += 1
    return counts


def is_scary_board(board):
    """Four-flush or four-straight showing — same definition the bot uses."""
    if len(board) < 4:
        return False
    suits = defaultdict(int)
    ranks = set()
    for c in board:
        suits[c[1]] += 1
        ranks.add(RANKS.index(c[0]) + 2)
    if max(suits.values()) >= 4:
        return True
    if 14 in ranks:
        ranks = ranks | {1}
    for lo in range(1, 11):
        if len(set(range(lo, lo + 5)) & ranks) >= 4:
            return True
    return False


def _eval_rank(cards):
    if not HAVE_EVAL7:
        return None
    try:
        return eval7.evaluate([eval7.Card(c) for c in cards])
    except Exception:
        return None


def bigbet_composition(hands):
    """At showdown, what did big bettors actually hold?
    Buckets: strong (two pair or better), thin (one pair), weak (ace high or
    worse = bluff-ish). Requires hole cards — only revealed/showdown hands
    contribute, so results skew toward bets that got called: showdown-only
    sampling overstates strong hands and understates bluffs/thin value. If
    the export includes all hole cards (not just showdown reveals), ingest
    uses them and this bias mostly disappears."""
    if not HAVE_EVAL7:
        return {"error": "eval7 not available"}
    comp = {"strong": 0, "thin": 0, "weak": 0}
    comp_scary = {"strong": 0, "thin": 0, "weak": 0}
    total_bets = 0
    for h in hands:
        if not h["showdown"]:
            continue
        board = h["board"]
        if len(board) < 5:
            continue
        scary = is_scary_board(board)
        # find bots that made a big bet/raise postflop and showed down
        bettors = set()
        for a in h["actions"]:
            if a["action"] not in ("raise", "all_in"):
                continue
            if a["street"] in ("preflop", "unknown"):
                continue
            pot = a["pot"] or 0
            amt = a["amount"] or 0
            big = (pot and amt >= BIGBET_POT_FRAC * pot) or amt >= BIGBET_MIN
            if big and a["bot"]:
                bettors.add(a["bot"])
        for bot in bettors:
            holes = h["holes"].get(bot)
            if not holes or len(holes) != 2:
                continue
            rank = _eval_rank(holes + board)
            if rank is None:
                continue
            cls = eval7.handtype(rank) if hasattr(eval7, "handtype") else None
            # eval7 rank: higher is better; use the type string when available
            total_bets += 1
            if cls:
                strong = cls in ("Straight Flush", "Quads", "Full House",
                                 "Flush", "Straight", "Trips", "Two Pair")
                thin = cls == "Pair"
            else:
                strong = rank > 4000
                thin = 2000 < rank <= 4000
            bucket = "strong" if strong else ("thin" if thin else "weak")
            comp[bucket] += 1
            if scary:
                comp_scary[bucket] += 1
    n = sum(comp.values())
    ns = sum(comp_scary.values())
    return {
        "overall": {k: (v / n if n else 0) for k, v in comp.items()},
        "scary": {k: (v / ns if ns else 0) for k, v in comp_scary.items()},
        "n": n, "n_scary": ns,
    }


def sizing_by_street(hands):
    """Bet/pot ratio distribution per street. Needs pot-before-action data;
    skipped gracefully where the source format lacks it."""
    out = defaultdict(list)
    for h in hands:
        for a in h["actions"]:
            if a["action"] not in ("raise",):
                continue
            if a["street"] in ("preflop", "unknown"):
                continue
            pot, amt = a["pot"] or 0, a["amount"] or 0
            if pot > 0 and 0 < amt < 5 * pot:
                out[a["street"]].append(amt / pot)
    res = {}
    for street, v in out.items():
        if len(v) >= 20:
            v2 = sorted(v)
            res[street] = {
                "mean": sum(v) / len(v),
                "median": v2[len(v2) // 2],
                "n": len(v),
            }
    return res


def fold_to_bigbet(hands):
    """How often do players fold when facing a big bet? Directly calibrates
    bluff frequencies."""
    folds = cont = 0
    for h in hands:
        facing_big = False
        for a in h["actions"]:
            act = a["action"]
            if act in ("raise", "all_in"):
                pot, amt = a["pot"] or 0, a["amount"] or 0
                if (pot and amt >= BIGBET_POT_FRAC * pot) or amt >= BIGBET_MIN:
                    facing_big = True
                else:
                    facing_big = True  # any raise still pressures
            elif act == "fold" and facing_big:
                folds += 1
                facing_big = False
            elif act in ("call",) and facing_big:
                cont += 1
                facing_big = False
    n = folds + cont
    return {"ftb_bigbet": folds / n if n else 0, "n": n}


def measure_all(hands):
    rows = action_frequencies(hands)
    return {
        "n_hands": len(hands),
        "per_bot": rows,
        "pool": pool_means(rows),
        "archetypes": archetype_distribution(rows),
        "bigbet_composition": bigbet_composition(hands),
        "sizing": sizing_by_street(hands),
        "fold_to_bigbet": fold_to_bigbet(hands),
    }
