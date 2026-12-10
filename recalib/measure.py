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


def reconstruct_actions(hand):
    """Walk a hand's actions and enrich each with pre-action pot, the chips
    newly committed, and whether the action increased the street wager.

    Engine-style events record the pot AFTER chips moved and raise amounts as
    street totals (raise-to), so raw amount/pot ratios are meaningless. The
    correct values are reconstructed by accumulating: blinds and calls commit
    their recorded amount; raises commit amount minus what the player already
    had in on that street. Assumes raise amounts are street totals (engine
    semantics); exports with incremental raise amounts will produce negative
    chips_in values, which are clamped and effectively skipped in sizing
    measurements.

    Pot offset: if the export omits blind postings, pure reconstruction
    undercounts the pot. When the events carry reliable pot snapshots
    (post-action, engine style), the implied initial pot is recovered from
    the first non-blind actions — recorded_pot minus reconstructed post-pot —
    and applied as a constant offset. If the snapshots are inconsistent the
    offset stays zero and reconstruction stands on its own.

    is_aggression: true only when the player's new street contribution exceeds
    the highest street contribution before the action. An all-in that merely
    matches (or falls short of) the existing wager is a call, not a bet, and
    must not count as aggression."""
    # pass 1: contributions and uncorrected running pot
    rows = []
    invested = defaultdict(int)
    pot = 0
    cur_street = None
    street_max = 0
    for a in hand["actions"]:
        street = a.get("street") or "unknown"
        if street != cur_street:
            invested = defaultdict(int)
            street_max = 0
            cur_street = street
        act = a.get("action")
        amt = a.get("amount") or 0
        bot = a.get("bot")
        pre_pot = pot
        chips = 0
        if act in ("small_blind", "big_blind", "call"):
            chips = amt
            new_total = invested.get(bot, 0) + chips
        elif act in ("raise", "all_in"):
            chips = max(0, amt - invested.get(bot, 0))
            new_total = amt
        else:
            new_total = invested.get(bot, 0)
        is_agg = act in ("raise", "all_in", "big_blind") and new_total > street_max
        if bot:
            invested[bot] += chips
        street_max = max(street_max, new_total)
        pot += chips
        rows.append({
            "rec": dict(a), "pre_pot_raw": pre_pot, "chips_in": chips,
            "post_pot_raw": pot, "is_aggression": is_agg,
        })
    # pass 2: infer initial-pot offset from non-blind pot snapshots.
    # The offset only ever ADDS missing chips (unrecorded forced postings);
    # a negative consensus means the snapshots are pre-action rather than
    # post-action, in which case reconstruction already has the right pots
    # and no correction applies. When both blind postings are recorded the
    # initial pot is fully accounted for and inference is skipped entirely.
    blinds_recorded = sum(1 for r in rows if r["rec"].get("action") in ("small_blind", "big_blind"))
    offset = 0
    if blinds_recorded < 2:
        offsets = []
        for r in rows:
            a = r["rec"]
            if a.get("action") in ("small_blind", "big_blind"):
                continue
            snap = a.get("pot") or 0
            if snap > 0:
                offsets.append(snap - r["post_pot_raw"])
            if len(offsets) >= 5:
                break
        if offsets and all(o == offsets[0] for o in offsets) and offsets[0] > 0:
            offset = offsets[0]
    # pass 3: emit with corrected pots
    out = []
    for r in rows:
        rec = r["rec"]
        rec["pre_pot"] = r["pre_pot_raw"] + offset
        rec["chips_in"] = r["chips_in"]
        rec["is_aggression"] = r["is_aggression"]
        out.append(rec)
    return out


def is_big_bet(chips_in, pre_pot):
    return chips_in >= BIGBET_MIN or (pre_pot > 0 and chips_in >= BIGBET_POT_FRAC * pre_pot)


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
        for a in reconstruct_actions(h):
            if a["action"] not in ("raise", "all_in"):
                continue
            if a["street"] in ("preflop", "unknown"):
                continue
            if not a.get("is_aggression"):
                continue  # all-in calls are calls, not bets
            if is_big_bet(a["chips_in"], a["pre_pot"]) and a["bot"]:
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
    """Opening-bet/pot ratio distribution per street. Only the first bet of
    each street is measured: raise sizing over a prior bet has no single
    conventional meaning, while opening sizes are directly comparable."""
    out = defaultdict(list)
    for h in hands:
        bet_this_street = set()
        for a in reconstruct_actions(h):
            st_ = a["street"]
            if a["action"] in ("raise", "all_in") and st_ not in ("preflop", "unknown") and a.get("is_aggression"):
                if st_ not in bet_this_street:
                    pre = a["pre_pot"]
                    chips = a["chips_in"]
                    if pre > 0 and 0 < chips < 5 * pre:
                        out[st_].append(chips / pre)
                bet_this_street.add(st_)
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
    """How often do players fold when facing a big bet postflop? Directly
    calibrates bluff frequencies.

    Tracks a pending-response set: every active player other than the bettor
    owes a response; each fold counts as a fold, each call or reraise as a
    continuation. A reraise starts a new pending set for everyone else. Only
    bets passing the size threshold count — small-bet folds do not inform
    big-bluff calibration."""
    folds = cont = 0
    for h in hands:
        active = set(h["players"]) | {a["bot"] for a in h["actions"] if a.get("bot")}
        active.discard(None)
        pending = set()
        cur_street = None
        for a in reconstruct_actions(h):
            bot, act = a.get("bot"), a["action"]
            if not bot or act in ("small_blind",):
                continue
            if a["street"] != cur_street:
                pending = set()
                cur_street = a["street"]
            postflop = cur_street not in ("preflop", "unknown")
            if act == "big_blind":
                continue
            if bot in pending:
                if act == "fold":
                    folds += 1
                elif act in ("call", "raise", "all_in"):
                    cont += 1
                pending.discard(bot)
            if act == "fold":
                active.discard(bot)
            elif act in ("raise", "all_in") and postflop and a.get("is_aggression"):
                # a genuinely big reraise is a new decision for everyone still
                # active, including players who already responded
                if is_big_bet(a["chips_in"], a["pre_pot"]):
                    pending = set(active) - {bot}
                # a short reraise never reduces the price: players who have not
                # responded still face at least the original qualifying wager,
                # so their fold is still a fold to big-bet pressure. They stay
                # pending; already-responded players are not re-added.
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
