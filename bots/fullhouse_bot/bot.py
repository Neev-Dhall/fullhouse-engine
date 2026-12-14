"""VTRAP variant — trap-heavy: slowplays strong hands to induce.

Position-aware NLHE bot: range-based equity, opponent archetypes, and
commitment-disciplined pot management.

Design notes
------------
Scoring is cumulative chip delta over a multi-hundred-hand match with carries-over
stacks and elimination at zero. Two structural consequences shape the strategy:

1. Survival has value beyond the chips at risk: busting forfeits every future
   profitable hand, so large commitments demand equity well above break-even
   pot odds unless the hand is genuinely strong. The commitment gate scales the
   required equity margin with the fraction of the effective stack at risk and
   relaxes it for nutted hands (sets or better, strong draws).

2. Most pots stay small. The steady profit engine is small-ball: cheap preflop
   steals, small continuation bets against opponents who fold too much, and
   thicker value sizing against opponents who call too much. Marginal made hands
   (one pair, weak two pair) are pot-controlled and folded to serious pressure.

Opponent behavior is tracked from the cross-hand action log with Beta shrinkage,
so exploitation kicks in only once a read is statistically meaningful.
"""

import time
from random import Random

import eval7

BOT_NAME = "Fullhouse Bot"

SMALL_BLIND = 50
BIG_BLIND = 100
TIME_BUDGET = 1.0

RANKS = "23456789TJQKA"
SUITS = "cdhs"
DECK = tuple(r + s for r in RANKS for s in SUITS)
CARDS = {name: eval7.Card(name) for name in DECK}
FULL_DECK = list(CARDS.values())
RANK_VAL = {r: i + 2 for i, r in enumerate(RANKS)}

_now = time.perf_counter

# Monte-Carlo iteration caps (eval7's C path is fast; multiway is a Python loop)
MC_HU = 2500
MC_MULTI = 700
MC_MULTI_MIN = 150

# Commitment-gate knobs: committing more than COMMIT_FRAC of the effective stack
# in one decision requires equity above break-even plus a margin that grows to
# SAFETY_AT_STACK at STACKOFF_FRAC.
COMMIT_FRAC = 0.30
STACKOFF_FRAC = 0.55
SAFETY_AT_COMMIT = 0.08
SAFETY_AT_STACK = 0.20

# One-pair policy
ONEPAIR_VAL_SIZE = 0.33      # thin value bet size (pot fraction)
ONEPAIR_CALL_REQ = 0.26      # max pot-odds price to continue with bare one pair
ONEPAIR_BIGBET_FRAC = 0.5    # facing a bet larger than this pot fraction => fold
ONEPAIR_COMMIT_CAP = 0.18    # never commit more than this fraction of eff stack

# Value/bluff tuning
VALUE_TH = 0.60
RAISE_TH = 0.74
CBET_SIZE = 0.42
BLUFF_FREQ_HU = 0.60
BLUFF_FREQ_MW = 0.22
RIVER_BLUFF_MAX_EQ = 0.40
RIVER_BLUFF_CAP = 0.15
THIN_RIVER_SIZE = 0.40

PREFLOP_EQ = {
    'AA': 0.8524, 'KK': 0.8241, 'QQ': 0.7957, 'JJ': 0.7725, 'TT': 0.7471, '99': 0.7212,
    '88': 0.6915, 'AKs': 0.6759, 'AQs': 0.6672, '77': 0.6572, 'AJs': 0.6501, 'AKo': 0.6501,
    'ATs': 0.6458, 'AQo': 0.6435, 'AJo': 0.6380, 'KQs': 0.6372, '66': 0.6327, 'A9s': 0.6316,
    'ATo': 0.6259, 'KJs': 0.6194, 'KTs': 0.6183, 'A8s': 0.6135, 'KQo': 0.6097, 'A9o': 0.6092,
    'A7s': 0.6077, 'QJs': 0.6066, 'KJo': 0.6056, 'K9s': 0.6042, '55': 0.5996, 'A5s': 0.5989,
    'A6s': 0.5986, 'A8o': 0.5961, 'QTs': 0.5940, 'KTo': 0.5902, 'A7o': 0.5873, 'A4s': 0.5872,
    'K8s': 0.5835, 'QJo': 0.5835, 'A3s': 0.5799, 'A6o': 0.5794, 'K9o': 0.5772, 'A2s': 0.5751,
    'A5o': 0.5738, 'QTo': 0.5738, 'A4o': 0.5709, 'Q9s': 0.5688, 'JTs': 0.5686, 'K7s': 0.5669,
    '44': 0.5654, 'K6s': 0.5636, 'A3o': 0.5604, 'Q8s': 0.5593, 'K8o': 0.5566, 'J9s': 0.5552,
    'Q9o': 0.5546, 'K5s': 0.5544, 'A2o': 0.5523, 'K7o': 0.5518, 'JTo': 0.5507, 'Q7s': 0.5469,
    'K4s': 0.5451, 'T9s': 0.5422, 'K3s': 0.5410, 'K6o': 0.5384, 'J8s': 0.5380, 'Q6s': 0.5378,
    '33': 0.5362, 'Q8o': 0.5348, 'J9o': 0.5321, 'K2s': 0.5314, 'K5o': 0.5307, 'T8s': 0.5271,
    'Q5s': 0.5265, 'K4o': 0.5245, 'J7s': 0.5213, 'T9o': 0.5169, 'J8o': 0.5166, 'Q7o': 0.5138,
    'Q6o': 0.5108, 'Q4s': 0.5103, 'K3o': 0.5101, 'K2o': 0.5074, 'T7s': 0.5073, '98s': 0.5065,
    'J6s': 0.5042, 'Q3s': 0.5030, '22': 0.5021, 'J7o': 0.4993, 'Q2s': 0.4992, 'Q5o': 0.4981,
    'T8o': 0.4979, 'J5s': 0.4952, 'Q4o': 0.4935, '97s': 0.4912, 'T6s': 0.4870, 'Q3o': 0.4855,
    'J3s': 0.4852, 'J4s': 0.4852, '98o': 0.4809, '87s': 0.4796, 'J6o': 0.4782, '96s': 0.4753,
    'J2s': 0.4739, 'T7o': 0.4736, 'T5s': 0.4690, 'Q2o': 0.4685, 'J5o': 0.4685, 'T4s': 0.4649,
    '97o': 0.4634, 'J4o': 0.4622, '86s': 0.4618, 'T6o': 0.4606, 'T3s': 0.4559, '95s': 0.4554,
    '85s': 0.4507, 'J3o': 0.4502, '76s': 0.4489, '87o': 0.4485, 'T2s': 0.4439, '96o': 0.4418,
    '75s': 0.4414, 'T5o': 0.4412, 'J2o': 0.4408, '94s': 0.4396, 'T4o': 0.4386, '93s': 0.4329,
    '86o': 0.4329, '65s': 0.4322, '92s': 0.4295, '95o': 0.4274, '84s': 0.4268, 'T3o': 0.4233,
    '85o': 0.4219, 'T2o': 0.4205, '76o': 0.4196, '54s': 0.4162, '74s': 0.4156, '94o': 0.4099,
    '64s': 0.4082, '83s': 0.4079, '75o': 0.4021, '65o': 0.4009, '93o': 0.4004, '82s': 0.3984,
    '73s': 0.3966, '63s': 0.3945, '53s': 0.3939, '84o': 0.3939, '43s': 0.3896, '92o': 0.3883,
    '74o': 0.3829, '54o': 0.3813, '72s': 0.3796, '64o': 0.3796, '52s': 0.3786, '62s': 0.3775,
    '42s': 0.3739, '83o': 0.3731, '73o': 0.3695, '82o': 0.3676, '63o': 0.3627, '32s': 0.3624,
    '53o': 0.3607, '43o': 0.3540, '72o': 0.3442, '52o': 0.3441, '62o': 0.3394, '42o': 0.3325,
    '32o': 0.3255,
}

# ---------------------------------------------------------------------------
# Villain range presets (PokerStove syntax). Tightest to widest.
# ---------------------------------------------------------------------------
RANGE_TIGHT = "77+,AJs+,KQs,AQo+"
RANGE_VALUE = "55+,A9s+,KTs+,QJs,JTs,T9s,AJo+,KQo"
RANGE_MED = "22+,A2s+,KTs+,QTs+,JTs,T9s,98s,ATo+,KQo"
RANGE_WIDE = "22+,A2s+,K5s+,Q7s+,J7s+,T7s+,97s+,86s+,75s+,65s,54s,A7o+,KTo+,QJo,JTo"
RANGE_VWIDE = ("22+,A2s+,K2s+,Q2s+,J2s+,T5s+,95s+,84s+,74s+,63s+,53s+,43s,"
               "A2o+,K5o+,Q7o+,J7o+,T7o+,97o+,87o,76o,65o")
RANGE_ANY2 = ("22+,A2s+,K2s+,Q2s+,J2s+,T2s+,92s+,82s+,72s+,62s+,52s+,42s+,32s,"
              "A2o+,K2o+,Q2o+,J2o+,T2o+,92o+,82o+,72o+,62o+,52o+,42o+,32o")

_range_cache = {}


def hr(spec):
    r = _range_cache.get(spec)
    if r is None:
        r = eval7.HandRange(spec)
        _range_cache[spec] = r
    return r


# ---------------------------------------------------------------------------
# Cards / made-hand categorization
# ---------------------------------------------------------------------------
HC_AIR, HC_WEAKPAIR, HC_TOPPAIR, HC_TWOPAIR, HC_TRIPS, HC_STRAIGHT, HC_FLUSH, HC_BOAT, HC_QUADS = range(9)

_TYPE_ORDER = {
    "High Card": 0, "Pair": 1, "Two Pair": 2, "Trips": 3, "Straight": 4,
    "Flush": 5, "Full House": 6, "Quads": 7, "Straight Flush": 8,
}


def _rv(c):
    return RANK_VAL[c[0]]


def made_category(hero, board):
    """Classify the made hand into HC_* buckets, distinguishing top pair from
    weaker pairs and strong vs weak two pair, using hole/board rank structure."""
    cards7 = [CARDS[c] for c in (*hero, *board)]
    score = eval7.evaluate(cards7)
    label = eval7.handtype(score)
    t = _TYPE_ORDER.get(label, 0)
    board_ranks = sorted((_rv(c) for c in board), reverse=True)
    hr1, hr2 = sorted((_rv(hero[0]), _rv(hero[1])), reverse=True)
    pocket = hero[0][0] == hero[1][0]
    board_rank_counts = {}
    for r in board_ranks:
        board_rank_counts[r] = board_rank_counts.get(r, 0) + 1
    top_board = board_ranks[0] if board_ranks else 0

    if t >= 8:
        return HC_QUADS, score
    if t == 7:
        return HC_QUADS, score
    if t == 6:
        return HC_BOAT, score
    if t == 5:
        return HC_FLUSH, score
    if t == 4:
        return HC_STRAIGHT, score
    if t == 3:
        # trips: pocket pair hitting the board (set) counts as stronger but same bucket
        return HC_TRIPS, score
    if t == 2:
        tpq = two_pair_quality(hero, board)
        if tpq <= 0.38:
            return HC_WEAKPAIR, score
        if tpq <= 0.55:
            return HC_TOPPAIR, score
        return HC_TWOPAIR, score
    if t == 1:
        if pocket:
            # overpair or underpair
            if hr1 > top_board:
                return HC_TOPPAIR, score
            return HC_WEAKPAIR, score
        # paired a board card: top pair if either hole pairs the top board card
        if top_board in (hr1, hr2):
            return HC_TOPPAIR, score
        return HC_WEAKPAIR, score
    return HC_AIR, score


def two_pair_quality(hero, board):
    """How real is this two pair? Both hole cards pairing the board is genuine
    strength; a two pair built mostly from the board (paired board, one or zero
    hole cards involved, or pocket pair under the board pair) plays like a
    marginal one-pair hand and is a classic way to get stacked."""
    board_ranks = sorted((_rv(c) for c in board), reverse=True)
    if not board_ranks:
        return 1.0
    counts = {}
    for r in board_ranks:
        counts[r] = counts.get(r, 0) + 1
    paired_ranks = {r for r, n in counts.items() if n >= 2}
    hr1, hr2 = sorted((_rv(hero[0]), _rv(hero[1])), reverse=True)
    pocket = hero[0][0] == hero[1][0]
    hits = [r for r in (hr1, hr2) if r in counts]
    top_board = board_ranks[0]
    if len(hits) >= 2:
        return 1.0 if top_board in hits else 0.8
    if pocket:
        return 0.55 if hr1 > top_board else 0.2
    if len(hits) == 1:
        return 0.5 if hits[0] == top_board else 0.35
    return 0.25


def is_top_two_pair(hero, board):
    """Two pair including the top board card with our high hole card."""
    board_ranks = sorted((_rv(c) for c in board), reverse=True)
    if not board_ranks:
        return False
    hr1, hr2 = sorted((_rv(hero[0]), _rv(hero[1])), reverse=True)
    if hero[0][0] == hero[1][0]:
        return True  # overpair+pair on board: treat as strong
    top = board_ranks[0]
    paired = [r for r in (hr1, hr2) if r in board_ranks]
    return top in paired and len(paired) >= 2


def board_danger(board):
    """(paired, flush_possible, straight_possible, dangerous)"""
    suits = {}
    ranks = sorted((_rv(c) for c in board))
    for c in board:
        suits[c[1]] = suits.get(c[1], 0) + 1
    paired = len(set(ranks)) < len(ranks)
    flushy = any(v >= 3 for v in suits.values())
    straighty = False
    uniq = sorted(set(ranks))
    for st in range(2, 11):
        cover = sum(1 for r in uniq if st <= r <= st + 4)
        if cover >= 3:
            straighty = True
            break
    dangerous = flushy or paired or straighty
    return paired, flushy, straighty, dangerous


def board_scary(board):
    """4-flush or 4-to-a-straight on board: one pair is near-worthless vs
    aggression, two pair marginal. Only meaningful on turn/river."""
    if len(board) < 4:
        return False
    suits = {}
    for c in board:
        suits[c[1]] = suits.get(c[1], 0) + 1
    if any(v >= 4 for v in suits.values()):
        return True
    ranks = sorted(set(_rv(c) for c in board))
    if 14 in ranks:
        ranks = [1] + ranks
    for lo in range(1, 11):
        if sum(1 for r in ranks if lo <= r <= lo + 4) >= 4:
            return True
    return False


def nutness(hero, board, category):
    """How nutted is this made hand really, in [0, 1]. A flush/straight/boat is
    only as strong as its rank within its category and the board texture allows."""
    if category >= HC_QUADS:
        return 1.0
    if len(board) < 3:
        return 1.0
    board_suits = {}
    for bc in board:
        board_suits[bc[1]] = board_suits.get(bc[1], 0) + 1
    max_flush_suit = max(board_suits.values()) if board_suits else 0
    paired = len(set(_rv(bc) for bc in board)) < len(board)
    if category == HC_FLUSH:
        fsuit = None
        for s in {c[1] for c in hero}:
            if board_suits.get(s, 0) + sum(1 for c in hero if c[1] == s) >= 5:
                fsuit = s
        hi = max((_rv(c) for c in hero if c[1] == fsuit), default=0)
        if max_flush_suit >= 4:
            if hi >= 14:
                return 0.85
            if hi >= 13:
                return 0.45
            return 0.15
        if paired:
            if hi >= 14:
                return 0.9
            if hi >= 13:
                return 0.6
            return 0.35
        if hi >= 14:
            return 1.0
        if hi >= 13:
            return 0.85
        if hi >= 12:
            return 0.65
        return 0.5
    if category == HC_STRAIGHT:
        if paired and max_flush_suit >= 3:
            return 0.3
        if paired or max_flush_suit >= 3:
            return 0.5
        return 0.9
    if category == HC_BOAT:
        board_ranks = sorted((_rv(c) for c in board), reverse=True)
        counts = {}
        for r in board_ranks:
            counts[r] = counts.get(r, 0) + 1
        trip_rank = max((r for r, n in counts.items() if n >= 2), default=0)
        hero_ranks = {_rv(c) for c in hero}
        pair_ranks = sorted((r for r, n in counts.items() if n >= 2), reverse=True)
        if len(pair_ranks) >= 2:
            if trip_rank == pair_ranks[-1] or (trip_rank not in hero_ranks and pair_ranks[0] not in hero_ranks):
                return 0.4
        return 0.9
    if category == HC_TRIPS:
        return 0.7
    return 1.0


def straight_out_count(hero, board):
    """Count unseen cards that complete a straight using at least one hole card."""
    present = set(_rv(c) for c in (*hero, *board))
    if 14 in present:
        present.add(1)
    hole = set(_rv(c) for c in hero)
    if 14 in hole:
        hole.add(1)
    missing_ranks = set()
    for lo in range(1, 11):
        window = set(range(lo, lo + 5))
        if len(window & present) == 4 and (window & hole):
            for m in window - present:
                missing_ranks.add(14 if m == 1 else m)
    seen = set(hero) | set(board)
    outs = 0
    for r in missing_ranks:
        for s in SUITS:
            if RANKS[r - 2] + s not in seen:
                outs += 1
    return outs


def draws(hero, board):
    """(flush_draw, straight_draw, strong_draw).
    strong_draw = flush draw or an 8+-out straight draw (OESD or better).
    A bare gutshot is straight_draw but NOT strong."""
    if len(board) >= 5:
        return False, False, False
    suits = {}
    for c in (*hero, *board):
        suits[c[1]] = suits.get(c[1], 0) + 1
    hero_suits = {c[1] for c in hero}
    flush_draw = any(suits.get(s, 0) == 4 for s in hero_suits)
    outs = straight_out_count(hero, board)
    straight_draw = outs >= 3
    strong_sd = outs >= 7
    return flush_draw, straight_draw, strong_sd


# ---------------------------------------------------------------------------
# Equity vs range
# ---------------------------------------------------------------------------
def equity_hu(hero_cards, board_cards, vrange, street, iters):
    if street == "river" and len(board_cards) == 5:
        try:
            return eval7.py_hand_vs_range_exact(hero_cards, vrange, board_cards)
        except Exception:
            pass
    return eval7.py_hand_vs_range_monte_carlo(hero_cards, vrange, board_cards, iters)


def equity_multiway(hero_cards, board_cards, vrange, k, iters, t0, rng):
    dead = {str(c) for c in hero_cards} | {str(c) for c in board_cards}
    combos = [c for (c, w) in vrange.hands
              if str(c[0]) not in dead and str(c[1]) not in dead]
    if not combos:
        return None
    ncombo = len(combos)
    need = 5 - len(board_cards)
    win = 0.0
    done = 0
    it = 0
    ev = eval7.evaluate
    for _ in range(iters):
        it += 1
        if (it & 63) == 0 and (_now() - t0) > TIME_BUDGET:
            break
        used = set(dead)
        opp_hands = []
        ok = True
        for _o in range(k):
            picked = None
            for _try in range(24):
                c = combos[rng.randrange(ncombo)]
                a, b = str(c[0]), str(c[1])
                if a not in used and b not in used:
                    used.add(a)
                    used.add(b)
                    picked = c
                    break
            if picked is None:
                ok = False
                break
            opp_hands.append(picked)
        if not ok:
            continue
        deck = [c for c in FULL_DECK if str(c) not in used]
        rng.shuffle(deck)
        full_board = list(board_cards) + deck[:need]
        hs = ev(list(hero_cards) + full_board)
        best_opp = 0
        tied_opp = 0
        for oh in opp_hands:
            os_ = ev(list(oh) + full_board)
            if os_ > best_opp:
                best_opp = os_
                tied_opp = 1
            elif os_ == best_opp:
                tied_opp += 1
        if hs > best_opp:
            win += 1.0
        elif hs == best_opp:
            win += 1.0 / (1 + tied_opp)
        done += 1
    if done == 0:
        return None
    return win / done


def equity_vs_range(hero_cards, board_cards, vrange, k, street, t0, rng):
    if k <= 1:
        try:
            return equity_hu(hero_cards, board_cards, vrange, street, MC_HU)
        except Exception:
            return None
    iters = max(MC_MULTI_MIN, min(MC_MULTI, int(MC_MULTI / max(1, k - 1))))
    try:
        eq = equity_multiway(hero_cards, board_cards, vrange, k, iters, t0, rng)
    except Exception:
        eq = None
    if eq is None:
        try:
            hu = equity_hu(hero_cards, board_cards, vrange, street, 1000)
            return hu ** (1.0 + 0.55 * (k - 1))
        except Exception:
            return None
    return eq


def _combo_eq_exact(hero_cards, board_cards, combo, remaining, rng, t0):
    """Hero equity vs one villain combo: exact on turn/river, sampled runouts
    on the flop."""
    need = 5 - len(board_cards)
    ev = eval7.evaluate
    c0, c1 = str(combo[0]), str(combo[1])
    if need == 0:
        hs = ev(list(hero_cards) + list(board_cards))
        vs = ev([combo[0], combo[1]] + list(board_cards))
        return 1.0 if hs > vs else (0.5 if hs == vs else 0.0)
    wins = ties = n = 0
    if need == 1:
        for rc in remaining:
            if str(rc) in (c0, c1):
                continue
            b = list(board_cards) + [rc]
            hs = ev(list(hero_cards) + b)
            vs = ev([combo[0], combo[1]] + b)
            wins += hs > vs
            ties += hs == vs
            n += 1
    else:
        cards = [rc for rc in remaining if str(rc) not in (c0, c1)]
        tries = 0
        while n < 120 and tries < 600:
            tries += 1
            if (_now() - t0) > TIME_BUDGET:
                break
            i = rng.randrange(len(cards))
            j = rng.randrange(len(cards))
            if i == j:
                continue
            b = list(board_cards) + [cards[i], cards[j]]
            hs = ev(list(hero_cards) + b)
            vs = ev([combo[0], combo[1]] + b)
            wins += hs > vs
            ties += hs == vs
            n += 1
    return (wins + ties / 2.0) / max(1, n)


_PCT_CACHE = {}


def _strength_percentiles(board_key):
    """Sorted eval7 scores of every 2-card combo possible on this board.

    A combo's percentile in this table measures how strong it is *for the
    board*, which is what actually drives a value-heavy opponent's decision
    to bet or raise big — opponents do not know hero's cards, so their value
    threshold cannot depend on them."""
    scores = _PCT_CACHE.get(board_key)
    if scores is None:
        board = [CARDS[s] for s in board_key]
        rest = [c for c in FULL_DECK if str(c) not in board_key]
        out = []
        for i in range(len(rest)):
            for j in range(i + 1, len(rest)):
                out.append(eval7.evaluate([rest[i], rest[j]] + board))
        out.sort()
        scores = out
        if len(_PCT_CACHE) > 60:
            _PCT_CACHE.clear()
        _PCT_CACHE[board_key] = scores
    return scores


def _board_scary_texture(board_cards):
    """Board itself shows four of one suit or a four-rank straight run.
    Measured on the public-bot pool: big turn/river bets on these textures are
    ~41% thin value (vs ~29% on normal boards) — opponents protection-bet and
    thin-value-bet medium hands at much higher frequency when the board is
    dangerous, so thin combos deserve close to even weight against strong."""
    suits = {}
    ranks = set()
    for c in board_cards:
        suits[c.suit] = suits.get(c.suit, 0) + 1
        ranks.add(c.rank)
    if any(n >= 4 for n in suits.values()):
        return True
    # ace-boundary runs are included here (unlike in open-ended draw
    # detection): texture danger is about how easily opponents can already
    # hold the straight, and a single completing rank (5 or T) suffices.
    if {12, 0, 1, 2}.issubset(ranks):
        return True
    for lo in range(10):
        if set(range(lo, lo + 4)).issubset(ranks):
            return True
    return False

def _combo_has_strong_draw(combo, board_cards):
    """Flush draw or open-ended straight draw actually owned by the combo.

    A draw the board supplies on its own belongs to everyone, so it is not a
    semi-bluffing asset: the flush draw needs a hole card of the suit, and the
    straight draw needs a hole-card rank the board does not already provide.
    Ace-boundary four-runs (wheel side and broadway side) complete with only
    one rank, so they are gutshots, not open-ended."""
    suits = {}
    hole_suits = {}
    ranks = set()
    board_ranks = set()
    cranks = set()
    for c in combo:
        hole_suits[c.suit] = hole_suits.get(c.suit, 0) + 1
        cranks.add(c.rank)
    for c in board_cards:
        board_ranks.add(c.rank)
    for c in list(combo) + list(board_cards):
        suits[c.suit] = suits.get(c.suit, 0) + 1
        ranks.add(c.rank)
    for s, n in suits.items():
        if n == 4 and hole_suits.get(s, 0) >= 1:
            return True
    # four-in-a-row windows with a completion rank on BOTH ends. The wheel
    # side {12,0,1,2} and the broadway side {9,10,11,12} each complete with
    # one rank only, so they are gutshots and stay at bluff weight.
    windows = [set(range(lo, lo + 4)) for lo in range(9)]
    for w in windows:
        if w.issubset(ranks) and not w.issubset(board_ranks) and (w & cranks):
            return True
    return False


def action_aware_equity(hero_cards, board_cards, vrange, bluff_w, draw_w, t0, rng):
    """Equity against a villain who has shown real strength (raise or big bet).

    Raw preset ranges are board-blind: on a paired board they are full of
    medium pairs that would never raise for value, which inflates equity and
    causes dominated stack-offs. Instead, weight each combo by the strength
    of the action it would plausibly take — and that propensity depends on
    the combo's strength *relative to the board*, not on whether it beats
    hero: opponents value-bet thin hands (weak top pairs, middle pairs on
    dry boards) at high frequency even when hero happens to hold a stronger
    version. Combos strong for the board get full weight, medium combos get
    partial thin-value weight, weak combos reach this spot mostly as bluffs
    (small weight), and strong draws semi-bluff at partial weight."""
    dead = {str(c) for c in hero_cards} | {str(c) for c in board_cards}
    combos = [c for (c, w) in vrange.hands
              if str(c[0]) not in dead and str(c[1]) not in dead]
    if not combos:
        return None
    remaining = [c for c in FULL_DECK if str(c) not in dead]
    if len(board_cards) == 3 and len(combos) > 34:
        combos = rng.sample(combos, 34)
    board_key = tuple(sorted(str(c) for c in board_cards))
    pcts = _strength_percentiles(board_key)
    npts = len(pcts)
    thin_w = 0.55 if _board_scary_texture(board_cards) else draw_w
    wsum = 0.0
    esum = 0.0
    for combo in combos:
        if (_now() - t0) > TIME_BUDGET:
            break
        eqc = _combo_eq_exact(hero_cards, board_cards, combo, remaining, rng, t0)
        score = eval7.evaluate([combo[0], combo[1]] + list(board_cards))
        lo, hi = 0, npts
        while lo < hi:
            mid = (lo + hi) // 2
            if pcts[mid] < score:
                lo = mid + 1
            else:
                hi = mid
        # midrank: ties in made-hand strength (common when the board plays)
        # share one percentile, halfway through the tied mass — otherwise the
        # whole tied mass collapses to zero and dominated-but-tying combos
        # vanish from the weighted range
        hi2 = lo
        while hi2 < npts and pcts[hi2] == score:
            hi2 += 1
        pct = (lo + hi2) / 2.0 / float(npts)
        if pct >= 0.80:
            w = 1.0
        elif pct >= 0.45:
            w = min(1.0, thin_w)
        else:
            w = bluff_w
            if len(board_cards) < 5 and pct < 0.80 and _combo_has_strong_draw(combo, board_cards):
                w = min(1.0, max(w, draw_w))
        wsum += w
        esum += w * eqc
    if wsum <= 0:
        return None
    return esum / wsum


# ---------------------------------------------------------------------------
# Opponent profiling from the cross-hand match action log
# ---------------------------------------------------------------------------
def opponent_profiles(state, my_id):
    """Per-villain behavioral stats: action counts plus a street-aware
    fold-to-bet signal (folds vs continues once facing aggression)."""
    log = state.get("match_action_log") or []
    stats = {}

    def _st(bid):
        s = stats.get(bid)
        if s is None:
            s = {"raise": 0, "call": 0, "check": 0, "fold": 0,
                 "n": 0, "ftb_fold": 0, "ftb_cont": 0}
            stats[bid] = s
        return s

    cur_hand = None
    facing_aggr = False
    for e in log:
        hn = e.get("hand_num")
        a = e.get("action")
        if hn != cur_hand:
            cur_hand = hn
            facing_aggr = False
        if a == "small_blind":
            continue
        if a == "big_blind":
            facing_aggr = True
            continue
        bid = e.get("bot_id")
        if not bid or bid == my_id:
            if a in ("raise", "all_in"):
                facing_aggr = True
            continue
        st = _st(bid)
        if a in ("raise", "all_in"):
            st["raise"] += 1
            st["n"] += 1
            if facing_aggr:
                st["ftb_cont"] += 1
            facing_aggr = True
        elif a == "call":
            st["call"] += 1
            st["n"] += 1
            if facing_aggr:
                st["ftb_cont"] += 1
        elif a == "check":
            st["check"] += 1
            st["n"] += 1
        elif a == "fold":
            st["fold"] += 1
            st["n"] += 1
            if facing_aggr:
                st["ftb_fold"] += 1
    return stats


def profile_scalars(st):
    """Beta-shrunk per-opponent scalars: (aggression, raise_freq, fold_to_bet, n)."""
    if not st:
        return 0.20, 0.10, 0.42, 0
    n = st["n"]
    voluntary = st["raise"] + st["call"] + st["check"]
    aggression = (st["raise"] + 0.4) / (voluntary + 2.0) if voluntary else 0.2
    raise_freq = (st["raise"] + 0.4) / (n + 3.5)
    f = st["ftb_fold"]
    opps = f + st["ftb_cont"]
    ftb = (f + 1.3) / (opps + 3.1) if opps else 0.42
    return aggression, raise_freq, ftb, n


# ---------------------------------------------------------------------------
# Decision context
# ---------------------------------------------------------------------------
class Ctx:
    pass


def parse(state):
    c = Ctx()
    c.street = state.get("street", "preflop")
    c.pot = int(state.get("pot", 0))
    c.owed = int(state.get("amount_owed", 0))
    c.can_check = bool(state.get("can_check", c.owed == 0))
    c.current_bet = int(state.get("current_bet", 0))
    c.min_raise_to = int(state.get("min_raise_to", BIG_BLIND))
    c.my_stack = int(state.get("your_stack", 0))
    c.my_bet = int(state.get("your_bet_this_street", 0))
    c.my_seat = state.get("seat_to_act", 0)
    c.max_total = c.my_stack + c.my_bet
    # Oversized-bet normalization: when the opponent's bet exceeds our stack,
    # calling costs only our stack and the unmatched part of their bet is
    # returned to them — it is never contested. Normalize pot/owed to the
    # contestable amounts so every downstream pot-odds and commitment
    # calculation prices the real decision rather than the nominal wager.
    c.oversized_bet = 0 < c.my_stack < c.owed
    if c.oversized_bet:
        c.pot = max(0, c.pot - (c.owed - c.my_stack))
        c.owed = c.my_stack
    c.hero = list(state.get("your_cards", []))
    c.hero_e7 = [CARDS[x] for x in c.hero]
    c.board = list(state.get("community_cards", []))
    c.board_e7 = [CARDS[x] for x in c.board]
    players = state.get("players", []) or []
    c.players = players
    c.n = max(1, len(players))
    c.my_id = None
    for p in players:
        if p.get("seat") == c.my_seat:
            c.my_id = p.get("bot_id")
            break
    live = [p for p in players
            if p.get("seat") != c.my_seat
            and not p.get("is_folded")
            and p.get("state") not in ("folded", "busted")]
    c.live = live
    c.k = len(live)
    n_alive = sum(1 for p in players if p.get("state") != "busted")
    c.n_alive = max(1, n_alive)
    c.hu_endgame = c.n_alive == 2
    c.three_handed = c.n_alive == 3
    opp_stacks = [int(p.get("stack", 0)) for p in live]
    c.eff_stack = min(c.my_stack, max(opp_stacks)) if opp_stacks else c.my_stack
    c.spr = (c.eff_stack / c.pot) if c.pot > 0 else 99.0

    # positions from blinds
    log = state.get("action_log", []) or []
    c.log = log
    sb_seat = bb_seat = None
    for e in log:
        if e.get("action") == "small_blind" and sb_seat is None:
            sb_seat = e.get("seat")
        elif e.get("action") == "big_blind" and bb_seat is None:
            bb_seat = e.get("seat")
    if bb_seat is None:
        c.button = 0
        bb_seat = 0
    else:
        if c.n > 2:
            c.button = (sb_seat - 1) % c.n if sb_seat is not None else (bb_seat - 2) % c.n
        else:
            c.button = sb_seat if sb_seat is not None else (bb_seat + 1) % c.n
    order = [(bb_seat + 1 + j) % c.n for j in range(c.n)]
    try:
        my_idx = order.index(c.my_seat)
    except ValueError:
        my_idx = c.n // 2
    by_seat = {p.get("seat"): p for p in players}
    behind = 0
    for s in order[my_idx + 1:]:
        ps = by_seat.get(s)
        if ps is not None and not ps.get("is_folded") and ps.get("state") not in ("folded", "busted"):
            behind += 1
    c.players_behind = behind

    # preflop action reconstruction
    raises = 0
    limpers = 0
    seen_raise = False
    price = 0
    for e in log:
        a = e.get("action")
        amt = e.get("amount", 0) or 0
        if a in ("small_blind", "big_blind"):
            price = max(price, amt)
        elif a in ("raise", "all_in"):
            if amt > price:
                raises += 1
                price = amt
                seen_raise = True
        elif a == "call" and not seen_raise:
            limpers += 1
    c.preflop_raises = raises
    c.n_limpers = limpers

    # who is the relevant villain: last aggressor if any, else weigh live opps
    c.last_aggressor_id = None
    for e in reversed(log):
        if e.get("action") in ("raise", "all_in"):
            seat = e.get("seat")
            p = by_seat.get(seat)
            if p is not None:
                c.last_aggressor_id = p.get("bot_id")
            break

    # did we get raised after our own aggression this hand?
    c.i_aggressed = False
    c.got_raised = False
    i_aggr = False
    for e in log:
        a = e.get("action")
        if a in ("small_blind", "big_blind"):
            continue
        if a in ("raise", "all_in"):
            if e.get("seat") == c.my_seat:
                i_aggr = True
            elif i_aggr:
                c.got_raised = True
    c.i_aggressed = i_aggr

    # opponent model: aggregate scalars weighted toward the last aggressor,
    # plus per-villain detail for the most relevant opponent
    prof = opponent_profiles(state, c.my_id)
    c.profiles = prof

    def scalar_for(bid):
        return profile_scalars(prof.get(bid))

    target = None
    if c.last_aggressor_id and any(p.get("bot_id") == c.last_aggressor_id for p in live):
        target = c.last_aggressor_id
    elif live:
        # most chips / most active opponent heads-up
        if c.k == 1:
            target = live[0].get("bot_id")
    aggs, rfs, ftbs, weights, samps = [], [], [], 0.0, 0
    for p in live:
        bid = p.get("bot_id")
        a, rf, ftb, ns = scalar_for(bid)
        w = 2.0 if bid == target else 1.0
        aggs.append(a * w)
        rfs.append(rf * w)
        ftbs.append(ftb * w)
        weights += w
        samps += ns
    if weights:
        c.aggression = sum(aggs) / weights
        c.raise_freq = sum(rfs) / weights
        c.ftb = sum(ftbs) / weights
    else:
        c.aggression, c.raise_freq, c.ftb = 0.20, 0.10, 0.42
    c.samples = samps

    # per-villain scalars for the target opponent
    if target is not None:
        c.v_aggression, c.v_raise_freq, c.v_ftb, c.v_samples = scalar_for(target)
    else:
        c.v_aggression, c.v_raise_freq, c.v_ftb, c.v_samples = c.aggression, c.raise_freq, c.ftb, samps

    # archetypes: confident read = enough observed actions on this villain
    confident = c.v_samples >= 12
    if confident:
        agg, rf, ftb = c.v_aggression, c.v_raise_freq, c.v_ftb
    else:
        agg, rf, ftb = c.aggression, c.raise_freq, c.ftb
    c.maniac = rf > 0.33
    if confident:
        c.foldy = ftb > 0.46 and rf < 0.16
        c.station = rf < 0.10 and ftb < 0.30
    else:
        c.foldy = ftb > 0.42 and rf < 0.12
        c.station = rf < 0.08 and ftb < 0.32
    c.pot_odds_caller = agg < 0.12 and rf < 0.10
    if c.maniac:
        c.foldy = c.station = c.pot_odds_caller = False
    elif c.station or c.pot_odds_caller:
        c.foldy = False
    c.exploit_conf = confident
    return c


# ---------------------------------------------------------------------------
# Action helpers
# ---------------------------------------------------------------------------
def _fold():
    return {"action": "fold"}


def check_or_call(c):
    if c.owed > 0:
        return {"action": "call"}
    return {"action": "check"}


def _commit_chips(c, total_to):
    """Chips this decision puts in beyond what's already in front of us."""
    return max(0, min(total_to, c.max_total) - c.my_bet)


def raise_to(c, total):
    total = int(total)
    maximum = c.max_total
    minimum = c.min_raise_to
    if maximum <= c.current_bet or c.min_raise_to > maximum:
        return check_or_call(c)
    total = max(minimum, min(total, maximum))
    if total >= maximum:
        return {"action": "all_in"}
    return {"action": "raise", "amount": total}


def bet_frac(c, frac):
    """Raise to our current bet + frac * pot (a bet of frac*pot chips)."""
    target = c.my_bet + max(int(frac * c.pot), BIG_BLIND)
    return raise_to(c, target)


def jam(c):
    return {"action": "all_in"}


def required_equity(c, commit_chips, category, strong_draw, dangerous=False, weak_two_pair=False):
    """Break-even equity plus a safety margin scaled by commitment size and
    hand strength. Nutted hands get almost no margin; marginal made hands the
    full margin."""
    pot_won = c.pot + commit_chips
    be = commit_chips / pot_won if pot_won > 0 else 0.5
    eff = max(1, c.eff_stack)
    frac = min(1.0, commit_chips / eff)
    if frac <= COMMIT_FRAC:
        margin = 0.0
    elif frac >= STACKOFF_FRAC:
        margin = SAFETY_AT_STACK
    else:
        t = (frac - COMMIT_FRAC) / (STACKOFF_FRAC - COMMIT_FRAC)
        margin = SAFETY_AT_COMMIT + t * (SAFETY_AT_STACK - SAFETY_AT_COMMIT)

    if category >= HC_STRAIGHT:
        nut = getattr(c, "nutness", 1.0)
        margin *= max(0.1, 1.0 - 0.9 * nut)
    elif category >= HC_TRIPS:
        # sets (pocket pair) are genuinely strong; bare trips with a weak kicker
        # are dominated by better kickers and full houses in a value-heavy field
        if getattr(c, "is_set", False):
            margin *= 0.15
        elif getattr(c, "trips_kicker", 0) >= 12:
            margin *= 0.35
        else:
            margin *= 0.85
    elif category == HC_TWOPAIR:
        if weak_two_pair or dangerous:
            margin *= 1.10
        else:
            margin *= 0.5
    elif category == HC_TOPPAIR:
        margin *= 1.25 if dangerous else 1.0
    elif strong_draw:
        margin *= 0.55
    else:
        margin *= 1.25
    return min(0.97, be + margin)


# ---------------------------------------------------------------------------
# Preflop
# ---------------------------------------------------------------------------
def hand_key(hero):
    r1, r2 = hero[0][0], hero[1][0]
    v1, v2 = RANK_VAL[r1], RANK_VAL[r2]
    if v1 == v2:
        return r1 + r2
    hi, lo = (r1, r2) if v1 > v2 else (r2, r1)
    return hi + lo + ("s" if hero[0][1] == hero[1][1] else "o")


def preflop(c, rng):
    key = hand_key(c.hero)
    strength = PREFLOP_EQ.get(key, 0.45)
    is_pair = len(key) == 2
    suited = key.endswith("s")
    has_ace = "A" in (c.hero[0][0], c.hero[1][0])
    stack_bb = c.my_stack / BIG_BLIND

    # ---- short stack: jam/fold ----
    if stack_bb <= 14:
        if c.preflop_raises >= 1:
            jam_th = 0.62 - 0.004 * max(0, 12 - stack_bb)
            if strength >= jam_th:
                return jam(c)
            if c.owed >= 0.45 * c.my_stack and strength >= 0.58:
                return check_or_call(c)
            return _fold()
        jam_th = 0.555 + 0.012 * c.players_behind - 0.006 * max(0, 15 - stack_bb)
        if strength >= jam_th:
            return jam(c)
        if c.can_check:
            return {"action": "check"}
        return _fold()

    rel = (c.my_seat - c.button) % c.n
    in_blinds = rel in (1, 2)
    in_position = c.players_behind == 0

    # table read: foldy tables get extra steal width; sticky/aggressive tables stay disciplined
    foldy_table = c.ftb > 0.40 and c.raise_freq < 0.16
    aggressive_table = c.aggression > 0.45 or c.raise_freq > 0.22
    passive_sticky = c.raise_freq < 0.11 and c.ftb < 0.34
    confident = c.samples >= 10
    widen = confident and foldy_table and not aggressive_table and not passive_sticky
    if c.hu_endgame:
        widen = True
        # near-any-two steal on the HU button / SB
        if c.preflop_raises == 0 and c.players_behind <= 1 and strength >= 0.40:
            open_to = int(2.2 * BIG_BLIND) + c.n_limpers * BIG_BLIND
            return raise_to(c, max(open_to, c.min_raise_to))

    # ---- unopened pot ----
    if c.preflop_raises == 0:
        if widen:
            open_th = 0.500 + 0.015 * c.players_behind
            if c.players_behind <= 2:
                open_th -= 0.018 * (3 - c.players_behind)
            open_th -= 0.055 * (c.ftb - 0.30)
            open_th += 0.05 * max(0.0, c.aggression - 0.35)
            open_bb = 2.2 if c.players_behind <= 2 else 2.5
            hu_cap = 0.435
        else:
            open_th = 0.49 + 0.016 * c.players_behind
            open_th -= 0.04 * (c.ftb - 0.30)
            open_th += 0.04 * max(0.0, c.aggression - 0.35)
            open_bb = 2.5
            hu_cap = 0.455
        if c.three_handed:
            open_th -= 0.030
        heads_up_sb = (c.n == 2 or c.players_behind <= 1)
        if heads_up_sb:
            open_th = min(open_th, hu_cap)
        if strength >= open_th:
            open_to = int(open_bb * BIG_BLIND) + c.n_limpers * BIG_BLIND
            return raise_to(c, max(open_to, c.min_raise_to))
        if c.can_check:
            return {"action": "check"}
        if heads_up_sb and c.owed <= BIG_BLIND:
            return {"action": "call"}
        if (c.n_limpers >= 1 and c.players_behind <= 1 and c.owed <= BIG_BLIND
                and (is_pair or suited) and strength >= 0.46):
            return {"action": "call"}
        return _fold()

    # ---- facing a raise: pot-odds price ----
    req = c.owed / (c.pot + c.owed) if (c.pot + c.owed) > 0 else 1.0

    # ---- facing a 3-bet+ (re-raise) ----
    if c.preflop_raises >= 2:
        is_3bet_vs_our_open = (c.preflop_raises == 2 and c.my_bet >= 2 * BIG_BLIND)
        if is_3bet_vs_our_open:
            fourbet_th = 0.72 if c.aggression > 0.45 else 0.75
            if strength >= fourbet_th:
                return bet_frac(c, 0.80)
            if (c.aggression > 0.42 and c.owed <= 0.14 * c.my_stack
                    and has_ace and rng.random() < 0.30):
                return bet_frac(c, 0.80)
            call3_th = 0.58 + 0.30 * max(0.0, req - 0.33)
            if strength >= call3_th and c.owed <= 0.16 * c.my_stack:
                return check_or_call(c)
            if (is_pair or suited) and strength >= 0.50 and c.owed <= 0.10 * c.my_stack:
                return check_or_call(c)  # cheap set-mine
            return _fold()
        # true cold 4-bet+: respect it
        jam_th = 0.70 if c.aggression > 0.45 else 0.76
        if strength >= jam_th:
            return jam(c) if c.owed > 0.3 * c.my_stack else bet_frac(c, 0.9)
        if (in_position and is_pair and strength >= 0.55 and c.owed <= 0.08 * c.my_stack):
            return check_or_call(c)
        return _fold()

    # ---- facing a single raise ----
    if widen:
        threebet_th = 0.620
        call_th = 0.575
        if in_position:
            call_th -= 0.02
            threebet_th -= 0.02
        if c.three_handed:
            threebet_th -= 0.025
            call_th -= 0.020
        if c.aggression > 0.45:
            threebet_th -= 0.05
            call_th -= 0.05
        elif c.aggression < 0.18:
            threebet_th += 0.015
            call_th += 0.03

        # polarized light 3-bet vs foldy opponents
        light_eligible = suited or has_ace or is_pair
        light_pos = in_position or (in_blinds and c.ftb > 0.40)
        if c.ftb > 0.44:
            light_freq = 0.52
        elif c.ftb > 0.36:
            light_freq = 0.40
        else:
            light_freq = 0.26
        if c.aggression > 0.45:
            light_freq *= 0.5
        if (light_pos and c.owed <= 0.11 * c.my_stack and light_eligible
                and 0.485 <= strength < threebet_th and rng.random() < light_freq):
            return bet_frac(c, 0.95)

        if strength >= threebet_th:
            return bet_frac(c, 0.95)
        if strength >= call_th and req <= 0.36:
            return check_or_call(c)
        if in_blinds and req <= 0.42 and strength >= 0.455:
            return check_or_call(c)
        if in_blinds and req <= 0.34 and strength >= 0.42:
            return check_or_call(c)
        if c.owed <= 0.05 * c.my_stack and (is_pair or suited) and strength >= 0.46:
            return check_or_call(c)
        return _fold()

    # disciplined default
    threebet_th = 0.645
    call_th = 0.575
    if in_position:
        call_th -= 0.02
        threebet_th -= 0.01
    if c.three_handed:
        threebet_th -= 0.025
        call_th -= 0.020
    if c.aggression > 0.45:
        threebet_th -= 0.05
        call_th -= 0.05
    elif c.aggression < 0.18:
        threebet_th += 0.02
        call_th += 0.03

    if (c.ftb > 0.40 and in_position and c.owed <= 0.10 * c.my_stack
            and (suited or has_ace) and 0.50 <= strength < threebet_th
            and rng.random() < 0.35):
        return bet_frac(c, 0.95)

    if strength >= threebet_th:
        return bet_frac(c, 0.95)
    if strength >= call_th and req <= 0.36:
        return check_or_call(c)
    if in_blinds and req <= 0.40 and strength >= 0.47:
        return check_or_call(c)
    if in_blinds and req <= 0.34 and strength >= 0.44:
        return check_or_call(c)
    if c.owed <= 0.05 * c.my_stack and (is_pair or suited) and strength >= 0.47:
        return check_or_call(c)
    return _fold()


# ---------------------------------------------------------------------------
# Postflop
# ---------------------------------------------------------------------------
def postflop(c, t0, rng):
    flush_draw, straight_draw, strong_sd = draws(c.hero, c.board)
    has_draw = flush_draw or straight_draw
    strong_draw = flush_draw or strong_sd
    category, score = made_category(c.hero, c.board)
    # trips decomposition: pocket-pair set vs bare trips + kicker strength
    c.is_set = False
    c.trips_kicker = 0
    if category in (HC_TRIPS, HC_BOAT, HC_QUADS):
        pocket = c.hero[0][0] == c.hero[1][0]
        if pocket:
            c.is_set = True
            c.trips_kicker = 14
        else:
            board_counts = {}
            for bc in c.board:
                board_counts[_rv(bc)] = board_counts.get(_rv(bc), 0) + 1
            trip_rank = None
            for r, cnt in board_counts.items():
                if cnt >= 2 and r in (_rv(c.hero[0]), _rv(c.hero[1])):
                    trip_rank = r
            if trip_rank is not None:
                c.trips_kicker = max(_rv(c.hero[0]), _rv(c.hero[1]))
            else:
                # hole card doesn't pair the board pair: e.g. board trips or
                # two hole cards both play — treat as weak-kicker trips
                c.trips_kicker = max(_rv(c.hero[0]), _rv(c.hero[1]))
    c.scary_board = board_scary(c.board)
    c.nutness = nutness(c.hero, c.board, category)
    if c.owed > 0:
        return facing_bet(c, t0, rng, has_draw, strong_draw, category)
    return betting(c, t0, rng, has_draw, strong_draw, category)


def _onepair_value_bet(c, frac):
    bj = bet_frac(c, frac)
    if bj.get("action") == "all_in":
        return {"action": "check"}
    bc = _commit_chips(c, bj.get("amount", c.max_total))
    if bc > ONEPAIR_COMMIT_CAP * max(1, c.eff_stack):
        return {"action": "check"}
    return bj


def onepair_betting(c, eq, category):
    """Pot-controlled one-pair betting. Small thin value or HU protection only."""
    top = (category == HC_TOPPAIR)
    sticky = c.station or c.pot_odds_caller
    confident = c.exploit_conf
    if top:
        # heads-up in the hand: value+protection bet, capped by commit cap
        if c.k == 1 and (c.street in ("flop", "turn") or (c.hu_endgame and c.street == "river")) and eq >= 0.60:
            hu_sz = 0.62 if c.street == "turn" else 0.55
            bj = bet_frac(c, hu_sz)
            if bj.get("action") != "all_in":
                bc = _commit_chips(c, bj.get("amount", c.max_total))
                if bc <= COMMIT_FRAC * max(1, c.eff_stack):
                    return bj
            return _onepair_value_bet(c, ONEPAIR_VAL_SIZE)
        if c.street == "flop":
            cbet_pfr = c.i_aggressed
            cbet_ok = cbet_pfr and c.k <= 1
            if cbet_ok or (confident and (c.foldy or sticky)):
                return _onepair_value_bet(c, ONEPAIR_VAL_SIZE)
            return {"action": "check"}
        tp_floor = 0.52 if (confident and sticky) or c.three_handed else 0.55
        if confident and (sticky or c.foldy) and eq >= tp_floor:
            return _onepair_value_bet(c, 0.30)
        return {"action": "check"}
    # middle/weak pair: tiny thin value vs confirmed station only;
    # HU endgame a bare pair is usually good — bet it thin on every street
    if confident and sticky and c.street in ("turn", "river") and eq >= 0.56:
        return _onepair_value_bet(c, 0.28)
    if c.hu_endgame and eq >= 0.52:
        return _onepair_value_bet(c, 0.45 if c.street != "river" else 0.38)
    return {"action": "check"}


def onepair_facing(c, req, eq, category, polarized, strong_draw):
    """Disciplined one-pair defense. Returns action or None to defer."""
    if strong_draw:
        return None
    # HU top pair vs small/medium bet: value-raise with edge or cheap-call
    if (c.k == 1 and category == HC_TOPPAIR and not polarized and not c.maniac
            and c.street in ("flop", "turn")):
        call_commit = c.owed
        commit_ok = call_commit <= COMMIT_FRAC * max(1, c.eff_stack)
        if req <= 0.45 and eq >= 0.62 and commit_ok:
            rj = bet_frac(c, 0.5)
            if rj.get("action") == "raise":
                rc = _commit_chips(c, rj.get("amount", c.max_total))
                if rc <= COMMIT_FRAC * max(1, c.eff_stack):
                    return rj
            if eq >= req + 0.06:
                return check_or_call(c)
        if req <= 0.36 and eq >= req + 0.06 and commit_ok:
            return check_or_call(c)
    bigbet_frac = ONEPAIR_BIGBET_FRAC * (0.6 if getattr(c, 'scary_board', False) else 1.0)
    big_price = c.owed > bigbet_frac * c.pot
    over_cap = c.owed > ONEPAIR_COMMIT_CAP * max(1, c.eff_stack)
    if big_price or over_cap:
        return {"action": "check"} if c.can_check else _fold()
    if polarized:
        return {"action": "check"} if c.can_check else _fold()
    if c.maniac:
        if eq >= req:
            return check_or_call(c)
        return {"action": "check"} if c.can_check else _fold()
    if c.hu_endgame:
        if req <= 0.45 and eq >= req + 0.02:
            return check_or_call(c)
    if c.k >= 2:
        if req <= 0.20 and eq >= req + 0.06:
            return check_or_call(c)
        return {"action": "check"} if c.can_check else _fold()
    if req <= ONEPAIR_CALL_REQ and eq >= req:
        return check_or_call(c)
    return {"action": "check"} if c.can_check else _fold()


def facing_bet(c, t0, rng, has_draw, strong_draw, category):
    req = c.owed / (c.pot + c.owed) if (c.pot + c.owed) > 0 else 1.0
    paired, flushy, straighty, dangerous = board_danger(c.board)
    weak_two_pair = (category == HC_TWOPAIR and not is_top_two_pair(c.hero, c.board))
    if getattr(c, "scary_board", False) and category == HC_TWOPAIR:
        weak_two_pair = True
    polarized = (c.got_raised or getattr(c, 'oversized_bet', False)) and not (c.maniac or c.foldy)

    if polarized:
        # postflop re-raises in this value-heavy field are near-nutted,
        # especially on the big streets
        vrange = hr(RANGE_TIGHT if c.street in ("turn", "river") else RANGE_VALUE)
    elif c.maniac:
        vrange = hr(RANGE_WIDE)
    elif c.exploit_conf and (c.station or c.pot_odds_caller):
        vrange = hr(RANGE_VALUE)
    else:
        vrange = hr(RANGE_VALUE if c.aggression < 0.30 else RANGE_WIDE)

    eq = equity_vs_range(c.hero_e7, c.board_e7, vrange, c.k, c.street, t0, rng)
    if eq is None:
        # conservative fallback: continue only with strong hands at cheap price
        if category >= HC_TWOPAIR and req <= 0.30 and not polarized:
            return check_or_call(c)
        return {"action": "check"} if c.can_check else _fold()

    # action-aware refinement: heads-up, when the opponent's action shows real
    # strength (a raise of our bet, or a bet big enough that calling is a
    # commitment decision), preset ranges are board-blind and overweight the
    # medium hands that would never take this line — reweight combos by what
    # they would plausibly do.
    refined = False
    if c.k == 1 and (polarized or req >= 0.28):
        bluff_mult = 2.5 if c.maniac else (0.6 if c.station else 1.0)
        aeq = action_aware_equity(c.hero_e7, c.board_e7, vrange,
                                  bluff_w=0.10 * bluff_mult, draw_w=0.28 * bluff_mult,
                                  t0=t0, rng=rng)
        if aeq is not None:
            eq = aeq
            refined = True

    # draws get implied-odds credit
    eff_req = req
    if strong_draw and c.spr > 1.0 and c.street != "river":
        eff_req *= 0.78
    elif has_draw and c.spr > 1.3 and c.street != "river":
        eff_req *= 0.88
    if polarized and not strong_draw and not refined:
        # premium for polarized spots only when the percentile refinement did
        # not fire: the refinement already re-weights the range for the
        # strength of the action, so charging the premium on top double-counts
        eff_req = max(eff_req, req + 0.14)

    facing_allin = bool(c.live) and all(p.get("is_all_in") for p in c.live)

    # commitment gate for big calls
    call_commit = c.owed
    commit_trigger = COMMIT_FRAC
    marginal_made = (category in (HC_WEAKPAIR, HC_TOPPAIR) or weak_two_pair
                     or (category == HC_TWOPAIR and dangerous))
    if dangerous and marginal_made and not c.maniac and not strong_draw:
        commit_trigger = 0.22
    if call_commit > commit_trigger * max(1, c.eff_stack):
        req_eq = required_equity(c, call_commit, category, strong_draw,
                                 dangerous=dangerous, weak_two_pair=weak_two_pair)
        if c.maniac:
            req_eq = min(req_eq, max(req + 0.05, 0.44))
        if eq < req_eq:
            if category >= HC_BOAT:
                return check_or_call(c)
            return {"action": "check"} if c.can_check else _fold()

    # one-pair discipline
    if category in (HC_WEAKPAIR, HC_TOPPAIR):
        op = onepair_facing(c, req, eq, category, polarized, strong_draw)
        if op is not None:
            return op

    # value raise
    raise_th = RAISE_TH
    if c.station:
        raise_th = 0.62 if c.exploit_conf else 0.64
    if c.maniac and c.street == "flop":
        raise_th = 0.78
    elif c.maniac:
        raise_th = 0.68
    can_value_raise = (eq >= raise_th and category >= HC_TWOPAIR) or eq >= 0.80
    if category >= HC_STRAIGHT and getattr(c, "nutness", 1.0) < 0.5 and c.street == "river":
        can_value_raise = eq >= 0.85
    in_position = c.players_behind == 0
    if (can_value_raise and category < HC_TRIPS and (weak_two_pair or dangerous)
            and not in_position and not c.station and not c.pot_odds_caller
            and eq < 0.82):
        return check_or_call(c)  # pot control with dominated-able strength
    if can_value_raise and not facing_allin:
        if c.street == "flop" and eq < 0.92 and category < HC_TRIPS and rng.random() < (0.75 if c.maniac else 0.45):
            return check_or_call(c)  # trap
        if c.station or c.pot_odds_caller:
            size = 0.85 if c.street == "river" else 0.75
        elif c.foldy:
            size = 0.45
        else:
            size = 0.75 if c.street != "river" else 0.9
        rj = bet_frac(c, size)
        rc = _commit_chips(c, rj.get("amount", c.max_total)) if rj.get("action") == "raise" else 10 ** 9
        if (rc > STACKOFF_FRAC * max(1, c.eff_stack) and category < HC_TRIPS and eq < 0.85):
            return check_or_call(c)
        return rj

    if eq >= eff_req:
        # block marginal calls into big turn/river bets with weak hands
        big_price = c.owed > 0.6 * c.pot
        if (big_price and category <= HC_WEAKPAIR and not strong_draw
                and not c.maniac and c.street in ("turn", "river")):
            if eq < req + 0.08:
                return {"action": "check"} if c.can_check else _fold()
        if (category == HC_TWOPAIR and (weak_two_pair or dangerous)
                and not strong_draw and not c.maniac
                and c.street in ("turn", "river")):
            big_tp = (c.owed > 0.66 * c.pot) or polarized
            if big_tp and eq < req + 0.10:
                return {"action": "check"} if c.can_check else _fold()
        return check_or_call(c)

    # cheap small-bet defense with any pair or draw
    if (not polarized and not facing_allin and not c.maniac
            and req <= 0.36 and c.owed < 0.20 * c.my_stack
            and (category >= HC_WEAKPAIR or has_draw)):
        if eq >= req - 0.04:
            return check_or_call(c)

    # semi-bluff raise strong draw vs foldy
    if (c.foldy and not facing_allin and c.street != "river" and strong_draw
            and c.owed < 0.25 * c.my_stack):
        rj = bet_frac(c, 0.8)
        rc = _commit_chips(c, rj.get("amount", c.max_total)) if rj.get("action") == "raise" else 10 ** 9
        if rc <= STACKOFF_FRAC * max(1, c.eff_stack):
            if rng.random() < (0.48 if c.exploit_conf else 0.35):
                return rj

    return {"action": "check"} if c.can_check else _fold()


def betting(c, t0, rng, has_draw, strong_draw, category):
    if c.live and all(p.get("is_all_in") for p in c.live):
        return {"action": "check"}
    sticky = c.station or c.pot_odds_caller
    if sticky:
        vrange = hr(RANGE_VWIDE)
    elif c.maniac:
        vrange = hr(RANGE_ANY2)
    else:
        vrange = hr(RANGE_WIDE)
    eq = equity_vs_range(c.hero_e7, c.board_e7, vrange, c.k, c.street, t0, rng)
    if eq is None:
        return {"action": "check"}

    value_th = VALUE_TH
    if sticky:
        value_th = 0.52 if c.exploit_conf else 0.54
    if c.maniac:
        value_th = 0.64
    if c.three_handed and not c.maniac:
        value_th -= 0.02
    if c.hu_endgame:
        value_th = 0.55

    # A third-pot bluff only needs one fold in four with no showdown value.
    # Keep the same sizing as thin value, but never risk a short stack.
    if (c.street == "river" and c.k == 1 and not sticky
            and category <= HC_WEAKPAIR and eq < RIVER_BLUFF_MAX_EQ):
        bluff = bet_frac(c, ONEPAIR_VAL_SIZE)
        if (bluff["action"] == "raise"
                and _commit_chips(c, bluff["amount"]) <= RIVER_BLUFF_CAP * c.eff_stack):
            return bluff
        return {"action": "check"}

    # one-pair pot control (before generic value betting)
    if category in (HC_WEAKPAIR, HC_TOPPAIR) and not strong_draw and not c.maniac:
        return onepair_betting(c, eq, category)

    if eq >= value_th:
        if c.maniac:
            size = 0.85
        elif c.foldy:
            size = 0.40
        elif sticky:
            size = (0.75 if c.street == "river" else 0.70) if c.exploit_conf else 0.45
            if category <= HC_WEAKPAIR or eq < 0.62:
                size = 0.45
            if c.exploit_conf and category >= HC_TWOPAIR and eq >= 0.78:
                size = 0.95 if c.street == "river" else 0.90
        else:
            size = 0.58
        if c.street == "river" and not (sticky or c.foldy):
            size = min(size + 0.08, 1.0)
        bj = bet_frac(c, size)
        if bj.get("action") == "raise":
            bc = _commit_chips(c, bj.get("amount", c.max_total))
        elif bj.get("action") == "all_in":
            bc = _commit_chips(c, c.max_total)
        else:
            bc = 0
        if (category <= HC_TOPPAIR and eq < 0.74 and bc > COMMIT_FRAC * max(1, c.eff_stack)):
            bj = bet_frac(c, min(size, 0.4))
        return bj

    if sticky:
        if c.street == "river" and eq >= (0.53 if c.exploit_conf else 0.56):
            return bet_frac(c, 0.55 if c.exploit_conf else 0.4)
        return {"action": "check"}

    if strong_draw and c.street != "river":
        if not c.maniac and rng.random() < (0.72 if c.foldy else 0.45):
            return bet_frac(c, 0.5)

    if c.foldy and not c.maniac and c.street != "river" and eq < 0.48:
        bluff_freq = BLUFF_FREQ_HU if c.k == 1 else BLUFF_FREQ_MW
        if c.exploit_conf:
            bluff_freq += 0.10
        if rng.random() < min(bluff_freq, 0.78):
            return bet_frac(c, CBET_SIZE)

    if c.street == "river" and eq >= 0.56 and c.foldy:
        return bet_frac(c, THIN_RIVER_SIZE)
    return {"action": "check"}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def _decide(state, t0):
    c = parse(state)
    if not c.live:
        return {"action": "check" if c.can_check else "fold"}
    seed_str = "|".join([state.get("hand_id", ""), c.street, str(c.my_seat),
                         "".join(c.hero), "".join(c.board), str(c.pot), str(c.owed)])
    rng = Random(seed_str)
    if c.street == "preflop":
        return preflop(c, rng)
    return postflop(c, t0, rng)


def decide(state: dict) -> dict:
    if not isinstance(state, dict) or state.get("type") == "warmup":
        return {"action": "fold"}
    t0 = _now()
    try:
        return _decide(state, t0)
    except Exception:
        return {"action": "check" if state.get("can_check") is True else "fold"}
