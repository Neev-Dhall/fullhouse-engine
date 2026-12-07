"""Position-aware no-limit Hold'em using bounded range-equity sampling."""

from random import Random

import eval7

BOT_NAME = "Fullhouse Bot"

RANKS = "23456789TJQKA"
SUITS = "cdhs"
DECK = tuple(rank + suit for rank in RANKS for suit in SUITS)
CARDS = {name: eval7.Card(name) for name in DECK}
RANK = {name: RANKS.index(name[0]) + 2 for name in DECK}
BIG_BLIND = 100
AGGRESSIVE = {"raise", "all_in"}
CHOICES = AGGRESSIVE | {"call", "check", "fold"}


def _starting_strength(first, second):
    high, low = sorted((RANK[first], RANK[second]), reverse=True)
    if high == low:
        return high + 7
    gap = high - low
    return (
        0.85 * high + 0.45 * low
        + (1.6 if first[1] == second[1] else 0)
        + (0.8 if gap == 1 else 0)
        - 0.25 * max(0, gap - 2)
    )


def _position(state, opponents, *, preflop):
    seat = state["seat_to_act"]
    n = len(state["players"])
    blind = next((a["seat"] for a in state["action_log"][:2] if a["action"] == "big_blind"), None)
    if blind is None:
        return 0.5
    dealer = (blind - (1 if n == 2 else 2)) % n
    first = (blind + 1 if preflop else dealer + 1) % n
    order = (seat - first) % n
    if preflop:
        return order / max(1, n - 1)
    acting = [p for p in opponents if not p.get("is_all_in") and p["stack"] > 0]
    return sum((p["seat"] - first) % n < order for p in acting) / len(acting) if acting else 1


def _aggression(state, opponents):
    stats = {p["bot_id"]: [2, 10] for p in opponents}
    history = state.get("match_action_log")
    if isinstance(history, (list, tuple)):
        for entry in history:
            if not isinstance(entry, dict):
                continue
            bot_id, action = entry.get("bot_id"), entry.get("action")
            if not isinstance(bot_id, str) or not isinstance(action, str):
                continue
            action = action.strip().lower()
            if bot_id in stats and action in CHOICES:
                stat = stats[bot_id]
                stat[0] += action in AGGRESSIVE
                stat[1] += 1
    return {p["seat"]: stats[p["bot_id"]][0] / stats[p["bot_id"]][1] for p in opponents}


def _raise_to(state, opponents, target):
    owed = state["amount_owed"]
    maximum = state["your_bet_this_street"] + state["your_stack"]
    cover = max((p["bet_this_street"] + p["stack"] for p in opponents if p["stack"] > 0), default=0)
    minimum = state["min_raise_to"]
    total = min(maximum, max(minimum, min(int(target), cover)))
    if cover <= state["current_bet"] or maximum <= state["current_bet"]:
        return {"action": "call" if owed else "check"}
    if total == maximum:
        return {"action": "all_in"}
    return {"action": "raise", "amount": total}


def _preflop(state, opponents, styles):
    strength = _starting_strength(*state["your_cards"])
    position = _position(state, opponents, preflop=True)
    price = next((a["amount"] for a in state["action_log"][:2] if a["action"] == "big_blind"), BIG_BLIND)
    raises = []
    limpers = 0
    for entry in state["action_log"]:
        action = entry["action"]
        if action in AGGRESSIVE and entry["amount"] > price:
            price = entry["amount"]
            raises.append(entry["seat"])
        elif action == "call" and not raises:
            limpers += 1
    owed = state["amount_owed"]
    bet = state["current_bet"]
    if not raises:
        open_threshold = 11.8 - 2.3 * position - (1.0 if len(opponents) == 1 else 0)
        if strength >= open_threshold:
            return _raise_to(state, opponents, BIG_BLIND * (2.2 + 0.85 * limpers))
        if not owed:
            return {"action": "check"}
        if owed <= BIG_BLIND / 2 and strength >= 10.0 + 0.4 * limpers:
            return {"action": "call"}
        return {"action": "fold"}

    style = styles.get(raises[-1], 0.2)
    width = min(2.5, max(0, (style - 0.22) * 9))
    cost = min(owed, state["your_stack"])
    pot = _contestable_pot(state, cost)
    odds = cost / (pot + cost) if pot + cost else 0
    premium = 18.1 + min(1.3, (len(raises) - 1) * 0.7) - 0.6 * width
    if strength >= premium and owed < state["your_stack"]:
        target = max(bet * (2.8 if position >= 0.5 else 3.3), bet + pot * 0.65)
        if target >= (state["your_bet_this_street"] + state["your_stack"]) * 0.62:
            target = state["your_bet_this_street"] + state["your_stack"]
        return _raise_to(state, opponents, target)
    threshold = (
        13.3 + 8.7 * odds + min(2.6, max(0, bet / BIG_BLIND - 3) * 0.32)
        + min(1.3, (len(raises) - 1) * 0.75) - 0.8 * position - width
    )
    if not owed:
        return {"action": "check"}
    return {"action": "call" if strength >= threshold else "fold"}


def _contestable_pot(state, cost):
    total = state["your_bet_this_street"] + cost
    excess = sum(
        max(0, p["bet_this_street"] - total)
        for p in state["players"] if p["seat"] != state["seat_to_act"]
    )
    return max(0, state["pot"] - excess)


def _range_pressure(state, opponent, style):
    bet = opponent["bet_this_street"]
    if not bet:
        return 0
    seat = opponent["seat"]
    action = next((a for a in reversed(state["action_log"]) if a["seat"] == seat), {})
    if action.get("action") in AGGRESSIVE and action.get("amount") == bet:
        return max(0.05, min(0.9, 0.65 + bet / max(1, state["pot"]) * 0.48 - style * 1.5))
    return 0.15


def _made_weight(hole, board, board_ranks, board_score):
    score = eval7.evaluate([CARDS[c] for c in (*hole, *board)])
    category = score >> 24
    first, second = map(RANK.__getitem__, hole)
    if category >= 3:
        if category > (board_score >> 24):
            return 1.0
        if score <= board_score:
            return 0.20
        return 0.65 if len(board) == 5 else 0.20 + 0.45 * (max(first, second) - 2) / 12
    if category == 2 and (first in board_ranks or second in board_ranks or first == second):
        return 1.0
    high = max(board_ranks)
    if (first == second and first > high) or high in (first, second):
        return 0.85
    if first == second or first in board_ranks or second in board_ranks:
        return 0.55
    if len(board) < 5 and any(sum(c[1] == suit for c in (*hole, *board)) == 4 for suit in {c[1] for c in hole}):
        return 0.55
    return 0.20


def _equity(hole, board, pressures, rng):
    known = set(hole) | set(board)
    unseen = [c for c in DECK if c not in known]
    board_ranks = {RANK[c] for c in board}
    missing = 5 - len(board)
    hero = [CARDS[c] for c in (*hole, *board)]
    community = [CARDS[c] for c in board]
    board_score = eval7.evaluate(community)
    trials = 512 if len(pressures) <= 2 else 384
    share = 0.0
    for _ in range(trials):
        available = unseen.copy()
        hands = []
        for pressure in pressures:
            for attempt in range(4):
                pair = rng.sample(available, 2)
                if attempt == 3 or pressure == 0:
                    break
                weight = _made_weight(pair, board, board_ranks, board_score)
                if rng.random() < 1 - pressure * (1 - weight):
                    break
            hands.append(pair)
            for card in pair:
                available.remove(card)
        runout = [CARDS[c] for c in rng.sample(available, missing)]
        value = eval7.evaluate(hero + runout)
        table = community + runout
        tied = 1
        for first, second in hands:
            other = eval7.evaluate([CARDS[first], CARDS[second]] + table)
            if other > value:
                break
            tied += other == value
        else:
            share += 1 / tied
    return share / trials


def _postflop(state, opponents, styles):
    hole = state["your_cards"]
    board = state["community_cards"]
    rng = Random("|".join([*hole, *board, str(state["seat_to_act"])]))
    pressures = sorted((_range_pressure(state, p, styles[p["seat"]]) for p in opponents), reverse=True)
    equity = _equity(hole, board, pressures, rng)
    position = _position(state, opponents, preflop=False)
    owed = state["amount_owed"]
    pot = state["pot"]
    invested = state["your_bet_this_street"]
    multiway = len(opponents) > 1
    if owed:
        cost = min(owed, state["your_stack"])
        pot = _contestable_pot(state, cost)
        odds = cost / (pot + cost) if pot + cost else 0
        margin = 0.03 if len(board) < 5 and owed < state["your_stack"] else 0
        if equity < odds + margin:
            return {"action": "fold"}
        if equity >= (0.76 if multiway else 0.80) and owed < state["your_stack"]:
            return _raise_to(state, opponents, invested + owed + 0.55 * (pot + cost))
        return {"action": "call"}

    value_threshold = 0.55 + (0.04 if multiway else 0)
    if equity >= value_threshold:
        fraction = 0.65 if equity >= 0.82 else 0.43
        return _raise_to(state, opponents, invested + pot * fraction)
    if (
        not multiway and position == 1 and len(board) < 5 and equity >= 0.28
        and state["min_raise_to"] <= pot * 0.6 and rng.random() < 0.13
    ):
        return _raise_to(state, opponents, invested + pot * 0.43)
    return {"action": "check"}


def _decide(state):
    seat = state["seat_to_act"]
    opponents = [
        p for p in state["players"]
        if p["seat"] != seat and not p.get("is_folded") and p.get("state") not in {"folded", "busted"}
    ]
    if not opponents:
        return {"action": "check" if state["can_check"] else "fold"}
    styles = _aggression(state, opponents)
    if state["street"] == "preflop":
        return _preflop(state, opponents, styles)
    return _postflop(state, opponents, styles)


def decide(state: dict) -> dict:
    if not isinstance(state, dict) or state.get("type") == "warmup":
        return {"action": "fold"}
    try:
        return _decide(state)
    except Exception:
        return {"action": "check" if state.get("can_check") is True else "fold"}
