"""Ingest downloaded hand-history files into a normalized dataset.

The day-1 download format is not known in advance, so ingestion is adapter
based: each adapter recognizes one JSON layout and converts it to the
normalized structures below. Adapters are tried in order; the first one that
recognizes a file wins. Unknown files are skipped with a warning so a partial
download never blocks the analysis.

Normalized per-hand structure (dict):
  players:    [bot_id per seat]
  holes:      {bot_id: [c1, c2]}  (only where known: showdown reveals or
              all-hole-card exports)
  board:      community cards
  actions:    [{bot, street, action, amount, pot}] in order; pot is the pot
              BEFORE the action where the source format provides it
  winners:    [{bot_id, amount}]
  showdown:   bool
"""

import json
import os

RANKS = "23456789TJQKA"


def _valid_card(c):
    return isinstance(c, str) and len(c) == 2 and c[0] in RANKS and c[1] in "cdhs"


def normalize_hand(players, holes, board, actions, winners, showdown):
    return {
        "players": players,
        "holes": holes or {},
        "board": board or [],
        "actions": actions or [],
        "winners": winners or [],
        "showdown": bool(showdown),
    }


def adapt_holes_export(data):
    """Collector format: bot_ids/final_stacks keys, seat-based action_log,
    events with street_start markers, optional all_hole_cards."""
    hands_out = []
    hands = data.get("hands")
    if not isinstance(hands, list):
        return None
    for h in hands:
        fs = h.get("final_stacks") or {}
        ahc = h.get("all_hole_cards") or {}
        if not fs:
            return None
        players = list(fs.keys())
        seat2bot = {i: b for i, b in enumerate(players)}
        street = "preflop"
        streets = []
        for e in h.get("events") or []:
            if e.get("type") == "street_start":
                streets.append(e.get("street"))
        # rebuild street progression: count of non-preflop streets in order
        post = [s for s in streets if s and s != "preflop"]
        actions = []
        # heuristic street assignment: the action_log has no markers, so use
        # the events' pot-carrying entries to segment. Simpler: walk rounds of
        # checks/calls closing — unreliable. Instead use events which carry
        # per-action entries when present.
        ev_actions = [e for e in (h.get("events") or []) if e.get("action")
                      and e.get("type") not in ("blind",)]
        if ev_actions:
            for e in ev_actions:
                actions.append({
                    "bot": e.get("bot_id"),
                    "street": e.get("street") or "preflop",
                    "action": e.get("action"),
                    "amount": e.get("amount") or 0,
                    "pot": e.get("pot") or 0,
                })
        else:
            for e in h.get("action_log") or []:
                actions.append({
                    "bot": seat2bot.get(e.get("seat")),
                    "street": "unknown",
                    "action": e.get("action"),
                    "amount": e.get("amount") or 0,
                    "pot": 0,
                })
        holes = {b: cs for b, cs in ahc.items() if all(_valid_card(c) for c in cs)}
        for b, cs in (h.get("revealed_cards") or {}).items():
            if isinstance(cs, list) and all(_valid_card(c) for c in cs):
                holes.setdefault(b, cs)
        winners = [{"bot_id": w.get("bot_id"), "amount": w.get("amount", 0)}
                   for w in (h.get("winners") or [])]
        hands_out.append(normalize_hand(players, holes, h.get("community_cards"),
                                        actions, winners, h.get("showdown")))
    return hands_out


def adapt_action_events(data):
    """Generic format: hands with an `events` list carrying per-action entries
    (street, bot_id, action, amount, pot). Used by platform exports that log
    every action as an event."""
    hands = data.get("hands")
    if not isinstance(hands, list):
        return None
    out = []
    for h in hands:
        evs = h.get("events") or []
        if not any(e.get("bot_id") and e.get("action") for e in evs):
            return None
        players = list((h.get("final_stacks") or {}).keys())
        actions = [{
            "bot": e.get("bot_id"),
            "street": e.get("street") or "preflop",
            "action": e.get("action"),
            "amount": e.get("amount") or 0,
            "pot": e.get("pot") or 0,
        } for e in evs if e.get("action")]
        holes = {}
        for src in (h.get("all_hole_cards") or {}, h.get("revealed_cards") or {}):
            for b, cs in src.items():
                if isinstance(cs, list) and all(_valid_card(c) for c in cs):
                    holes.setdefault(b, cs)
        winners = [{"bot_id": w.get("bot_id"), "amount": w.get("amount", 0)}
                   for w in (h.get("winners") or [])]
        out.append(normalize_hand(players, holes, h.get("community_cards"),
                                  actions, winners, h.get("showdown")))
    return out


ADAPTERS = [adapt_action_events, adapt_holes_export]


def ingest_file(path):
    """Return list of normalized hands from one file, or [] if unrecognized."""
    try:
        with open(path) as f:
            data = json.load(f)
    except Exception:
        return [], "unreadable or not JSON"
    if isinstance(data, list):
        data = {"hands": data}
    for ad in ADAPTERS:
        try:
            hands = ad(data)
        except Exception:
            hands = None
        if hands:
            return hands, ad.__name__
    return [], "no adapter recognized the format"


def ingest_dir(root):
    """Ingest every .json file under root (recursively)."""
    all_hands = []
    report = []
    for dirpath, _dirs, files in os.walk(root):
        for fn in sorted(files):
            if not fn.endswith(".json"):
                continue
            path = os.path.join(dirpath, fn)
            hands, how = ingest_file(path)
            all_hands.extend(hands)
            report.append((path, len(hands), how))
    return all_hands, report
