"""Self-test for the recalibration pipeline: synthetic hands with known
behavioral tendencies must produce matching measurements."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from recalib.ingest import normalize_hand
from recalib.measure import action_frequencies, measure_all, is_scary_board
from recalib.report import build_report


def make_hand(actions, board=None, holes=None, showdown=True):
    return normalize_hand(
        players=["bot_a", "bot_b"],
        holes=holes or {},
        board=board or ["2c", "7d", "Jh", "4s", "9c"],
        actions=actions,
        winners=[{"bot_id": "bot_a", "amount": 1000}],
        showdown=showdown,
    )


def act(bot, street, action, amount=0, pot=1000):
    return {"bot": bot, "street": street, "action": action,
            "amount": amount, "pot": pot}


def test_action_frequencies_aggressive_bot():
    # bot_a raises constantly, bot_b mostly calls/checks
    hands = []
    for _ in range(50):
        hands.append(make_hand([
            act("bot_a", "flop", "raise", 600),
            act("bot_b", "flop", "call", 600),
            act("bot_a", "turn", "raise", 800),
            act("bot_b", "turn", "fold"),
        ]))
    rows = {r["bot"]: r for r in action_frequencies(hands)}
    assert rows["bot_a"]["aggression"] == 1.0
    assert rows["bot_b"]["raise_freq"] == 0.0
    assert rows["bot_b"]["ftb"] == 0.5  # faced two big bets: called one, folded one
    print("action frequencies ok")


def test_scary_board_detection():
    assert is_scary_board(["2h", "5h", "9h", "Jh", "3c"])   # four-flush
    assert is_scary_board(["5c", "6d", "7h", "8s", "2c"])   # four-straight
    assert not is_scary_board(["2c", "7d", "Jh", "4s", "9c"])
    assert not is_scary_board(["Ah", "Kh", "Qh", "2c", "3d"])  # only 3-flush
    print("scary board detection ok")


def test_bigbet_composition():
    # bettor shows down a full house every time -> 100% strong
    hands = []
    for _ in range(30):
        hands.append(make_hand(
            [act("bot_a", "river", "raise", 800, 1000),
             act("bot_b", "river", "call", 800)],
            board=["2c", "2d", "Jh", "Js", "9c"],
            holes={"bot_a": ["Jd", "Jc"], "bot_b": ["2h", "3h"]},
        ))
    meas = measure_all(hands)
    comp = meas["bigbet_composition"]
    assert comp["n"] == 30
    assert comp["overall"]["strong"] == 1.0
    print("bigbet composition ok")


def test_pipeline_end_to_end():
    hands = []
    for _ in range(20):
        hands.append(make_hand([
            act("bot_a", "flop", "raise", 600),
            act("bot_b", "flop", "call", 600),
            act("bot_a", "turn", "check"),
            act("bot_b", "turn", "check"),
        ]))
    meas = measure_all(hands)
    text, rows = build_report(meas, {"BLUFF_FREQ_HU": 0.6, "PRIOR_AGGR": 0.2,
                                     "PRIOR_RF": 0.1, "PRIOR_FTB": 0.42})
    assert "calibration" in text.lower()
    print("end-to-end report ok")


def test_repricing_and_allin_edge_cases():
    from recalib.measure import fold_to_bigbet, bigbet_composition, reconstruct_actions

    # short reraise never reduces the price: carol still faces the qualifying
    # wager, so her fold counts as a big-bet fold (bob's continuation too)
    h = normalize_hand(["alice", "bob", "carol"], {}, ["2c", "7d", "Jh", "4s", "9c"], [
        act("alice", "flop", "raise", 300, 800),
        act("bob", "flop", "all_in", 320, 1120),
        act("carol", "flop", "fold", 0, 1120),
    ], [], True)
    r = fold_to_bigbet([h])
    assert r["n"] == 2 and r["ftb_bigbet"] == 0.5, r

    # big reraise re-pends: carol now faces a big bet and her fold counts
    h2 = normalize_hand(["alice", "bob", "carol"], {}, ["2c", "7d", "Jh", "4s", "9c"], [
        act("alice", "flop", "raise", 300, 800),
        act("bob", "flop", "all_in", 800, 1600),
        act("carol", "flop", "fold", 0, 1600),
    ], [], True)
    r2 = fold_to_bigbet([h2])
    assert r2["n"] == 2 and r2["ftb_bigbet"] == 0.5, r2

    # exact all-in call is not aggression -> not a big bettor
    h3 = make_hand(
        [act("alice", "flop", "raise", 300, 500),
         act("bob", "flop", "all_in", 300, 800)],
        board=["2c", "2d", "Jh", "Js", "9c"],
        holes={"alice": ["Ah", "Kh"], "bob": ["2h", "3h"]})
    rec = reconstruct_actions(h3)
    assert rec[1]["is_aggression"] is False
    assert bigbet_composition([h3])["n"] == 1  # only alice

    # all-in raise IS aggression
    h4 = make_hand(
        [act("alice", "flop", "raise", 300, 500),
         act("bob", "flop", "all_in", 800, 1300)],
        board=["2c", "2d", "Jh", "Js", "9c"],
        holes={"alice": ["Ah", "Kh"], "bob": ["2h", "3h"]})
    assert bigbet_composition([h4])["n"] == 2

    # pot offset recovery when blinds absent but snapshots consistent
    rec2 = reconstruct_actions(h)
    assert rec2[0]["pre_pot"] == 500 and rec2[1]["pre_pot"] == 800

    # pre-action snapshots must NOT produce a negative "correction":
    # seven-handed, both blinds recorded, equal limps — offset stays 0
    preflop = [
        act("sb", "preflop", "small_blind", 50, 150),
        act("bb", "preflop", "big_blind", 100, 150),
    ]
    for i in range(5):
        preflop.append(act("limp%d" % i, "preflop", "call", 100, 150 + 100 * (i + 1)))
    hh = normalize_hand(["sb", "bb"] + ["limp%d" % i for i in range(5)], {},
                        ["2c", "7d", "Jh", "4s", "9c"], preflop + [
        act("sb", "preflop", "call", 50, 700),   # engine records chips paid: 100 total - 50 posted
        act("bb", "preflop", "check", 0, 700),
    ], [], True)
    rec3 = reconstruct_actions(hh)
    blinds_full_pot = 150 + 500 + 50  # blinds + 5 limps + sb completion
    bb_check = [r for r in rec3 if r["bot"] == "bb" and r["action"] == "check"][0]
    assert bb_check["pre_pot"] == blinds_full_pot, bb_check

    # missing roster: actors still counted
    h5 = normalize_hand([], {}, ["2c", "7d", "Jh", "4s", "9c"], [
        act("alice", "flop", "raise", 600, 1200),
        act("bob", "flop", "fold", 0, 1200),
    ], [], True)
    r5 = fold_to_bigbet([h5])
    assert r5["n"] == 1 and r5["ftb_bigbet"] == 1.0, r5
    print("repricing / all-in / offset / roster edge cases ok")


if __name__ == "__main__":
    test_action_frequencies_aggressive_bot()
    test_scary_board_detection()
    test_bigbet_composition()
    test_pipeline_end_to_end()
    test_repricing_and_allin_edge_cases()
    print("all recalib tests passed")
