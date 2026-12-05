from random import Random

import pytest

from bots.fullhouse_bot import bot
from engine.game import PokerEngine


def _player(seat, stack=9900, bet=0, state="active"):
    return {
        "seat": seat, "bot_id": f"seat-{seat}", "stack": stack,
        "bet_this_street": bet, "state": state, "is_all_in": state == "all_in",
        "is_folded": state == "folded",
    }


def _river(cards, board, *, stack=9900, bet=0, pot=800):
    return {
        "type": "action_request", "street": "river", "seat_to_act": 0,
        "your_cards": cards, "community_cards": board, "pot": pot,
        "your_stack": stack, "your_bet_this_street": 0, "current_bet": bet,
        "amount_owed": bet, "can_check": bet == 0, "min_raise_to": max(100, bet * 2),
        "players": [_player(0, stack), _player(1, bet=bet)],
        "action_log": [{"seat": 0, "action": "small_blind", "amount": 50},
                       {"seat": 1, "action": "big_blind", "amount": 100}]
        + ([{"seat": 1, "action": "raise", "amount": bet}] if bet else []),
    }


def test_warmup():
    assert bot.decide({"type": "warmup"}) == {"action": "fold"}


@pytest.mark.parametrize(("can_check", "action"), [(True, "check"), (False, "fold")])
def test_safe_fallback(monkeypatch, can_check, action):
    def fail(state):
        raise RuntimeError("decision failed")

    monkeypatch.setattr(bot, "_decide", fail)
    assert bot.decide({"type": "action_request", "can_check": can_check}) == {"action": action}


def test_ignores_malformed_opponent_history():
    state = PokerEngine("history", ["a", "b"], dealer_seat=0, seed=1).start_hand()
    state["your_cards"] = ["As", "Ad"]
    state["match_action_log"] = [
        None,
        {"bot_id": "b", "action": ["raise"]},
        {"bot_id": "b", "action": {"action": "raise"}},
        {"bot_id": ["b"], "action": "raise"},
        {"bot_id": "b", "action": " Raise "},
    ]
    assert bot._aggression(state, [state["players"][1]]) == {1: 3 / 11}
    assert bot.decide(state)["action"] == "raise"


def test_position_uses_blinds_instead_of_absolute_seat():
    engine = PokerEngine("position", ["a", "b", "c", "d", "e", "f"], dealer_seat=4, seed=1)
    state = engine.start_hand()
    state["your_cards"] = ["Kc", "9d"]
    assert state["seat_to_act"] == 1
    assert bot.decide(state) == {"action": "fold"}
    for _ in range(3):
        state = engine.apply_action(state["seat_to_act"], {"action": "fold"})
    assert state["seat_to_act"] == 4
    state["your_cards"] = ["Kc", "9d"]
    action = bot.decide(state)
    assert action["action"] == "raise"
    assert state["min_raise_to"] <= action["amount"] < state["your_stack"]


def test_heads_up_position_reverses_postflop():
    engine = PokerEngine("heads-up", ["a", "b"], dealer_seat=1, seed=1)
    state = engine.start_hand()
    assert bot._position(state, [state["players"][0]], preflop=True) == 0
    assert bot._position(state, [state["players"][0]], preflop=False) == 1


def test_river_folds_weak_hand_to_large_bet():
    state = _river(["2c", "3d"], ["As", "8h", "Kd", "5d", "Jc"], bet=600, pot=900)
    assert bot.decide(state) == {"action": "fold"}


def test_river_value_bet_respects_minimum_raise():
    state = _river(["As", "Ks"], ["Qs", "Js", "Ts", "4d", "5c"], pot=150)
    assert bot.decide(state) == {"action": "raise", "amount": 100}


def test_short_stack_calls_instead_of_raising_when_unable_to_cover():
    state = _river(["As", "Ks"], ["Qs", "Js", "Ts", "4d", "5c"], stack=80, bet=200)
    assert bot.decide(state) == {"action": "call"}


def test_checks_nuts_when_only_opponent_is_already_all_in():
    state = _river(["As", "Ks"], ["Qs", "Js", "Ts", "4d", "5c"])
    state["players"][1] = _player(1, stack=0, state="all_in")
    assert bot.decide(state) == {"action": "check"}


def test_equity_splits_a_shared_nut_board_multiway():
    assert bot._equity(
        ["2c", "3d"], ["As", "Ks", "Qs", "Js", "Ts"], [0, 0, 0], Random(1)
    ) == 0.25


@pytest.mark.parametrize(("board", "weak", "strong"), [
    (["As", "Ad", "Ah"], ["2c", "3d"], ["Kc", "Kd"]),
    (["As", "Ad", "Ah", "Kd", "Ks"], ["2c", "3d"], ["Ac", "3c"]),
    (["As", "Ad", "Ah", "Ac"], ["2c", "3d"], ["Kc", "3c"]),
    (["2s", "4s", "6s", "8s", "Ts"], ["2c", "3d"], ["As", "3c"]),
])
def test_range_weight_rewards_improving_a_strong_board(board, weak, strong):
    ranks = {bot.RANK[c] for c in board}
    score = bot.eval7.evaluate([bot.CARDS[c] for c in board])
    weak_weight = bot._made_weight(weak, board, ranks, score)
    strong_weight = bot._made_weight(strong, board, ranks, score)
    assert weak_weight < strong_weight
