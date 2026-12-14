"""Behavioral tests for the rebuilt fullhouse_bot.

The bot's architecture (range-based equity, opponent archetypes, commitment
gates) is intentionally internal; these tests pin the public contract:
valid actions in valid spots, disciplined folds with weak hands, and correct
handling of degenerate inputs.
"""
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


def _valid_actions(state):
    actions = {"fold", "check", "call"}
    if state.get("min_raise_to", 0) <= state.get("your_stack", 0):
        actions.add("raise")
    if state.get("your_stack", 0) > 0:
        actions.add("all_in")
    return actions


def test_warmup():
    assert bot.decide({"type": "warmup"}) == {"action": "fold"}


@pytest.mark.parametrize(("can_check", "action"), [(True, "check"), (False, "fold")])
def test_safe_fallback(monkeypatch, can_check, action):
    def fail(state, t0):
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
    decision = bot.decide(state)
    assert decision["action"] in _valid_actions(state)


def test_decide_never_returns_invalid_action_across_positions():
    engine = PokerEngine("positions", ["a", "b", "c", "d", "e", "f"], dealer_seat=2, seed=3)
    for i in range(6):
        state = engine.start_hand()
        if state.get("seat_to_act") != 0:
            break
        decision = bot.decide(state)
        assert decision["action"] in _valid_actions(state)


def test_river_folds_weak_hand_to_large_bet():
    state = _river(["2c", "3d"], ["As", "8h", "Kd", "5d", "Jc"], bet=600, pot=900)
    assert bot.decide(state) == {"action": "fold"}


@pytest.mark.parametrize("cards", [["2c", "3d"], ["2c", "5d"]])
def test_river_bluffs_low_showdown_value_heads_up(cards):
    state = _river(cards, ["As", "8h", "Kd", "5s", "Jc"], pot=1000)
    assert bot.decide(state) == {"action": "raise", "amount": 330}


def test_river_keeps_showdown_value_with_second_pair():
    state = _river(["Kh", "3s"], ["As", "8h", "Kd", "5s", "Jc"], pot=1000)
    state["players"].append(_player(2, state="folded"))
    assert bot.decide(state) == {"action": "check"}


def test_river_bluff_respects_minimum_bet_and_both_stacks():
    state = _river(["2c", "3d"], ["As", "8h", "Kd", "5s", "Jc"], pot=200)
    assert bot.decide(state) == {"action": "raise", "amount": 100}
    # Nominal third-pot size fits, but the minimum legal bet exceeds the cap.
    state["players"][1]["stack"] = 600
    assert bot.decide(state) == {"action": "check"}
    state["players"][1]["stack"] = 9900
    state["your_stack"] = state["players"][0]["stack"] = 600
    assert bot.decide(state) == {"action": "check"}


def test_no_river_bluff_multiway_or_against_calling_station():
    state = _river(["2c", "3d"], ["As", "8h", "Kd", "5s", "Jc"])
    state["players"].append(_player(2))
    assert bot.decide(state) == {"action": "check"}
    state["players"].pop()
    state["match_action_log"] = [
        {"bot_id": "seat-1", "hand_num": i, "action": "call"} for i in range(24)
    ]
    assert bot.decide(state) == {"action": "check"}


def test_river_nuts_raises_or_bets():
    # royal flush board in hand: must put in chips when checked to or facing small bet
    state = _river(["As", "Ks"], ["Qs", "Js", "Ts", "4d", "5c"], pot=150)
    decision = bot.decide(state)
    assert decision["action"] in ("raise", "all_in")
    if decision["action"] == "raise":
        assert decision["amount"] >= state["min_raise_to"]


def test_short_stack_can_commit():
    state = _river(["As", "Ks"], ["Qs", "Js", "Ts", "4d", "5c"], stack=80, bet=200)
    decision = bot.decide(state)
    assert decision["action"] in ("call", "all_in")


def test_checks_nuts_when_only_opponent_is_already_all_in():
    state = _river(["As", "Ks"], ["Qs", "Js", "Ts", "4d", "5c"])
    state["players"][1] = _player(1, stack=0, state="all_in")
    assert bot.decide(state) == {"action": "check"}


def test_marginal_two_pair_folds_to_big_pressure_on_paired_board():
    # aces-up built from one hole card + board pair: strong-looking but
    # dominated by every boat/trips combination — must not stack off
    state = _river(["Ad", "Qh"], ["Ks", "Kc", "Jd", "Ac", "5s"], bet=2500, pot=3000)
    assert bot.decide(state) == {"action": "fold"}


def test_genuine_two_pair_is_stronger_than_board_dominated():
    weak_cat, _ = bot.made_category(["9s", "9c"], ["Qc", "Qh", "6d", "3h", "Js"])
    strong_cat, _ = bot.made_category(["Kd", "Js"], ["Ks", "Jc", "7d", "2h", "5s"])
    assert weak_cat < strong_cat


def test_nutness_orders_flush_strength():
    board = ["2s", "5s", "9s", "Kd", "Qc"]
    nut = bot.nutness(["As", "3s"], board, bot.HC_FLUSH)
    low = bot.nutness(["Ts", "8s"], board, bot.HC_FLUSH)
    assert nut > low


def test_decide_is_deterministic_per_situation():
    state = _river(["Ah", "Qh"], ["Ks", "Kc", "Jd", "Ac", "5s"], bet=300, pot=900)
    first = bot.decide(dict(state, hand_id="h1"))
    second = bot.decide(dict(state, hand_id="h1"))
    assert first == second


def test_calls_oversized_bet_with_guaranteed_chop():
    # villain bets 3000 into 400 but the bot has only 100 left: the call costs
    # 100 and the unmatched 2900 is never contested, so a guaranteed chop is a
    # profitable call even though the nominal price is huge
    state = _river(["2c", "3d"], ["5s", "6h", "7d", "8c", "9h"], stack=100, bet=3000, pot=3400)
    assert bot.decide(state) == {"action": "call"}


def test_strong_draw_requires_hole_ownership():
    """Draws the board supplies on its own belong to everyone: they are not
    semi-bluffing assets for the opponent (Devin Review on PR #4)."""
    import eval7
    c = lambda ss: [eval7.Card(s) for s in ss]
    f = bot._combo_has_strong_draw
    # board-only flush draw: four clubs on the board, none in the hole
    assert not f(c(["Ah", "Qd"]), c(["Kc", "8c", "4c", "2c"]))
    # real flush draw: hole card of the suit
    assert f(c(["Ac", "Qd"]), c(["Kc", "8c", "4c", "2d"]))
    # board-owned straight run shared by everyone
    assert not f(c(["2c", "2d"]), c(["5h", "6c", "7d", "8s"]))
    # ace-boundary four-runs complete with one rank only: gutshots, not strong draws
    assert not f(c(["As", "6s"]), c(["Ks", "4c", "3d", "2h"]))
    # positive controls: two-ended straight draws the hole cards contribute to
    assert f(c(["4s", "5d"]), c(["6h", "7c", "Qd", "2s"]))
    assert f(c(["Ts", "9d"]), c(["8h", "7c", "2d", "3s"]))


def test_scary_texture_includes_ace_boundary_runs():
    """A-2-3-4 and J-Q-K-A boards are dangerous textures even though the
    straight completes with one rank only — texture is about how easily
    opponents can already hold it (Devin Review on PR #4). Mixed suits so
    the flush check cannot mask a regression."""
    import eval7
    c = lambda ss: [eval7.Card(s) for s in ss]
    f = bot._board_scary_texture
    assert f(c(["Ah", "2d", "3c", "4s"]))
    assert f(c(["Jh", "Qd", "Kc", "As"]))
    assert f(c(["5h", "6d", "7c", "8s"]))
    assert not f(c(["Ah", "2d", "3c", "5s"]))
    assert not f(c(["Th", "Qd", "Kc", "As"]))
