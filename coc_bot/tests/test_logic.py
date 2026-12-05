import datetime as dt
import random

import armies
from ai_planner import MenuRow, extract_json, heuristic_plan, parse_plan
from config import Config, DEFAULT_CALIBRATION, ScheduleConfig
from control import StopRequested, StopToken
from geometry import MapGeometry
from human import Humanizer, SessionScheduler
from searcher import Loot, Thresholds, loot_qualifies
from upgrader import choose_upgrade

GEO = MapGeometry(DEFAULT_CALIBRATION["diamond"])
TH = Thresholds(200_000, 200_000, 1_000, 500_000)


# ---------------------------------------------------------------- loot rules
def test_loot_modes():
    rich = Loot(300_000, 250_000, 2_000)
    assert loot_qualifies(rich, TH, "each", 100)[0]
    assert loot_qualifies(rich, TH, "total", 100)[0]
    poor_gold = Loot(100_000, 450_000, 2_000)
    assert not loot_qualifies(poor_gold, TH, "each", 100)[0]
    assert loot_qualifies(poor_gold, TH, "any", 100)[0]
    assert loot_qualifies(poor_gold, TH, "total", 100)[0]       # 100k+450k+200k


def test_unknown_loot_never_qualifies():
    assert not loot_qualifies(Loot(None, 900_000, 0), TH, "total", 100)[0]
    assert not loot_qualifies(Loot(None, 900_000, 0), TH, "each", 100)[0]


def test_relax():
    r = TH.relaxed(0.5)
    assert r.min_total == 250_000 and r.min_gold == 100_000


# ---------------------------------------------------------------- armies
def test_plan_fill_never_exceeds_space():
    for th, comp in armies.FARMING_ARMIES.items():
        for free in (0, 1, 7, 33, 120, 240, 340):
            plan = armies.plan_fill(free, comp.troops, comp.filler_troop)
            used = sum(n * armies.housing(u) for u, n in plan.items())
            assert used <= free, (th, free, plan)
            if free >= 20:
                assert used >= free - 30, (th, free, plan)   # space actually used


def test_plan_fill_proportions():
    plan = armies.plan_fill(200, {"giant": 10, "archer": 50}, "archer")
    assert plan["giant"] == 20 and plan["archer"] == 100


def test_normalise_units():
    assert armies.normalise_unit("Wall Breakers") == "wall_breaker"
    assert armies.normalise_unit("P.E.K.K.A") == "pekka"
    assert armies.normalise_unit("E-Drag") == "electro_dragon"
    assert armies.normalise_unit("Archer Queen") == "archer_queen"
    assert armies.normalise_unit("Rage Spell") == "rage"
    assert armies.unit_kind("rage") == "spell" and armies.unit_kind("barbarian_king") == "hero"


def test_compositions_use_known_units():
    for comp in armies.FARMING_ARMIES.values():
        for u in comp.all_units() + [comp.filler_troop]:
            assert armies.housing(u) > 0, u


# ---------------------------------------------------------------- upgrades
ROWS = [
    MenuRow("Archer Tower", 150_000, "gold", 0.2, 0.5),
    MenuRow("Army Camp", 400_000, "elixir", 0.3, 0.5),
    MenuRow("Wall", 50_000, "gold", 0.4, 0.5),
    MenuRow("Barbarian King", 20_000, "dark", 0.5, 0.5),
    MenuRow("Laboratory", 900_000, "elixir", 0.6, 0.5),
    MenuRow("Gem Mine", 100, "gems", 0.7, 0.5),
]
RES = {"gold": 500_000, "elixir": 800_000, "dark": 50_000}
RESERVE = {"gold": 100_000, "elixir": 200_000, "dark": 5_000}
PRIO = Config().upgrade.priority


def test_priority_choice_respects_reserve():
    c = choose_upgrade(ROWS, RES, RESERVE, "priority", PRIO, ["Wall"], False)
    assert c.name == "Army Camp"           # Laboratory unaffordable with reserve


def test_cheapest_choice_and_exclusions():
    c = choose_upgrade(ROWS, RES, RESERVE, "cheapest", PRIO, ["Wall"], False)
    assert c.name == "Archer Tower"         # wall excluded, hero excluded, gems never
    c = choose_upgrade(ROWS, RES, RESERVE, "cheapest", PRIO, [], True)
    assert c.name == "Barbarian King"


def test_unknown_balance_never_spends():
    assert choose_upgrade(ROWS, {"gold": None, "elixir": None, "dark": None}, RESERVE,
                          "cheapest", PRIO, [], True) is None


# ---------------------------------------------------------------- geometry
def test_edge_points_outside_diamond():
    for edge in ("top_left", "top_right", "bottom_left", "bottom_right"):
        pts = GEO.edge_points(edge, 0.5, 0.6, 5)
        assert len(pts) == 5
        for p in pts:
            assert not GEO.contains(p), (edge, p)
        inner = GEO.inward_point(edge, 0.5, 0.3)
        assert GEO.contains(inner)


def test_nearest_edge():
    e, t = GEO.nearest_edge((0.30, 0.25))
    assert e == "top_left"
    e, t = GEO.nearest_edge((0.75, 0.75))
    assert e == "bottom_right"


# ---------------------------------------------------------------- AI plan parsing
def test_parse_plan_validates():
    data = {
        "summary": "go", "main_edge": "top_right",
        "steps": [
            {"unit": "Giants", "count": 99, "edge": "top_right", "edge_position": 3, "spread": 0.3},
            {"unit": "Dragon", "count": 5, "edge": "top_right"},              # not available
            {"unit": "Rage Spell", "count": 2, "edge": "none", "target_x": 500, "target_y": 400},
            {"unit": "giant", "count": 5, "edge": "bogus"},                   # nothing left
            {"unit": "BK", "count": 1, "edge": "top_right", "edge_position": 0.4},
        ],
        "target_storages": [{"type": "gold", "x": 600, "y": 300}, {"type": "x", "x": 1, "y": 1}],
        "bar_slots": [{"unit": "giant", "count": 12, "x": 100, "y": 930}],
    }
    plan = parse_plan(data, {"giant": 12, "rage": 2, "barbarian_king": 1})
    units = [s.unit for s in plan.steps]
    assert units == ["giant", "rage", "barbarian_king"]
    assert plan.steps[0].count == 12 and plan.steps[0].edge_position == 1.0
    assert plan.steps[1].target == (0.5, 0.4) and plan.steps[1].edge is None
    assert plan.target_storages == [("gold", 0.6, 0.3)]
    assert plan.bar_slots[0][:2] == ("giant", 12)


def test_extract_json_fenced():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('sure: {"a": 2} done') == {"a": 2}


def test_heuristic_plan_order():
    plan = heuristic_plan({"goblin": 30, "giant": 10, "wall_breaker": 4, "rage": 2, "barbarian_king": 1},
                          GEO, [("gold", 0.6, 0.6)])
    order = [s.unit for s in plan.steps]
    assert order.index("giant") < order.index("wall_breaker") < order.index("barbarian_king")
    assert order[-1] == "goblin"
    spell = next(s for s in plan.steps if s.unit == "rage")
    assert spell.target == (0.6, 0.6)


# ---------------------------------------------------------------- human / schedule
def test_jitter_bounds():
    h = Humanizer(Config().human, random.Random(1))
    for _ in range(500):
        x, y = h.jitter(100, 100, 6)
        assert abs(x - 100) <= 6 and abs(y - 100) <= 6


def test_scheduler_windows_and_breaks():
    s = SessionScheduler(ScheduleConfig(active_windows=["08:00-12:00", "22:00-02:00"],
                                        session_minutes=(30, 30), break_minutes=(10, 10),
                                        max_daily_hours=1), random.Random(0))
    day = dt.date(2026, 1, 5)
    at = lambda h, m=0: dt.datetime.combine(day, dt.time(h, m))  # noqa: E731
    assert s.in_active_window(at(9)) and s.in_active_window(at(23)) and s.in_active_window(at(1))
    assert not s.in_active_window(at(13))
    assert s.seconds_until_active(at(13)) == 9 * 3600
    s.start_session(at(9))
    assert not s.rest_needed(at(9, 10))[0]
    rest, secs, why = s.rest_needed(at(9, 31))
    assert rest and why == "scheduled break" and secs == 600
    for minute in range(0, 61, 5):
        s.tick(at(10, 0) + dt.timedelta(minutes=minute))
    assert s.daily_cap_reached(at(11))


def test_stop_token_file(tmp_path):
    t = StopToken(tmp_path / "STOP")
    assert not t.graceful
    (tmp_path / "STOP").write_text("graceful")
    assert t.graceful and not t.immediate
    (tmp_path / "STOP").write_text("now")
    try:
        t.check()
    except StopRequested:
        return
    raise AssertionError("expected StopRequested")


def test_edge_points_stay_in_safe_area():
    safe = (0.02, 0.1, 0.98, 0.8)
    for edge in ("bottom_left", "bottom_right", "top_left", "top_right"):
        for pos in (0.0, 0.5, 1.0):
            for p in GEO.edge_points(edge, pos, 0.8, 7, safe=safe):
                assert safe[0] <= p[0] <= safe[2] and safe[1] <= p[1] <= safe[3], (edge, pos, p)


def test_ai_planner_with_fake_client():
    import numpy as np
    from ai_planner import AIPlanner
    from config import AIConfig

    class FakeClient:
        available = True

        def generate_json(self, img, prompt, schema):
            assert "giant (troop): 10" in prompt and img.shape == (900, 1600, 3)
            return {"summary": "x", "main_edge": "top_left",
                    "steps": [{"unit": "giant", "count": 10, "edge": "top_left", "edge_position": 0.5}]}

    planner = AIPlanner(AIConfig(), client=FakeClient())
    plan = planner.plan_attack(np.zeros((900, 1600, 3), np.uint8), {"giant": 10}, 9, GEO)
    assert plan.source == "ai" and plan.steps[0].count == 10 and plan.main_edge == "top_left"
