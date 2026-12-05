"""
armies.py - unit data and curated farming armies per Town Hall.

The compositions are *starting points* for loot farming (storage-focused,
forgiving to deploy). Counts are given for a nominal camp size; the trainer
scales them to whatever free housing space it reads on screen, and fills any
remainder with the composition's filler unit.

Override a composition from config.py:
    cfg.army.composition = {"troops": {"giant": 10, "wizard": 12, "goblin": 40},
                            "spells": {"healing": 2, "rage": 2},
                            "siege": {}, "filler_troop": "goblin"}

Unit keys are lower_snake_case; templates are named train_<key>.png (training
screen icon) and bar_<key>.png (battle bar icon).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- #
# Unit data: key -> (display name, housing space)
# --------------------------------------------------------------------------- #
TROOPS: dict[str, tuple[str, int]] = {
    "barbarian": ("Barbarian", 1), "archer": ("Archer", 1), "giant": ("Giant", 5),
    "goblin": ("Goblin", 1), "wall_breaker": ("Wall Breaker", 2), "balloon": ("Balloon", 5),
    "wizard": ("Wizard", 4), "healer": ("Healer", 14), "dragon": ("Dragon", 20),
    "pekka": ("P.E.K.K.A", 25), "baby_dragon": ("Baby Dragon", 10), "miner": ("Miner", 6),
    "electro_dragon": ("Electro Dragon", 30), "yeti": ("Yeti", 18),
    "dragon_rider": ("Dragon Rider", 25), "electro_titan": ("Electro Titan", 32),
    "root_rider": ("Root Rider", 20), "thrower": ("Thrower", 16),
    "minion": ("Minion", 2), "hog_rider": ("Hog Rider", 5), "valkyrie": ("Valkyrie", 8),
    "golem": ("Golem", 30), "witch": ("Witch", 12), "lava_hound": ("Lava Hound", 30),
    "bowler": ("Bowler", 6), "ice_golem": ("Ice Golem", 15), "headhunter": ("Headhunter", 6),
    "apprentice_warden": ("Apprentice Warden", 20), "druid": ("Druid", 16),
    # super troops (must be boosted in-game; the bot never boosts)
    "super_barbarian": ("Super Barbarian", 5), "sneaky_goblin": ("Sneaky Goblin", 3),
    "super_wall_breaker": ("Super Wall Breaker", 8), "super_giant": ("Super Giant", 10),
    "rocket_balloon": ("Rocket Balloon", 8), "super_archer": ("Super Archer", 12),
    "super_wizard": ("Super Wizard", 10), "inferno_dragon": ("Inferno Dragon", 15),
    "super_minion": ("Super Minion", 12), "super_valkyrie": ("Super Valkyrie", 20),
    "super_witch": ("Super Witch", 40), "ice_hound": ("Ice Hound", 40),
    "super_bowler": ("Super Bowler", 30), "super_dragon": ("Super Dragon", 40),
    "super_miner": ("Super Miner", 24), "super_hog_rider": ("Super Hog Rider", 12),
}

SPELLS: dict[str, tuple[str, int]] = {
    "lightning": ("Lightning Spell", 1), "healing": ("Healing Spell", 2),
    "rage": ("Rage Spell", 2), "jump": ("Jump Spell", 2), "freeze": ("Freeze Spell", 1),
    "clone": ("Clone Spell", 3), "invisibility": ("Invisibility Spell", 1),
    "recall": ("Recall Spell", 2), "revive": ("Revive Spell", 2),
    "poison": ("Poison Spell", 1), "earthquake": ("Earthquake Spell", 1),
    "haste": ("Haste Spell", 1), "skeleton": ("Skeleton Spell", 1),
    "bat": ("Bat Spell", 1), "overgrowth": ("Overgrowth Spell", 2),
}

SIEGE: dict[str, tuple[str, int]] = {
    "wall_wrecker": ("Wall Wrecker", 1), "battle_blimp": ("Battle Blimp", 1),
    "stone_slammer": ("Stone Slammer", 1), "siege_barracks": ("Siege Barracks", 1),
    "log_launcher": ("Log Launcher", 1), "flame_flinger": ("Flame Flinger", 1),
    "battle_drill": ("Battle Drill", 1), "troop_launcher": ("Troop Launcher", 1),
}

HEROES: dict[str, str] = {
    "barbarian_king": "Barbarian King", "archer_queen": "Archer Queen",
    "minion_prince": "Minion Prince", "grand_warden": "Grand Warden",
    "royal_champion": "Royal Champion",
}

# Town Hall at which each hero becomes available (edit if your game differs).
HERO_UNLOCK_TH = {"barbarian_king": 7, "archer_queen": 9, "minion_prince": 9,
                  "grand_warden": 11, "royal_champion": 13}

# Approximate gold cost of one "Next" per Town Hall (only used to protect the
# gold reserve while searching; set cfg.search.next_cost_gold to override).
NEXT_COST_GOLD = {1: 10, 2: 30, 3: 50, 4: 75, 5: 110, 6: 170, 7: 250, 8: 380, 9: 580,
                  10: 750, 11: 900, 12: 1000, 13: 1100, 14: 1200, 15: 1300, 16: 1400, 17: 1500}

_ALIASES = {
    "barb": "barbarian", "barbs": "barbarian", "arch": "archer", "archers": "archer",
    "gob": "goblin", "goblins": "goblin", "wb": "wall_breaker", "wallbreaker": "wall_breaker",
    "loon": "balloon", "loons": "balloon", "wiz": "wizard", "drag": "dragon",
    "p_e_k_k_a": "pekka", "baby_drag": "baby_dragon", "edrag": "electro_dragon",
    "e_drag": "electro_dragon", "hog": "hog_rider", "hogs": "hog_rider", "valk": "valkyrie",
    "lava": "lava_hound", "et": "electro_titan",
    "heal": "healing", "healing_spell": "healing", "lightning_spell": "lightning",
    "rage_spell": "rage", "freeze_spell": "freeze", "jump_spell": "jump", "haste_spell": "haste",
    "poison_spell": "poison", "earthquake_spell": "earthquake", "eq": "earthquake",
    "bk": "barbarian_king", "king": "barbarian_king", "aq": "archer_queen", "queen": "archer_queen",
    "mp": "minion_prince", "prince": "minion_prince", "gw": "grand_warden", "warden": "grand_warden",
    "rc": "royal_champion", "champion": "royal_champion",
    "ww": "wall_wrecker", "blimp": "battle_blimp", "slammer": "stone_slammer",
    "sb": "siege_barracks", "ll": "log_launcher",
}


def normalise_unit(name: str) -> str:
    key = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    if key in _ALIASES:
        return _ALIASES[key]
    if key.endswith("s") and key[:-1] in TROOPS:
        return key[:-1]
    for table in (TROOPS, SPELLS, SIEGE):
        for k, (display, _) in table.items():
            if re.sub(r"[^a-z0-9]+", "_", display.lower()).strip("_") == key:
                return k
    if key in HEROES:
        return key
    for k, display in HEROES.items():
        if re.sub(r"[^a-z0-9]+", "_", display.lower()) == key:
            return k
    return key


def unit_kind(key: str) -> str:
    if key in TROOPS:
        return "troop"
    if key in SPELLS:
        return "spell"
    if key in SIEGE:
        return "siege"
    if key in HEROES:
        return "hero"
    return "unknown"


def housing(key: str) -> int:
    for table in (TROOPS, SPELLS, SIEGE):
        if key in table:
            return table[key][1]
    return 0


def display_name(key: str) -> str:
    for table in (TROOPS, SPELLS, SIEGE):
        if key in table:
            return table[key][0]
    return HEROES.get(key, key)


# --------------------------------------------------------------------------- #
# Compositions
# --------------------------------------------------------------------------- #
@dataclass
class ArmyComp:
    troops: dict[str, int]
    spells: dict[str, int] = field(default_factory=dict)
    siege: dict[str, int] = field(default_factory=dict)
    filler_troop: str = "archer"
    filler_spell: str | None = None
    note: str = ""

    def all_units(self) -> list[str]:
        return list(self.troops) + list(self.spells) + list(self.siege)


FARMING_ARMIES: dict[int, ArmyComp] = {
    1: ArmyComp({"barbarian": 20}, filler_troop="barbarian", note="Barbarians"),
    2: ArmyComp({"barbarian": 14, "archer": 16}, note="Barch"),
    3: ArmyComp({"barbarian": 25, "archer": 35, "giant": 2}, note="Barch + tank giants"),
    4: ArmyComp({"barbarian": 28, "archer": 36, "goblin": 8, "wall_breaker": 2}, note="Barch + goblins"),
    5: ArmyComp({"giant": 6, "barbarian": 30, "archer": 50, "goblin": 10, "wall_breaker": 4},
                {"lightning": 2}, note="Giant-Barch-Goblin"),
    6: ArmyComp({"giant": 8, "wizard": 8, "barbarian": 20, "archer": 30, "wall_breaker": 4},
                {"healing": 2}, note="GiWi + Barch"),
    7: ArmyComp({"giant": 10, "wizard": 10, "archer": 40, "goblin": 20, "wall_breaker": 6},
                {"healing": 2, "rage": 1}, note="GiWi + goblins on storages"),
    8: ArmyComp({"giant": 12, "wizard": 12, "goblin": 30, "wall_breaker": 8, "archer": 30},
                {"healing": 2, "rage": 2}, note="GiWiGob"),
    9: ArmyComp({"giant": 12, "wizard": 14, "goblin": 30, "wall_breaker": 8, "archer": 30},
                {"rage": 2, "healing": 2, "jump": 1}, note="GiWiGob + jump"),
    10: ArmyComp({"giant": 14, "wizard": 16, "goblin": 30, "wall_breaker": 10, "archer": 20},
                 {"rage": 2, "healing": 2, "freeze": 1, "haste": 1}, note="GiWiGob"),
    11: ArmyComp({"electro_dragon": 6, "balloon": 10, "baby_dragon": 3},
                 {"rage": 3, "freeze": 2, "lightning": 1}, filler_troop="balloon",
                 note="E-Drag + loons (one-side spam)"),
    12: ArmyComp({"electro_dragon": 7, "balloon": 10, "baby_dragon": 3},
                 {"rage": 3, "freeze": 2, "haste": 1}, {"stone_slammer": 1},
                 filler_troop="balloon", note="E-Drag + loons + Stone Slammer"),
    13: ArmyComp({"electro_dragon": 7, "balloon": 10, "baby_dragon": 4},
                 {"rage": 3, "freeze": 3, "haste": 2}, {"stone_slammer": 1},
                 filler_troop="balloon", note="E-Drag + loons"),
    14: ArmyComp({"electro_dragon": 7, "balloon": 10, "baby_dragon": 4},
                 {"rage": 3, "freeze": 3, "haste": 2}, {"stone_slammer": 1},
                 filler_troop="balloon", note="E-Drag + loons"),
}
for _th in (15, 16, 17):
    FARMING_ARMIES[_th] = ArmyComp({"electro_dragon": 8, "balloon": 12, "baby_dragon": 2},
                                   {"rage": 3, "freeze": 3, "haste": 2}, {"stone_slammer": 1},
                                   filler_troop="balloon", note="E-Drag + loons")


def get_composition(th: int, override: dict | None = None) -> ArmyComp:
    if override:
        troops = {normalise_unit(k): int(v) for k, v in override.get("troops", {}).items()}
        spells = {normalise_unit(k): int(v) for k, v in override.get("spells", {}).items()}
        siege = {normalise_unit(k): int(v) for k, v in override.get("siege", {}).items()}
        filler = normalise_unit(override.get("filler_troop") or next(iter(troops), "archer"))
        fs = override.get("filler_spell")
        return ArmyComp(troops, spells, siege, filler, normalise_unit(fs) if fs else None, "custom")
    return FARMING_ARMIES[max(1, min(17, th))]


def heroes_for_th(th: int) -> list[str]:
    return [h for h, t in HERO_UNLOCK_TH.items() if th >= t]


def next_cost(th: int) -> int:
    return NEXT_COST_GOLD.get(max(1, min(17, th)), 1000)


def plan_fill(free_space: int, comp: dict[str, int], filler: str | None) -> dict[str, int]:
    """Split `free_space` housing among units in the proportions of `comp`.

    Each unit gets floor(count * free/total); the remainder is filled with the
    filler unit, then with any smaller unit that still fits. Never exceeds
    free_space.
    """
    comp = {k: v for k, v in comp.items() if v > 0 and housing(k) > 0}
    if free_space <= 0 or not comp:
        return {}
    total = sum(c * housing(k) for k, c in comp.items())
    scale = free_space / total
    out = {k: int(math.floor(c * scale)) for k, c in comp.items()}
    used = sum(n * housing(k) for k, n in out.items())
    left = free_space - used
    if filler and housing(filler) > 0 and left >= housing(filler):
        n = left // housing(filler)
        out[filler] = out.get(filler, 0) + n
        left -= n * housing(filler)
    # squeeze the rest with the smallest units of the composition
    for k in sorted(comp, key=housing):
        h = housing(k)
        if left >= h:
            n = left // h
            out[k] = out.get(k, 0) + n
            left -= n * h
    return {k: n for k, n in out.items() if n > 0}
