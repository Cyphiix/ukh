"""
templates_spec.py - every reference image the bot uses, where to find it on
screen, and which feature needs it. Used by the template helper and checks.

`group`  : core / safety / upgrade / train / attack / recovery / optional
`where`  : what to have on screen before capturing
`crop`   : what exactly to select
"""
from __future__ import annotations

from dataclasses import dataclass

import armies


@dataclass(frozen=True)
class TemplateSpec:
    name: str
    group: str
    where: str
    crop: str
    required: bool = True
    threshold: float | None = None


CORE = [
    TemplateSpec("home_attack_button", "core", "Home village",
                 "The 'Attack!' button (bottom-left). This also tells the bot it is at home."),
    TemplateSpec("find_match", "core", "Tap Attack! -> multiplayer window",
                 "The 'Find a Match' button (crop the text area, not the gold cost)."),
    TemplateSpec("next_button", "core", "Scouting an enemy base",
                 "The 'Next' button (bottom-right) - crop the word 'Next' only, not the gold cost."),
    TemplateSpec("end_battle", "core", "Scouting or during a battle",
                 "The red 'End Battle' / 'Surrender' button (bottom-left)."),
    TemplateSpec("return_home", "core", "Battle results screen", "The 'Return Home' button."),
    TemplateSpec("close_x", "core", "Any window (e.g. Army or Shop)", "The red close 'X' in the window corner."),
    TemplateSpec("army_button", "core", "Home village", "The Army/Train button (bottom-left, near Attack!)."),
    TemplateSpec("surrender_confirm", "core", "Battle -> tap End Battle after deploying one troop",
                 "The 'Okay' button in the surrender confirmation.", required=False),
    TemplateSpec("attack_confirm", "core", "After 'Find a Match' (only if your version shows an extra army screen)",
                 "The extra 'Attack!' confirm button.", required=False),
]

SAFETY = [
    TemplateSpec("gem_icon", "safety", "Any gem price, e.g. Shop -> Treasure, or a 'finish now' button",
                 "JUST the small green gem icon next to a gem price (tight crop). REQUIRED - "
                 "without it the bot refuses to upgrade or train. Add variants (__2, __3) from "
                 "other buttons/sizes.", threshold=0.72),
    TemplateSpec("gem_dialog", "safety",
                 "Tap an upgrade you cannot afford -> 'missing resources' popup (then close it!)",
                 "The title/text of the 'Get missing resources for gems?' popup.", required=False),
]

UPGRADE = [
    TemplateSpec("builder_menu_button", "upgrade", "Home village",
                 "The builder icon at the top centre (left of the 'x/y' counter).", required=False),
    TemplateSpec("upgrade_button", "upgrade", "Tap any building",
                 "The 'Upgrade' button in the row of buttons that appears at the bottom."),
    TemplateSpec("icon_gold", "upgrade", "Builder menu (tap the builder counter)",
                 "A small gold coin icon next to a gold price. Also used to verify confirm buttons."),
    TemplateSpec("icon_elixir", "upgrade", "Builder menu", "A small pink elixir drop next to an elixir price."),
    TemplateSpec("icon_dark", "upgrade", "Builder menu", "A small dark-elixir drop next to a dark price.",
                 required=False),
]

TRAIN = [
    TemplateSpec("train_troops_tab", "train", "Army window", "The 'Train Troops' tab."),
    TemplateSpec("brew_spells_tab", "train", "Army window", "The 'Brew Spells' tab.", required=False),
    TemplateSpec("siege_tab", "train", "Army window", "The 'Siege Machines' tab.", required=False),
    TemplateSpec("quick_train_tab", "train", "Army window", "The 'Quick Train' tab (for mode=quick_train).",
                 required=False),
    TemplateSpec("quick_train_button", "train", "Army window -> Quick Train",
                 "One green 'Train' button next to a saved army.", required=False),
]

RECOVERY = [
    TemplateSpec("reload_button", "recovery", "Connection lost / 'Anyone there?' popup",
                 "The 'Reload Game' / 'Reload' button.", required=False),
    TemplateSpec("try_again", "recovery", "Network error popup", "The 'Try Again' button.", required=False),
    TemplateSpec("anyone_there", "recovery", "Leave the game idle until 'Anyone there?' appears",
                 "The 'Anyone there?' text.", required=False),
    TemplateSpec("connection_lost", "recovery", "Connection lost popup", "Its title text.", required=False),
    TemplateSpec("another_device", "recovery", "Open the village on another device",
                 "The 'connected from another device' text.", required=False),
    TemplateSpec("maintenance", "recovery", "Maintenance break screen", "The 'Maintenance break' text.",
                 required=False),
    TemplateSpec("okay_button", "recovery", "Any popup with 'Okay'", "The 'Okay' button.", required=False),
]

ATTACK_OPTIONAL = [
    TemplateSpec("storage_gold", "attack", "Scouting a base", "A gold storage (helps the heuristic planner).",
                 required=False, threshold=0.7),
    TemplateSpec("storage_elixir", "attack", "Scouting a base", "An elixir storage.", required=False, threshold=0.7),
    TemplateSpec("storage_dark", "attack", "Scouting a base", "The dark elixir storage.", required=False,
                 threshold=0.7),
]


def unit_specs(units: list[str], heroes: list[str]) -> list[TemplateSpec]:
    out = []
    for u in units:
        out.append(TemplateSpec(f"train_{u}", "train", "Army window -> the matching tab",
                                f"The {armies.display_name(u)} icon in the training grid (no counters).",
                                required=False))
        out.append(TemplateSpec(f"bar_{u}", "attack", "Scouting screen (bottom troop bar)",
                                f"The {armies.display_name(u)} portrait in the bar - crop BELOW the 'x12' count.",
                                required=False))
    for h in heroes:
        out.append(TemplateSpec(f"bar_{h}", "attack", "Scouting screen (bottom troop bar)",
                                f"The {armies.display_name(h)} portrait in the bar.", required=False))
    return out


def all_specs(town_hall: int, composition: dict | None = None, heroes: list[str] | None = None
              ) -> list[TemplateSpec]:
    comp = armies.get_composition(town_hall, composition)
    hs = [armies.normalise_unit(h) for h in heroes] if heroes is not None else armies.heroes_for_th(town_hall)
    return CORE + SAFETY + UPGRADE + TRAIN + RECOVERY + unit_specs(comp.all_units(), hs) + ATTACK_OPTIONAL


# Digit fonts and the region used to learn each of them
DIGIT_FONTS = {
    "loot": ("Scouting screen", ["loot_gold", "loot_elixir", "loot_dark"]),
    "home": ("Home village", ["home_gold", "home_elixir", "home_dark"]),
    "builder": ("Home village", ["builders"]),
    "capacity": ("Army window -> Train Troops tab", ["troop_capacity"]),
    "cost": ("Builder menu", []),     # select any price in the builder menu
}

# Regions the calibrator asks for, with instructions
REGION_HELP = {
    "loot_gold": ("Scouting", "the enemy's Available Loot GOLD number (top-left)"),
    "loot_elixir": ("Scouting", "the Available Loot ELIXIR number"),
    "loot_dark": ("Scouting", "the Available Loot DARK ELIXIR number"),
    "troop_bar": ("Scouting", "the whole bottom troop/spell/hero bar"),
    "safe_deploy_area": ("Scouting", "the area where taps are safe (exclude top text and the troop bar)"),
    "home_gold": ("Home", "your GOLD number (top-right)"),
    "home_elixir": ("Home", "your ELIXIR number"),
    "home_dark": ("Home", "your DARK ELIXIR number"),
    "builders": ("Home", "the builders 'x/y' counter (top centre)"),
    "bottom_buttons": ("Home, a building selected", "the row of buttons at the bottom"),
    "builder_menu": ("Home, builder menu open", "the whole drop-down list of upgrades"),
    "upgrade_confirm": ("Upgrade window open", "the confirm button that shows the price"),
    "troop_capacity": ("Army window, Train Troops tab", "the troop housing 'x/y' counter"),
    "spell_capacity": ("Army window, Brew Spells tab", "the spell 'x/y' counter"),
    "siege_capacity": ("Army window, Siege tab", "the siege 'x/y' counter"),
    "train_grid": ("Army window, Train Troops tab", "the grid of trainable unit icons"),
}
