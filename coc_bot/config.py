"""
config.py - every user-tunable setting for the bot, in one place.

Edit the values in `build_config()` at the bottom of this file (or the
dataclass defaults) to change how the bot behaves.

Screen geometry (regions, the attack-map diamond, digit-font thresholds) is NOT
kept here: it depends on your BlueStacks resolution and is written by the
template helper into `calibration.json`. See README.md -> "Calibration".

Secrets: the AI API key is read from an environment variable
(GEMINI_API_KEY by default). Never paste keys into this file.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
@dataclass
class ADBConfig:
    # Leave empty to auto-detect: PATH -> Android platform-tools -> BlueStacks' HD-Adb.exe
    adb_path: str = ""
    # BlueStacks shows this in Settings -> Advanced -> "Android Debug Bridge (ADB)".
    serial: str = "127.0.0.1:5555"
    package: str = "com.supercell.clashofclans"
    connect_retries: int = 3
    command_timeout_s: float = 20.0


@dataclass
class HumanConfig:
    """Randomised timing / tap placement so inputs are not robotic."""
    jitter_px: int = 6                       # max random offset around every tap target
    tap_delay_s: tuple[float, float] = (0.18, 0.55)     # between consecutive taps
    action_delay_s: tuple[float, float] = (0.7, 1.8)    # between logical actions (open menu, etc.)
    think_pause_chance: float = 0.06         # chance of an extra "thinking" pause per action
    think_pause_s: tuple[float, float] = (2.0, 6.0)
    tap_duration_ms: tuple[int, int] = (35, 110)        # finger-down time of a tap
    deploy_tap_delay_s: tuple[float, float] = (0.06, 0.18)  # between troop drops in battle


@dataclass
class ScheduleConfig:
    """Breaks and runtime windows (local time, 24h clock)."""
    active_windows: list[str] = field(default_factory=lambda: ["07:30-12:30", "13:15-23:30"])
    session_minutes: tuple[int, int] = (40, 85)   # play this long, then take a break
    break_minutes: tuple[int, int] = (8, 25)
    max_daily_hours: float = 10.0                 # hard cap on active time per calendar day
    close_game_on_break: bool = True              # force-stop CoC during breaks


@dataclass
class ArmyConfig:
    town_hall: int = 9
    # "custom": read free housing space and tap troop/spell icons (needs train_* templates)
    # "quick_train": tap a saved army in the Quick Train tab (most reliable; save your
    #                farming army in-game first)
    mode: str = "custom"
    quick_train_slot: int = 1                     # 1-based saved-army slot for quick_train
    # None -> use the curated composition for `town_hall` from armies.py
    composition: dict | None = None
    # None -> the heroes normally unlocked at `town_hall` (see armies.py)
    heroes: list[str] | None = None
    # Only start searching when the army camps are at least this full (0..1)
    min_army_fill: float = 0.90


@dataclass
class UpgradeConfig:
    enabled: bool = True
    # "priority": first keyword in `priority` that matches an affordable upgrade wins,
    #             ties/unknown names fall back to cheapest.
    # "cheapest": always the cheapest affordable upgrade (also the fastest in practice).
    strategy: str = "priority"
    priority: list[str] = field(default_factory=lambda: [
        "Laboratory", "Army Camp", "Clan Castle", "Barracks", "Spell Factory",
        "Storage", "Gold Mine", "Elixir Collector", "Drill",
        "Eagle", "Inferno", "X-Bow", "Scattershot", "Air Defense", "Wizard Tower",
        "Bomb Tower", "Archer Tower", "Cannon", "Mortar",
    ])
    exclude: list[str] = field(default_factory=lambda: ["Wall", "Town Hall"])
    allow_hero_upgrades: bool = False             # heroes can't attack while upgrading
    # Resources that must remain AFTER paying for an upgrade.
    reserve: dict = field(default_factory=lambda: {"gold": 150_000, "elixir": 250_000, "dark": 5_000})
    # "local": read costs with digit templates (names unknown -> cheapest);
    # "ai": ask the AI to read the builder menu (names known -> priority works fully)
    menu_reader: str = "ai"
    max_upgrades_per_cycle: int = 2
    check_every_min: float = 15.0
    scroll_pages: int = 1                         # how many times to scroll the builder list


@dataclass
class SearchConfig:
    min_gold: int = 250_000
    min_elixir: int = 250_000
    min_dark: int = 1_500
    min_total: int = 600_000          # gold + elixir + dark * dark_weight
    dark_weight: float = 100.0
    # "each": every min_* must be met; "any": at least one; "total": only min_total
    match_mode: str = "total"
    max_searches: int = 200           # safety cap per attack
    # What to do at the cap: "relax" (lower thresholds and keep going), "return" (go home),
    # "pause" (stop the bot)
    on_cap: str = "relax"
    relax_every: int = 60             # with on_cap="relax": relax after this many searches
    relax_factor: float = 0.85
    next_cost_gold: int | None = None  # None -> estimate from town hall (armies.py)
    gold_reserve_for_search: int = 50_000
    read_attempts: int = 3            # screenshots used to vote on an ambiguous number
    # If a number stays ambiguous: "lower_bound" (assume the smallest candidate digit) or
    # "skip" (treat the base as not qualifying and press Next)
    ambiguous_policy: str = "lower_bound"
    use_tesseract: bool = False       # optional pytesseract fallback for digits
    ai_loot_fallback: bool = False    # ask the AI to read loot when digits are ambiguous
    search_timeout_s: float = 45.0    # clouds longer than this -> recovery


@dataclass
class AttackConfig:
    enabled: bool = True
    planner: str = "ai"               # "ai" or "heuristic" (no API calls)
    deploy_leftovers: bool = True     # deploy anything the plan forgot at the end
    hero_ability_delay_s: float = 9.0
    battle_timeout_s: float = 210.0
    # After everything is deployed, wait at most this long before surrendering early.
    max_wait_after_deploy_s: float = 150.0
    annotate_ai_image: bool = True    # draw the deploy-edge diamond onto the AI screenshot
    edge_outset: float = 0.015        # push deploy points slightly outside the map edge


@dataclass
class AIConfig:
    provider: str = "gemini"
    model: str = "gemini-flash-latest"   # any multimodal Gemini model id
    api_key_env: str = "GEMINI_API_KEY"
    timeout_s: float = 60.0
    temperature: float = 0.3
    max_retries: int = 2

    @property
    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) or None


@dataclass
class SafetyConfig:
    gem_threshold: float = 0.72         # lower = more paranoid (more false "gem" detections)
    gem_color_check: bool = False       # extra emerald-colour heuristic on confirm buttons
    # Refuse every spending action (upgrade/train/confirm) if no gem template exists.
    refuse_without_gem_template: bool = True
    max_consecutive_errors: int = 8     # then restart the game
    max_game_restarts: int = 5          # then stop the bot
    maintenance_wait_min: float = 20.0
    another_device_wait_min: float = 30.0


@dataclass
class LoopConfig:
    do_upgrades: bool = True
    do_training: bool = True
    do_attacks: bool = True
    idle_check_s: tuple[float, float] = (60.0, 150.0)   # wait between checks when army isn't ready
    max_attacks: int | None = None                      # stop after N attacks (None = unlimited)


@dataclass
class PathsConfig:
    templates_dir: Path = PROJECT_DIR / "templates"
    logs_dir: Path = PROJECT_DIR / "logs"
    calibration_file: Path = PROJECT_DIR / "calibration.json"
    stop_file: Path = PROJECT_DIR / "STOP"


@dataclass
class Config:
    adb: ADBConfig = field(default_factory=ADBConfig)
    human: HumanConfig = field(default_factory=HumanConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    army: ArmyConfig = field(default_factory=ArmyConfig)
    upgrade: UpgradeConfig = field(default_factory=UpgradeConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    attack: AttackConfig = field(default_factory=AttackConfig)
    ai: AIConfig = field(default_factory=AIConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    loop: LoopConfig = field(default_factory=LoopConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    dry_run: bool = False                # log taps instead of sending them
    debug_screenshots: bool = True       # save screenshots on errors / decisions to logs/

    def validate(self) -> list[str]:
        """Return a list of problems (empty = OK)."""
        p: list[str] = []
        if not 1 <= self.army.town_hall <= 17:
            p.append("army.town_hall must be between 1 and 17")
        if self.army.mode not in ("custom", "quick_train"):
            p.append("army.mode must be 'custom' or 'quick_train'")
        if self.upgrade.strategy not in ("priority", "cheapest"):
            p.append("upgrade.strategy must be 'priority' or 'cheapest'")
        if self.upgrade.menu_reader not in ("local", "ai"):
            p.append("upgrade.menu_reader must be 'local' or 'ai'")
        if self.search.match_mode not in ("each", "any", "total"):
            p.append("search.match_mode must be 'each', 'any' or 'total'")
        if self.search.on_cap not in ("relax", "return", "pause"):
            p.append("search.on_cap must be 'relax', 'return' or 'pause'")
        if self.search.ambiguous_policy not in ("lower_bound", "skip"):
            p.append("search.ambiguous_policy must be 'lower_bound' or 'skip'")
        if self.attack.planner not in ("ai", "heuristic"):
            p.append("attack.planner must be 'ai' or 'heuristic'")
        if not 0 < self.search.relax_factor <= 1:
            p.append("search.relax_factor must be in (0, 1]")
        for name, rng in (("human.tap_delay_s", self.human.tap_delay_s),
                          ("human.action_delay_s", self.human.action_delay_s),
                          ("schedule.session_minutes", self.schedule.session_minutes),
                          ("schedule.break_minutes", self.schedule.break_minutes)):
            if rng[0] > rng[1] or rng[0] < 0:
                p.append(f"{name} must be (low, high) with 0 <= low <= high")
        return p

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self), default=str))


# --------------------------------------------------------------------------- #
# Your settings - edit here
# --------------------------------------------------------------------------- #
def build_config() -> Config:
    cfg = Config()

    # --- examples (uncomment / change) ---
    # cfg.adb.serial = "127.0.0.1:5555"
    # cfg.army.town_hall = 10
    # cfg.army.mode = "quick_train"
    # cfg.search.min_total = 800_000
    # cfg.search.match_mode = "each"
    # cfg.upgrade.strategy = "cheapest"
    # cfg.schedule.active_windows = ["00:00-23:59"]

    return cfg


# --------------------------------------------------------------------------- #
# Calibration (screen geometry) - written by template_helper.py
# --------------------------------------------------------------------------- #
DEFAULT_CALIBRATION: dict = {
    "_note": "Normalised coordinates (0..1 of screen width/height). "
             "Regions are [x1, y1, x2, y2]. Re-run `python run.py calibrate` to adjust.",
    "_calibrated": False,
    "regions": {
        # numbers on the scouting screen (Available Loot, top-left)
        "loot_gold": [0.025, 0.125, 0.15, 0.17],
        "loot_elixir": [0.025, 0.175, 0.15, 0.22],
        "loot_dark": [0.025, 0.225, 0.13, 0.27],
        # your own resources (home village, top-right)
        "home_gold": [0.79, 0.025, 0.935, 0.075],
        "home_elixir": [0.79, 0.105, 0.935, 0.155],
        "home_dark": [0.82, 0.185, 0.935, 0.235],
        # "Builders x/y" counter at the top centre
        "builders": [0.43, 0.025, 0.53, 0.075],
        # the drop-down list that opens when tapping the builder counter
        "builder_menu": [0.33, 0.08, 0.72, 0.70],
        # where the cost number sits relative to a resource icon in a builder-menu row:
        # [left offset, top offset, right offset, bottom offset] from the icon centre,
        # as fractions of the screen size
        "builder_row_cost": [-0.10, -0.022, -0.012, 0.022],
        # the confirm button inside the upgrade window (shows cost + resource icon)
        "upgrade_confirm": [0.52, 0.76, 0.80, 0.92],
        # building action buttons along the bottom after selecting a building
        "bottom_buttons": [0.15, 0.74, 0.85, 1.0],
        # army counters inside the army/training screen ("x/y")
        "troop_capacity": [0.14, 0.12, 0.30, 0.17],
        "spell_capacity": [0.14, 0.12, 0.30, 0.17],
        "siege_capacity": [0.14, 0.12, 0.30, 0.17],
        # where trainable unit icons are shown in the train tabs
        "train_grid": [0.02, 0.55, 0.98, 0.98],
        # bottom troop/spell/hero bar in battle
        "troop_bar": [0.0, 0.80, 1.0, 1.0],
        # where taps are allowed while deploying (keeps clear of UI)
        "safe_deploy_area": [0.015, 0.09, 0.985, 0.80],
        # loot numbers on the results screen (optional, for stats)
        "results_loot": [0.35, 0.30, 0.65, 0.55],
    },
    # Taps inside these regions are refused in the given screen context.
    "forbidden_regions": {
        "home": {
            "gem_counter": [0.84, 0.25, 1.0, 0.33],
            "shop": [0.86, 0.80, 1.0, 1.0],
        },
    },
    # The playable diamond on the scouting/attack screen at default zoom.
    "diamond": {
        "left": [0.085, 0.47],
        "top": [0.50, 0.07],
        "right": [0.915, 0.47],
        "bottom": [0.50, 0.87],
    },
    # Pixel thresholds used by the digit reader (HSV 0..255). Tune with `test loot`.
    "fonts": {
        "loot": {"v_min": 175, "s_max": 150},
        "home": {"v_min": 190, "s_max": 90},
        "builder": {"v_min": 190, "s_max": 90},
        "capacity": {"v_min": 190, "s_max": 90},
        "cost": {"v_min": 185, "s_max": 120},
    },
}


def load_calibration(path: Path) -> dict:
    """Load calibration.json merged over DEFAULT_CALIBRATION (missing keys keep defaults)."""
    data = json.loads(json.dumps(DEFAULT_CALIBRATION))
    if path.exists():
        try:
            user = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise SystemExit(f"calibration file {path} is not valid JSON: {e}")
        for key, value in user.items():
            if isinstance(value, dict) and isinstance(data.get(key), dict):
                data[key].update(value)
            else:
                data[key] = value
    return data


def save_calibration(path: Path, calib: dict) -> None:
    path.write_text(json.dumps(calib, indent=2), encoding="utf-8")
