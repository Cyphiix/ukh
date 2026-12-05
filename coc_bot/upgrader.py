"""
upgrader.py - starts upgrades while builders are idle.

Flow (home village):
  1. read "Builders x/y" -> stop if no builder is free,
  2. read own Gold / Elixir / Dark Elixir,
  3. open the builder menu and read every suggested upgrade (name, cost, resource)
     - menu_reader="ai": the AI reads the menu (names known, priority rules work),
     - menu_reader="local": resource icons + digit reader (names unknown -> cheapest),
  4. pick the best affordable upgrade that keeps the configured reserves,
  5. tap the row -> "Upgrade" -> confirm, with the gem guard checking the confirm
     button (must show the expected gold/elixir/dark icon and no gem).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import armies
from actions import Actions
from ai_planner import MenuRow
from config import Config
from control import BotError, GemSpendBlocked, TemplateMissing
from digits import tesseract_read
from readers import NumberReader
from vision import Screen

log = logging.getLogger("upgrade")

RESOURCES = ("gold", "elixir", "dark")
_HERO_WORDS = [d.lower() for d in armies.HEROES.values()] + ["king", "queen", "warden", "champion", "prince"]


def is_hero(name: str) -> bool:
    n = name.lower()
    return any(w in n for w in _HERO_WORDS)


def choose_upgrade(rows: list[MenuRow], resources: dict[str, int | None], reserve: dict[str, int],
                   strategy: str, priority: list[str], exclude: list[str],
                   allow_heroes: bool) -> MenuRow | None:
    """Pick the best affordable upgrade or None.

    A row is eligible if: its resource is gold/elixir/dark (never gems), its name
    doesn't contain an excluded keyword, it isn't a hero (unless allowed), and
    paying for it leaves at least the reserve of that resource.
    """
    eligible: list[MenuRow] = []
    for r in rows:
        if r.resource not in RESOURCES or r.cost <= 0:
            continue
        lname = r.name.lower()
        if any(x.lower() in lname for x in exclude if x):
            continue
        if not allow_heroes and is_hero(r.name):
            continue
        have = resources.get(r.resource)
        if have is None:
            continue           # unknown balance -> never gamble
        if have - r.cost < reserve.get(r.resource, 0):
            continue
        eligible.append(r)
    if not eligible:
        return None
    if strategy == "cheapest":
        return min(eligible, key=lambda r: r.cost)

    def rank(r: MenuRow) -> int:
        lname = r.name.lower()
        for i, kw in enumerate(priority):
            if kw.lower() in lname:
                return i
        return len(priority)
    return min(eligible, key=lambda r: (rank(r), r.cost))


@dataclass
class UpgradeResult:
    started: list[str]
    reason: str = ""


class Upgrader:
    def __init__(self, actions: Actions, reader: NumberReader, planner, cfg: Config):
        self.a = actions
        self.v = actions.vision
        self.reader = reader
        self.planner = planner
        self.cfg = cfg
        self.ucfg = cfg.upgrade

    # ----------------------------------------------------------- reading
    def read_resources(self, screen: Screen | None = None) -> dict[str, int | None]:
        screen = screen or self.a.screen()
        out: dict[str, int | None] = {}
        for res in RESOURCES:
            r = self.reader.read_value(f"home_{res}", "home", screen, label=f"own {res}")
            # Spending decisions use the conservative lower bound when unsure.
            out[res] = r.best_effort
            log.info("Own %-6s: %s%s", res, f"{out[res]:,}" if out[res] is not None else "?",
                     " (lower bound)" if r.ambiguous and out[res] is not None else "")
        return out

    def free_builders(self, screen: Screen | None = None) -> int | None:
        frac = self.reader.read_fraction("builders", "builder", screen, "builders")
        if frac is None:
            return None
        free, total = frac
        if free > total:   # misread
            return None
        log.info("Builders free: %d/%d", free, total)
        return free

    def _open_menu(self) -> None:
        if not self.a.tap_template("builder_menu_button", required=False):
            x1, y1, x2, y2 = self.v.region("builders")
            self.a.tap_norm((x1 + x2) / 2, (y1 + y2) / 2, "builders counter")
        self.a.pause()

    def _close_menu(self) -> None:
        self.a.ctrl.back()
        self.a.pause()

    def _read_menu_local(self, screen: Screen) -> list[MenuRow]:
        menu = self.v.region("builder_menu")
        dx1, dy1, dx2, dy2 = self.v.region("builder_row_cost")
        rows = []
        for res in RESOURCES:
            for m in self.v.find_all(screen, f"icon_{res}", region=menu):
                cx, cy = screen.norm(*m.center)
                cost_region = (cx + dx1, cy + dy1, cx + dx2, cy + dy2)
                crop = screen.crop(cost_region)[0]
                r = self.reader.digits.read(crop, "cost")
                cost = r.value if r.value is not None else None
                if cost is None:
                    # Unknown cost: use the lower bound only if it's at least plausible.
                    cost = r.lower_bound
                    if cost is None:
                        continue
                    # Make uncertainty expensive so it isn't picked over known rows.
                    cost = int(cost * 1.25) + 1
                name = "?"
                if self.cfg.search.use_tesseract:
                    name_region = (menu[0], cy + dy1, cx + dx1, cy + dy2)
                    t = tesseract_read(screen.crop(name_region)[0],
                                       "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz -.")
                    name = t or "?"
                rows.append(MenuRow(name, int(cost), res, cy, (menu[0] + cx) / 2))
        rows.sort(key=lambda r: r.y)
        return rows

    def _read_menu(self, screen: Screen) -> list[MenuRow]:
        if self.ucfg.menu_reader == "ai" and self.planner is not None and self.planner.available:
            region = self.v.region("builder_menu")
            try:
                return self.planner.read_builder_menu(screen.crop(region)[0], region)
            except Exception as e:  # noqa: BLE001
                log.warning("AI menu read failed (%s) - using local reader", e)
        return self._read_menu_local(screen)

    def _scroll_menu(self) -> None:
        x1, y1, x2, y2 = self.v.region("builder_menu")
        w, h = self.a.ctrl.screen_size()
        x = (x1 + x2) / 2 * w
        self.a.swipe(x, (y1 + (y2 - y1) * 0.85) * h, x, (y1 + (y2 - y1) * 0.25) * h, 500, "scroll menu")
        self.a.sleep(1.0)

    # --------------------------------------------------------------- main
    def run(self) -> UpgradeResult:
        if not self.a.vision.templates.has("gem_icon") and self.cfg.safety.refuse_without_gem_template:
            return UpgradeResult([], "gem_icon template missing - upgrades disabled for safety")
        started: list[str] = []
        self.a.context = "home"
        for _ in range(self.ucfg.max_upgrades_per_cycle):
            screen = self.a.screen()
            free = self.free_builders(screen)
            if free == 0:
                return UpgradeResult(started, "no free builder")
            if free is None and started:
                return UpgradeResult(started, "builder count unreadable")
            resources = self.read_resources(screen)
            try:
                name = self._upgrade_once(resources)
            except GemSpendBlocked as e:
                log.warning("Upgrade aborted by gem guard: %s", e)
                self._cleanup()
                return UpgradeResult(started, "gem guard")
            except (TemplateMissing, BotError) as e:
                log.warning("Upgrade failed: %s", e)
                self._cleanup()
                return UpgradeResult(started, str(e))
            if not name:
                return UpgradeResult(started, "nothing affordable")
            started.append(name)
            self.a.pause()
        return UpgradeResult(started, "cycle limit")

    def _cleanup(self) -> None:
        # Close whatever window is open; recovery will verify the home screen.
        for _ in range(2):
            s = self.a.screen()
            if self.v.find(s, "home_attack_button") and not self.v.find(s, "close_x"):
                break
            self.a.dismiss_popup(s)

    def _upgrade_once(self, resources: dict[str, int | None]) -> str | None:
        self._open_menu()
        pages: list[list[MenuRow]] = []
        for page in range(max(1, self.ucfg.scroll_pages + 1)):
            if page:
                self._scroll_menu()
            rows = self._read_menu(self.a.screen())
            pages.append(rows)
            log.debug("menu page %d: %s", page, [(r.name, r.cost, r.resource) for r in rows])
        all_rows = [(p, r) for p, rows in enumerate(pages) for r in rows]
        choice = choose_upgrade([r for _, r in all_rows], resources, self.ucfg.reserve, self.ucfg.strategy,
                                self.ucfg.priority, self.ucfg.exclude, self.ucfg.allow_hero_upgrades)
        if choice is None:
            log.info("No affordable upgrade (respecting reserves %s)", self.ucfg.reserve)
            self._close_menu()
            return None
        page = next(p for p, r in all_rows if r is choice)
        log.info("Chosen upgrade: %s for %s %s (page %d)", choice.name, f"{choice.cost:,}", choice.resource, page)

        if page != len(pages) - 1:
            # Re-open the menu (resets the scroll) and scroll to the chosen page.
            self._close_menu()
            self._open_menu()
            for _ in range(page):
                self._scroll_menu()
            rows = self._read_menu(self.a.screen())
            same = [r for r in rows if r.resource == choice.resource and r.name == choice.name] or \
                   [r for r in rows if r.resource == choice.resource and abs(r.cost - choice.cost) <= 0.02 * choice.cost]
            if not same:
                log.warning("Chosen upgrade not found after re-opening the menu")
                self._close_menu()
                return None
            choice = same[0]

        self.a.tap_norm(choice.x, choice.y, f"row {choice.name}")
        self.a.pause()
        btn = self.a.wait_for(["upgrade_button"], timeout=5, region=self.v.region("bottom_buttons"))
        if not btn:
            self.a.save_debug(self.a.last_screen, "no_upgrade_button")
            raise BotError("Upgrade button not found after selecting the building")
        self.a.tap_match(btn, "upgrade_button")
        self.a.pause()

        confirm = self.v.region("upgrade_confirm")
        icon = f"icon_{choice.resource}"
        if not self.a.wait_for([icon, "gem_icon"], timeout=5, region=confirm):
            self.a.save_debug(self.a.last_screen, "no_confirm")
            raise BotError("upgrade window / confirm button not recognised")
        # Tap the resource icon's button: centre of the confirm region.
        s = self.a.last_screen
        x1, y1, x2, y2 = s.region_px(confirm)
        self.a.confirm_tap((x1 + x2) // 2, (y1 + y2) // 2, confirm, "upgrade_confirm", expect_icon=icon)
        if self.a.simulate_spend:
            self._cleanup()
            return f"{choice.name} (simulated)"
        if self.a.wait_gone(icon, timeout=4, region=confirm):
            log.info("Upgrade started: %s", choice.name)
            return choice.name
        raise BotError("confirm window still open after tapping - upgrade not confirmed")
