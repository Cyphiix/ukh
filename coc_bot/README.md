# CoC Farming Bot (BlueStacks + ADB + AI attack planner)

A modular Python bot that plays Clash of Clans inside BlueStacks on your own
laptop. It controls the game only through ADB (screenshots and taps). It can:

* **start upgrades** while builders are free, following priority rules and
  keeping a resource reserve,
* **keep the army topped up** (troops, spells and siege machines) with a
  farming army chosen for your Town Hall,
* **search for loot**: it reads Gold, Elixir and Dark Elixir digit by digit,
  falls back safely when a digit is unclear, and taps Next until a base meets
  your minimums,
* **attack with an AI plan**: Gemini looks at the screenshot and returns a
  structured deployment plan aimed at the storages. If the AI is not
  available, a built-in heuristic planner is used instead.
* **loop**: Return Home, re-train, upgrade again, and recover from
  disconnects, the "Anyone there?" prompt and maintenance breaks,
* follow a **strict no-gem policy** and act like a person: random jitter and
  delays, breaks, and active-hour windows.

> **Read this first.** Supercell's Terms of Service forbid bots and
> automation. Using this on your account can get it **banned**: use it at
> your own risk, ideally on a test account. Also, the code was written and
> unit-tested on synthetic screenshots, **not against your live game**. Your
> screen layout has to be calibrated (section 4), and the step-by-step tests
> (section 5) are how you confirm each part works before you leave it running.

---

## 1. Project layout

| File | What it does |
|---|---|
| `run.py` | **The single entry point**: start, stop, tests, templates, calibration, environment check |
| `config.py` | **All settings you edit** (Town Hall, loot thresholds, reserves, breaks, AI model...) |
| `calibration.json` | Screen geometry (regions, attack diamond, digit thresholds). Written by the helper |
| `adb_controller.py` | adb discovery, connect, screenshots, taps, start/stop the app (+ a fake device for tests) |
| `vision.py` | Template matching, screen-state detection (home / scouting / battle / results / errors) |
| `digits.py` | Digit reader (glyph templates, ambiguity detection, lower bound, voting) |
| `readers.py` | Number reading with fallbacks: re-reads → tesseract → AI → conservative lower bound |
| `gem_guard.py` | The no-gem policy (fail-closed) |
| `actions.py` | The only way taps reach the game: jitter, delays, forbidden regions, guarded confirm taps |
| `human.py` | Humanizer (delays and jitter) and session scheduler (breaks, active hours, daily cap) |
| `armies.py` | Unit data, curated farming armies for TH1–TH17, proportional queue filling |
| `upgrader.py` | Free builders → read resources → choose upgrade → guarded confirm |
| `trainer.py` | Custom training (reads free space) or Quick Train of a saved army |
| `searcher.py` | Find a Match → read loot → compare to thresholds → Next (caps, reserves, relaxing) |
| `ai_planner.py` | Gemini client (SDK or REST), plan schema and validation, heuristic planner |
| `geometry.py` | Attack-map diamond, deploy edges and points, overlay for the AI |
| `attack.py` | Executes the plan: troop bar detection, deployment, hero abilities, end of battle |
| `recovery.py` | Brings the game back to the home village from anywhere, or restarts it |
| `bot.py` | Wires everything together, plus the main loop and stats |
| `template_helper.py`, `templates_spec.py` | Interactive cropping, verification and calibration |
| `env_check.py` | Checks and installs requirements, finds BlueStacks and its ADB port |
| `testmodes.py` | The step-by-step test modes |
| `tests/` | Offline unit and flow tests (`python -m pytest tests`) |
| `templates/` | Your cropped reference images (see `templates/README.md`) |
| `logs/` | `bot.log`, `stats.json`, debug screenshots (`logs/screens/`), test output (`logs/tests/`) |

---

## 2. Installation (Windows; macOS notes inline)

### 2.1 Python 3.10+
Download it from <https://www.python.org/downloads/>. On Windows, tick
**"Add python.exe to PATH"** in the installer. Check with:
```
python --version
```

### 2.2 BlueStacks
1. Download **BlueStacks 5** (Windows) or **BlueStacks Air** (Mac) from
   <https://www.bluestacks.com/download.html> and install it.
2. Start it, sign in to Google Play, install **Clash of Clans** and log in to your village.
3. **Settings → Display**: set a landscape **16:9** resolution, **1600×900** or
   **1920×1080**. Keep it fixed: changing it later means calibrating again.

### 2.3 Enable ADB in BlueStacks
1. BlueStacks → **Settings** (gear icon) → **Advanced**.
2. Turn on **Android Debug Bridge (ADB)** and click **Save changes**.
3. The same page shows the address, usually `127.0.0.1:5555`. Other
   instances use other ports, such as `5565` and `5575`. Put that address in
   `config.py` as `cfg.adb.serial = "127.0.0.1:5555"`.

### 2.4 adb
Either:
* use BlueStacks' own adb (no install needed): in `config.py` set
  `cfg.adb.adb_path = r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe"`, **or**
* install Android **platform-tools** from
  <https://developer.android.com/tools/releases/platform-tools>, unzip it to
  `C:\platform-tools`, and add that folder to PATH.

Verify the connection:
```
adb connect 127.0.0.1:5555
adb devices          # -> 127.0.0.1:5555   device
```
If the device shows `offline` or `unauthorized`, run `adb kill-server`,
restart BlueStacks and connect again.

### 2.5 Python packages and environment check
```
cd coc_bot
python run.py check-env --install
```
This checks Python, installs any missing packages (`opencv-python`, `numpy`,
`requests`, `google-genai`, `pytest`), finds BlueStacks and reads
`bluestacks.conf` to show whether ADB is enabled and which port each instance
uses. It then finds adb, connects, confirms Clash of Clans is installed and
checks the screenshot resolution. You can also install the packages directly
with `pip install -r requirements.txt`.

### 2.6 AI key (recommended)
Create a Gemini API key at <https://aistudio.google.com/apikey>, then:
```
setx GEMINI_API_KEY "your-key"        # Windows (then open a NEW terminal)
export GEMINI_API_KEY="your-key"      # macOS / Linux (add to ~/.zshrc)
```
The key is read from the environment only; never put it in a file. The model
is `cfg.ai.model`, which defaults to the `gemini-flash-latest` alias. Without
a key the bot still runs: it uses the heuristic planner and local readers.

---

## 3. Configure (`config.py`)

Edit `build_config()` at the bottom of `config.py`. The settings that matter most:

```python
cfg.army.town_hall = 10              # picks the farming army and hero list
cfg.army.mode = "custom"             # or "quick_train" (save your army in-game as Army 1)
cfg.search.match_mode = "total"      # "each" | "any" | "total"
cfg.search.min_total = 600_000       # gold + elixir + dark*100
cfg.search.min_gold = 250_000        # used with "each"/"any"
cfg.search.max_searches = 200        # safety cap per attack
cfg.search.on_cap = "relax"          # "relax" | "return" | "pause"
cfg.upgrade.strategy = "priority"    # or "cheapest"
cfg.upgrade.reserve = {"gold": 150_000, "elixir": 250_000, "dark": 5_000}
cfg.schedule.active_windows = ["07:30-12:30", "13:15-23:30"]
cfg.schedule.session_minutes = (40, 85); cfg.schedule.break_minutes = (8, 25)
```
To use your own army instead of the curated one:
```python
cfg.army.composition = {"troops": {"giant": 12, "wizard": 14, "goblin": 30},
                        "spells": {"rage": 2, "healing": 2}, "siege": {},
                        "filler_troop": "goblin"}
```

---

## 4. Calibrate and capture templates (one-time, about 30 minutes)

Every step opens a window with a live screenshot. Drag a box and press
**ENTER**, or press **C** to cancel. Templates are checked right after they
are captured: you'll see a match score, and an annotated image is written to
`logs/helper/`.

```
python run.py templates                # 1. guided capture of all missing templates (required first)
python run.py calibrate                # 2. drag boxes for number regions, troop bar, etc.
python run.py calibrate diamond        # 3. on a scouting screen click the map corners: left, top, right, bottom
python run.py templates digits --font loot       # 4. learn digits (type the number you see)
python run.py templates digits --font home
python run.py templates digits --font builder    #    (needs a '/' -> e.g. "2/5")
python run.py templates digits --font capacity
python run.py templates digits --font cost       #    only for upgrade.menu_reader = "local"
python run.py templates status         # 5. overview
python run.py templates verify         #    score all templates on the current screen
```

Tips:
* **Crop tightly** around something that never changes: button text, not
  the gold cost under it. A bar icon should be cropped *below* the "x12"
  count.
* **`gem_icon` is required.** Crop just the small green gem from a gem price
  (Shop → Treasure, or any "finish now" button). Add variants from other
  places with `python run.py templates capture gem_icon --variant`.
* For digits, pick screens whose numbers together contain every digit 0–9.
  The preview `logs/helper/digits_*.png` shows the crop next to the binary
  mask, where every glyph must be a separate white blob. If glyphs merge or
  disappear, tune `fonts.<font>.v_min` and `s_max` in `calibration.json`.
* No GUI available? Run `python run.py templates grid`, read pixel
  coordinates off `logs/helper/grid.png`, then use
  `python run.py templates capture NAME --box X,Y,W,H` and
  `python run.py calibrate diamond --corners x,y,x,y,x,y,x,y`.

---

## 5. Test step by step (do these in order)

| # | Command | Have on screen | Pass criteria |
|---|---|---|---|
| 1 | `python run.py test adb` | anything | screenshot saved in `logs/tests/`, tap changes the screen |
| 2 | `python run.py test vision` (alias `test loot`) | home village, then a scouting screen | correct state; every number reads right and is not ambiguous; "WOULD ATTACK / would press Next" matches your thresholds |
| 3 | `python run.py test gem` | Shop open on a gem price (best) | synthetic and live gem buttons **blocked**, forbidden regions **refused** |
| 4a | `python run.py test upgrade` | home village | picks a sensible upgrade; the confirm tap is **simulated** (`logs/screens/*would_*`). Add `--commit` to really start it |
| 4b | `python run.py test train` | home village | finds tabs, reads capacity, plans the queue; taps **simulated**. Add `--commit` to queue for real |
| 5 | `python run.py test attack` | scouting a base | plan printed and drawn in `logs/tests/attack_plan.png`. Add `--execute` to really deploy it |
| 6 | `python run.py test loop` | anything | one full cycle: train → upgrade → search → attack → home, then exit |

Tests 2, 3 and 5 also take `--image some_screenshot.png`, so you can tune them
offline on saved screenshots. Offline unit tests: `python -m pytest tests`.

---

## 6. Start and stop

```
python run.py start                # start the bot (add --dry-run to log taps without sending them)
```
* **Ctrl+C once**: graceful stop. The bot finishes what it is doing (such as
  the current battle) and then exits.
* **Ctrl+C twice**: immediate stop at the next checkpoint (every tap or wait).
* From another terminal: `python run.py stop` (graceful) or
  `python run.py stop --now` (immediate).

Progress is written to the console and `logs/bot.log`. Counters (attacks,
searches, upgrades, gem blocks, errors) go to `logs/stats.json`.

---

## 7. How it works

### Main loop (`bot.py`)
`rest if needed → ensure home → upgrades (every 15 min) → training → if army ≥ min_army_fill: search + attack → else wait`.
Errors are logged with a screenshot. After `max_consecutive_errors` errors in
a row, the game is restarted. After `max_game_restarts` failed restarts, the
bot stops.

### Loot reading and ambiguous digits (`digits.py`, `readers.py`, `searcher.py`)
Each glyph is matched against glyphs learned from *your* screen. A glyph is
**ambiguous** when its best score is low, or when another digit scores almost
as high. The bot then, in this order:
1. re-reads up to `read_attempts` fresh screenshots and votes,
2. tries pytesseract (`use_tesseract`) and/or the AI (`ai_loot_fallback`) if enabled,
3. applies `ambiguous_policy`. With `"lower_bound"`, every ambiguous digit is
   replaced by its smallest candidate, so an unclear `8/6/9` counts as 6.
   With `"skip"`, the base counts as not qualifying.

The bot therefore never attacks because of a misread that inflates the loot.
An unreadable value never qualifies.

### Search safety
`max_searches` caps each search. `on_cap` decides what happens next:
`relax` lowers the thresholds by `relax_factor` every `relax_every` bases,
`return` goes home, and `pause` stops the bot. The cost of each Next is
estimated per Town Hall, and searching stops before your gold drops below
`gold_reserve_for_search`.

### AI attack planning (`ai_planner.py`, `attack.py`)
The scouting screenshot, with the deploy diamond and its edge labels drawn on
it, is sent to Gemini together with your army and Town Hall. The answer must
follow a JSON schema:

* the storages it sees,
* the main edge,
* ordered steps, each with a unit, a count, an edge, a position and spread
  along that edge, or a spell target, plus a delay,
* the hero ability delay,
* where it sees each unit in the troop bar.

The plan is validated: unknown units are dropped, counts are clamped to what
you have, and coordinates are clamped. Points are placed just outside the
map edge, on the part of the edge that is visible (not behind the troop bar).
Units are selected via `bar_<unit>` templates, with the AI's bar reading as a
fallback. Missing units are skipped. The battle ending early is detected, hero
and siege abilities fire after the delay, and anything the plan left over is
deployed at the end. If the AI fails, the heuristic plan runs: tanks → wall
breakers → heroes → damage → spells on the storages → goblins and cleanup,
all on the edge nearest the storages.

### No-gem policy (`gem_guard.py`, `actions.py`)
* **Fail closed**: without a `gem_icon` template, upgrades and training are disabled.
* Every resource-spending tap goes through `confirm_tap()`. It refuses if a
  gem icon appears in the button region or a gem dialog is on screen. For
  upgrades it also requires the expected gold, elixir or dark-elixir icon on
  the button.
* After the tap, if a gem prompt appeared (for example "missing resources"),
  it is dismissed with **X or BACK**, never with its confirm button, and the
  action is reported as blocked.
* **Forbidden regions** (the shop and the gem counter on the home screen)
  refuse any tap.
* The bot has no code path that taps boost, speed-up, finish-now or
  buy-resources buttons.

### Human-like behaviour (`human.py`)
Gaussian jitter of ±`jitter_px` around every target, random finger-down
time, random delays between taps and actions, occasional longer "thinking"
pauses, play sessions of random length followed by random breaks (optionally
with the game closed), active-hour windows, and a daily runtime cap.

### Recovery (`recovery.py`)
Connection lost, network error or "Anyone there?" → tap Reload / Try Again,
or restart the app. "Another device" → wait `another_device_wait_min`, then
reload. Maintenance → close the game, wait, relaunch. Leftover scouting or
battle screens → End Battle. Results → Return Home. Unknown popups → X or
BACK. If it stays stuck for 45 s, the game is restarted.

---

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `adb executable not found` | set `cfg.adb.adb_path` (section 2.4) |
| `Cannot reach 127.0.0.1:5555` | ADB toggle on? Correct port (`check-env` prints it)? `adb kill-server` |
| State shows `unknown` everywhere | re-capture `home_attack_button`, `next_button` and `return_home` at your current resolution |
| Numbers read wrong or ambiguous | `test vision`, look at `logs/tests/read_*.png`, tune `v_min`/`s_max`, learn more digits |
| "gem_icon template missing - upgrades disabled" | capture `gem_icon` (section 4) |
| Troops deployed inside the red zone or off-map | `calibrate diamond` again; raise `cfg.attack.edge_outset` |
| Units "not found in the troop bar" | capture `bar_<unit>` templates while scouting |
| Builder menu rows not recognised | set `upgrade.menu_reader = "ai"` (needs the key) or capture the `icon_*` templates and the `cost` digits |

Debug screenshots for failures are saved in `logs/screens/`.

## 9. Known limitations
* ADB can't pinch-zoom, so the bot attacks at the game's default scouting
  zoom. Calibrate the diamond at that zoom.
* A Supercell UI update can move or restyle buttons. If that happens,
  re-capture the affected templates and re-run the tests.
* The farming armies, hero unlock levels and Next costs in `armies.py` are
  editable starting points. Check them against your game.
* The builder menu only shows names when `menu_reader = "ai"` or tesseract
  is used. Otherwise "priority" falls back to the cheapest upgrade.
