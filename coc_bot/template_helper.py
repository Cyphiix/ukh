"""
template_helper.py - capture, crop and verify reference images on YOUR screen.

Commands (via run.py):
    python run.py templates                 # guided walk-through of missing templates
    python run.py templates status          # what is captured / missing
    python run.py templates capture NAME    # capture one template (drag a box, press ENTER)
    python run.py templates capture NAME --variant      # add an extra variant (NAME__2.png)
    python run.py templates capture NAME --box X,Y,W,H  # no GUI: crop these pixels
    python run.py templates verify          # score every template on the current screen
    python run.py templates digits --font loot          # learn digit glyphs for a font
    python run.py templates grid            # save a screenshot with a pixel grid (no-GUI help)
    python run.py calibrate [REGION ...]    # drag boxes for number/bar regions
    python run.py calibrate diamond         # click the 4 corners of the attack map

GUI notes: a window opens with the screenshot (scaled to fit). Drag a box and
press ENTER/SPACE to accept, C to cancel. For the diamond, click the corners in
the order asked, then press any key.
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from config import Config, load_calibration, save_calibration
from digits import DigitReader
from templates_spec import DIGIT_FONTS, REGION_HELP, all_specs
from vision import Screen, TemplateLibrary, Vision

log = logging.getLogger("helper")

MAX_VIEW_W, MAX_VIEW_H = 1500, 850


# --------------------------------------------------------------------------- #
# GUI helpers
# --------------------------------------------------------------------------- #
def _fit(img: np.ndarray) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    s = min(1.0, MAX_VIEW_W / w, MAX_VIEW_H / h)
    return (cv2.resize(img, (int(w * s), int(h * s))) if s < 1 else img.copy()), s


def gui_available() -> bool:
    try:
        cv2.namedWindow("__probe", cv2.WINDOW_AUTOSIZE)
        cv2.destroyWindow("__probe")
        return True
    except cv2.error:
        return False


def select_roi(img: np.ndarray, title: str) -> tuple[int, int, int, int] | None:
    view, s = _fit(img)
    print(f"  -> window '{title}': drag a box, ENTER/SPACE to accept, C to cancel")
    x, y, w, h = cv2.selectROI(title, view, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(title)
    cv2.waitKey(1)
    if w == 0 or h == 0:
        return None
    return int(x / s), int(y / s), int(w / s), int(h / s)


def pick_points(img: np.ndarray, labels: list[str], title: str = "click points") -> list[tuple[int, int]] | None:
    view, s = _fit(img)
    pts: list[tuple[int, int]] = []

    def on_mouse(event, x, y, flags, param):  # noqa: ARG001
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < len(labels):
            pts.append((x, y))

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, on_mouse)
    while True:
        frame = view.copy()
        for i, p in enumerate(pts):
            cv2.circle(frame, p, 5, (0, 0, 255), -1)
            cv2.putText(frame, labels[i], (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        msg = f"click: {labels[len(pts)]}" if len(pts) < len(labels) else "done - press any key (r = redo)"
        cv2.putText(frame, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(title, frame)
        k = cv2.waitKey(30) & 0xFF
        if k == 27:
            cv2.destroyWindow(title)
            return None
        if len(pts) == len(labels) and k != 255:
            if k == ord("r"):
                pts.clear()
                continue
            break
    cv2.destroyWindow(title)
    cv2.waitKey(1)
    return [(int(x / s), int(y / s)) for x, y in pts]


def draw_grid(img: np.ndarray, step: int = 50) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    for x in range(0, w, step):
        cv2.line(out, (x, 0), (x, h), (0, 255, 255) if x % (step * 4) == 0 else (80, 80, 80), 1)
        if x % (step * 2) == 0:
            cv2.putText(out, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    for y in range(0, h, step):
        cv2.line(out, (0, y), (w, y), (0, 255, 255) if y % (step * 4) == 0 else (80, 80, 80), 1)
        if y % (step * 2) == 0:
            cv2.putText(out, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    return out


def ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        return "q"


# --------------------------------------------------------------------------- #
# Helper
# --------------------------------------------------------------------------- #
class TemplateHelper:
    def __init__(self, cfg: Config, ctrl):
        self.cfg = cfg
        self.ctrl = ctrl
        self.lib = TemplateLibrary(cfg.paths.templates_dir)
        self.calib = load_calibration(cfg.paths.calibration_file)
        self.vision = Vision(self.lib, self.calib)
        self.out_dir = cfg.paths.logs_dir / "helper"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.specs = all_specs(cfg.army.town_hall, cfg.army.composition, cfg.army.heroes)
        self.spec_by_name = {s.name: s for s in self.specs}

    def shot(self) -> Screen:
        return Screen(self.ctrl.screenshot())

    # ------------------------------------------------------------- status
    def status(self) -> None:
        print(f"\nTemplates in {self.lib.dir}  (TH{self.cfg.army.town_hall})\n")
        group = None
        for s in self.specs:
            if s.group != group:
                group = s.group
                print(f"[{group}]")
            mark = "OK " if self.lib.has(s.name) else ("-- " if not s.required else "!! ")
            nvar = len(self.lib.files(s.name))
            extra = f" ({nvar} variants)" if nvar > 1 else ""
            print(f"  {mark} {s.name:<24}{'' if s.required else '(optional) '}{extra}")
        print("\n  OK = captured, !! = required & missing, -- = optional & missing")
        d = DigitReader(self.cfg.paths.templates_dir / "digits", self.calib.get("fonts", {}))
        print("\nDigit fonts:")
        for font in DIGIT_FONTS:
            chars = "".join(sorted(d.known_chars(font)))
            print(f"  {font:<9} {'learned: ' + chars if chars else 'NOT learned'}")
        print(f"\nCalibration: {'done' if self.calib.get('_calibrated') else 'defaults (run `python run.py calibrate`)'}")

    # ------------------------------------------------------------ capture
    def capture(self, name: str, variant: bool = False, box: tuple[int, int, int, int] | None = None) -> bool:
        spec = self.spec_by_name.get(name)
        if spec:
            print(f"\n== {name} ==\n  Screen : {spec.where}\n  Select : {spec.crop}")
        screen = self.shot()
        if box is None:
            box = select_roi(screen.img, f"crop {name}")
        if not box:
            print("  cancelled")
            return False
        x, y, w, h = box
        if w < 6 or h < 6:
            print("  box too small - try again")
            return False
        crop = screen.img[y:y + h, x:x + w].copy()
        norm_box = (x / screen.w, y / screen.h, (x + w) / screen.w, (y + h) / screen.h)
        path = self.lib.save(name, crop, screen.w, screen.h, norm_box,
                             threshold=spec.threshold if spec else None, variant=variant)
        print(f"  saved {path.name} ({w}x{h}px at {x},{y}; screen {screen.w}x{screen.h})")
        self.verify_one(name)
        return True

    def verify_one(self, name: str) -> None:
        screen = self.shot()
        best = self.vision.best(screen, name)
        thr = self.vision._threshold(name, None)
        if not best:
            print("  could not match (template larger than screen?)")
            return
        all_hits = self.vision.find_all(screen, name, threshold=max(0.5, thr - 0.05))
        verdict = "OK" if best.score >= thr else "BELOW THRESHOLD"
        print(f"  verify: best score {best.score:.3f} (threshold {thr:.2f}) at {best.center} -> {verdict}")
        if len(all_hits) > 1 and not name.startswith(("icon_", "gem_icon", "storage_", "quick_train_button")):
            print(f"  warning: {len(all_hits)} places look similar - crop something more distinctive")
        img = Vision.annotate(screen, all_hits or [best])
        cv2.imwrite(str(self.out_dir / f"verify_{name}.png"), img)

    def verify_all(self) -> None:
        screen = self.shot()
        rows, hits = [], []
        for name in self.lib.names():
            m = self.vision.best(screen, name)
            thr = self.vision._threshold(name, None)
            if m:
                rows.append((m.score, name, thr))
                if m.score >= thr:
                    hits.append(m)
        state, _ = self.vision.detect_state(screen)
        print(f"\nDetected screen state: {state.value}\n")
        for score, name, thr in sorted(rows, reverse=True):
            print(f"  {'MATCH' if score >= thr else '     '} {score:.3f} (thr {thr:.2f})  {name}")
        out = self.out_dir / "verify_all.png"
        cv2.imwrite(str(out), Vision.annotate(screen, hits))
        print(f"\nAnnotated screenshot: {out}")

    def guided(self) -> None:
        print("\nGuided capture. For each template: open the described screen in BlueStacks,\n"
              "then press ENTER to screenshot and crop.  s = skip, q = quit.\n")
        if not gui_available():
            print("No GUI available for cropping. Use `templates grid` + `capture NAME --box X,Y,W,H`.")
            return
        todo = [s for s in self.specs if not self.lib.has(s.name)]
        todo.sort(key=lambda s: (not s.required, s.group))
        for s in todo:
            print(f"\n[{s.group}] {s.name}{'' if s.required else ' (optional)'}\n"
                  f"  Screen : {s.where}\n  Select : {s.crop}")
            a = ask("  ENTER = capture, s = skip, q = quit > ").lower()
            if a == "q":
                break
            if a == "s":
                continue
            while not self.capture(s.name):
                if ask("  retry? [Y/n] > ").lower() == "n":
                    break
        self.status()

    def grid(self) -> None:
        screen = self.shot()
        out = self.out_dir / "grid.png"
        cv2.imwrite(str(out), draw_grid(screen.img))
        print(f"Saved {out} ({screen.w}x{screen.h}). Read pixel coordinates off the grid and use "
              f"`capture NAME --box X,Y,W,H`.")

    # ------------------------------------------------------------- digits
    def learn_digits(self, font: str, regions: list[str] | None = None) -> None:
        if font not in DIGIT_FONTS:
            print(f"unknown font '{font}'. Fonts: {', '.join(DIGIT_FONTS)}")
            return
        where, default_regions = DIGIT_FONTS[font]
        regions = regions or default_regions
        reader = DigitReader(self.cfg.paths.templates_dir / "digits", self.calib.get("fonts", {}))
        print(f"\nLearning '{font}' digits. Open: {where}.")
        print("Tip: learn from numbers that together contain every digit 0-9"
              + (" and '/'." if font in ("builder", "capacity") else "."))
        while True:
            if ask("ENTER = screenshot, q = done > ").lower() == "q":
                break
            screen = self.shot()
            crops = []
            if regions and self.calib.get("_calibrated"):
                for r in regions:
                    crops.append((r, screen.crop(self.vision.region(r))[0]))
            else:
                box = select_roi(screen.img, f"select a {font} number") if gui_available() else None
                if not box:
                    print("  (no box - calibrate regions first or use a GUI)")
                    continue
                x, y, w, h = box
                crops.append(("selection", screen.img[y:y + h, x:x + w]))
            for rname, crop in crops:
                mask = reader.binarize(crop, font)
                boxes = reader.segment(mask)
                prev = np.hstack([cv2.resize(crop, (crop.shape[1] * 3, crop.shape[0] * 3)),
                                  cv2.cvtColor(cv2.resize(mask, (crop.shape[1] * 3, crop.shape[0] * 3)),
                                               cv2.COLOR_GRAY2BGR)])
                p = self.out_dir / f"digits_{font}_{rname}.png"
                cv2.imwrite(str(p), prev)
                current = reader.read(crop, font)
                print(f"  {rname}: {len(boxes)} glyphs found, currently reads '{current.text}'"
                      f"{' (ambiguous)' if current.ambiguous else ''}. Preview: {p}")
                truth = ask("  type the number exactly as shown (e.g. 123456 or 3/5), ENTER = skip > ")
                if not truth:
                    continue
                try:
                    n = reader.learn(crop, font, truth)
                    print(f"  learned {n} glyphs -> now reads '{reader.read(crop, font).text}'")
                except ValueError as e:
                    print(f"  could not learn: {e}\n  -> tune fonts.{font}.v_min / s_max in calibration.json "
                          f"(see the preview mask: glyphs must be separate white blobs)")

    # --------------------------------------------------------- calibration
    def calibrate_regions(self, names: list[str] | None = None) -> None:
        if not gui_available():
            print("Calibration needs a GUI window. Alternatively edit calibration.json by hand "
                  "using `templates grid` to read coordinates.")
            return
        names = names or list(REGION_HELP)
        print("\nRegion calibration. For each region open the named screen, press ENTER, drag a box.\n"
              "s = skip (keep current), q = stop.\n")
        for name in names:
            if name not in REGION_HELP:
                print(f"unknown region {name}")
                continue
            screen_name, desc = REGION_HELP[name]
            print(f"[{name}] screen: {screen_name}\n  select: {desc}  (current {self.calib['regions'].get(name)})")
            a = ask("  ENTER / s / q > ").lower()
            if a == "q":
                break
            if a == "s":
                continue
            screen = self.shot()
            box = select_roi(screen.img, f"region {name}")
            if not box:
                continue
            x, y, w, h = box
            self.calib["regions"][name] = [round(x / screen.w, 4), round(y / screen.h, 4),
                                           round((x + w) / screen.w, 4), round((y + h) / screen.h, 4)]
            self.calib["_calibrated"] = True
            save_calibration(self.cfg.paths.calibration_file, self.calib)
            print(f"  saved {name} = {self.calib['regions'][name]}")
        self.show_regions()

    def calibrate_diamond(self, corners: list[tuple[float, float]] | None = None) -> None:
        labels = ["left corner", "top corner", "right corner", "bottom corner"]
        screen = self.shot()
        if corners is None:
            print("\nOpen the scouting screen of any base (default zoom). Click the 4 outer corners of the\n"
                  "grass diamond (where deploying is possible) in this order: left, top, right, bottom.\n"
                  "Corners that are off-screen: click at the screen edge where the line leaves the screen.")
            if not gui_available():
                print("No GUI - pass corners with --corners x,y,x,y,x,y,x,y (normalised 0..1).")
                return
            pts = pick_points(screen.img, labels, "diamond")
            if not pts:
                return
            corners = [(p[0] / screen.w, p[1] / screen.h) for p in pts]
        self.calib["diamond"] = {k: [round(c[0], 4), round(c[1], 4)]
                                 for k, c in zip(("left", "top", "right", "bottom"), corners)}
        save_calibration(self.cfg.paths.calibration_file, self.calib)
        from geometry import MapGeometry
        img = MapGeometry(self.calib["diamond"]).draw(screen.img)
        out = self.out_dir / "diamond.png"
        cv2.imwrite(str(out), img)
        print(f"Saved diamond {self.calib['diamond']}\nPreview: {out}")

    def show_regions(self) -> Path:
        screen = self.shot()
        regions = {k: tuple(v) for k, v in self.calib["regions"].items() if k != "builder_row_cost"}
        img = Vision.annotate(screen, [], regions=regions)
        out = self.out_dir / "regions.png"
        cv2.imwrite(str(out), img)
        print(f"Regions drawn on the current screen: {out}")
        return out
