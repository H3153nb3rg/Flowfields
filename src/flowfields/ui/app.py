"""Live editor built with Dear PyGui.

Left: one slider per parameter, grouped like the presets. Right: the whole
sheet, redrawn in the background as you drag, and a 100% detail of the print.
Ctrl+click a slider to type an exact value. Under "Composed field", clicks
on the sheet place vortices, attractors and repellers; drag one to move it,
right-click it to delete it.

Keys: Ctrl+Z undo, Ctrl+Y redo, Ctrl+S save preset, Ctrl+E export,
Delete removes the selected feature."""

from __future__ import annotations

import copy
import threading
import time
from datetime import datetime
from pathlib import Path

import dearpygui.dearpygui as dpg
import numpy as np

from ..color import hex_to_rgb, palette, rgb_to_hex
from ..export import export
from ..image import swatches
from ..params import Feature, Params
from ..render.raster import MM_PER_INCH
from ..scene import build_scene
from . import features as feat
from .history import History
from .preview import Preview, SceneCache, detail, make_preview
from .schema import CONTROLS, FEATURE_CONTROLS, PAPER, SECTIONS, Control, get_value, set_value
from .worker import LatestWorker

CONTROLS_W = 440
CLICK_DETAIL = "move the 100% detail"
CLICK_FEATURES = "place and move features"
MARK_COLOR = (230, 60, 40, 255)
MARK_SELECTED = (30, 120, 230, 255)
DETAIL_PX = 512
EXPORT_KINDS = {
    "PNG colour": (".png", 8),
    "TIFF colour, 16-bit": (".tif", 16),
    "TIFF colour, 8-bit": (".tif", 8),
    "SVG mono (plotter)": (".svg", 8),
    "SVG pen layers (plotter)": (".svg", 8),
    "MP4 animation": (".mp4", 8),
}


def _tag(c: Control) -> str:
    return "ctl:" + c.key


class App:
    def __init__(self, preset: Path | None):
        self.preset_dir = (preset.parent if preset else Path("presets")).resolve()
        self.name = preset.stem if preset else "untitled"
        self.params = Params.from_json(preset) if preset else Params()
        self.history = History(self.params)
        self.cache = SceneCache()
        self.preview: Preview | None = None
        self.detail_center: tuple[float, float] | None = None
        self.textures: dict[str, tuple[str, tuple[int, int]]] = {}
        self.tex_id = 0
        self.view_size = (900, 900)
        self.exporting = False
        self.export_msg: str | None = None
        self.export_done = False
        self.preview_worker = LatestWorker(self._compute_preview, "preview")
        self.detail_worker = LatestWorker(self._compute_detail, "detail")
        self.selected: int | None = None  # feature of the composed field shown in the panel
        self.dragging: int | None = None

    # ---------- background work ----------

    def _compute_preview(self, job):
        params, w, h = job
        return make_preview(params, w, h, self.cache)

    def _compute_detail(self, job):
        scene, cx, cy, dpi = job
        return detail(scene, cx, cy, DETAIL_PX, dpi)

    def request_preview(self) -> None:
        w, h = self.view_size
        self.preview_worker.submit((copy.deepcopy(self.params), max(64, w), max(64, h)))

    def request_detail(self) -> None:
        if self.preview is None or self.detail_center is None or not dpg.get_value("show_detail"):
            return
        self.detail_worker.submit((self.preview.scene, *self.detail_center, dpg.get_value("detail_dpi")))

    # ---------- parameter changes ----------

    def on_control(self, sender, value, c: Control) -> None:
        if c.kind == "color":
            rgb = [v / 255.0 if max(value[:3]) > 1.0 else v for v in value[:3]]
            value = rgb_to_hex(rgb)
        self.set_params(set_value(self.params, c, value), c.key)

    def set_params(self, p: Params, key: str = "", record: bool = True) -> None:
        self.params = p
        if record:
            self.history.push(p, key)
        self.update_swatches()
        self.update_export_info()
        self.draw_overlay()
        self.request_preview()

    def sync_widgets(self) -> None:
        for c in CONTROLS:
            v = get_value(self.params, c)
            if c.kind == "color":
                v = [x * 255 for x in hex_to_rgb(v)] + [255]
            dpg.set_value(_tag(c), v)
        dpg.set_value("paper", self._paper_name())
        self.refresh_features()

    def load_params(self, p: Params, record: bool = True) -> None:
        self.set_params(p, record=record)
        self.sync_widgets()

    def undo(self, *_):
        p = self.history.undo()
        if p is not None:
            self.load_params(p, record=False)

    def redo(self, *_):
        p = self.history.redo()
        if p is not None:
            self.load_params(p, record=False)

    def new_seed(self, sender, app_data, c: Control) -> None:
        self.set_params(set_value(self.params, c, np.random.randint(0, 100000)), "")
        dpg.set_value(_tag(c), get_value(self.params, c))

    def shuffle_all_seeds(self, *_):
        p = self.params
        for c in CONTROLS:
            if c.kind == "seed":
                p = set_value(p, c, np.random.randint(0, 100000))
        self.load_params(p)

    # ---------- paper ----------

    def _paper_name(self) -> str:
        w, h = self.params.canvas.width_mm, self.params.canvas.height_mm
        for name, (pw, ph) in PAPER.items():
            if {round(w), round(h)} == {round(pw), round(ph)}:
                return name
        return "custom"

    def on_paper(self, sender, name):
        if name not in PAPER:
            return
        w, h = PAPER[name]
        if self.params.canvas.width_mm > self.params.canvas.height_mm:
            w, h = h, w
        self._set_canvas(w, h)

    def on_rotate(self, *_):
        self._set_canvas(self.params.canvas.height_mm, self.params.canvas.width_mm)

    def _set_canvas(self, w: float, h: float) -> None:
        p = copy.deepcopy(self.params)
        p.canvas.width_mm, p.canvas.height_mm = w, h
        self.load_params(p)

    # ---------- presets ----------

    def preset_names(self) -> list[str]:
        return sorted(f.stem for f in self.preset_dir.glob("*.json")) if self.preset_dir.is_dir() else []

    def on_preset(self, sender, name):
        path = self.preset_dir / f"{name}.json"
        self.open_preset(path)

    def open_preset(self, path: Path) -> None:
        try:
            p = Params.from_json(path)
        except Exception as e:  # bad JSON or unknown keys
            self.say(f"Could not load {path.name}: {e}")
            return
        self.name = path.stem
        dpg.set_value("export_name", self.name)
        self.load_params(p)
        self.say(f"Loaded {path}")

    def save_preset(self, path: Path) -> None:
        path = path.with_suffix(".json")
        self.params.to_json(path)
        self.name = path.stem
        self.preset_dir = path.parent.resolve()
        dpg.configure_item("preset_combo", items=self.preset_names())
        dpg.set_value("preset_combo", self.name)
        self.say(f"Saved {path}")

    def on_image_path(self, path: str) -> None:
        c = next(c for c in CONTROLS if c.kind == "path")
        self.set_params(set_value(self.params, c, path), c.key)
        dpg.set_value(_tag(c), get_value(self.params, c))

    def on_file_dialog(self, sender, app_data, mode: str):
        path = Path(app_data["file_path_name"])
        if mode == "image":
            self.on_image_path(str(path))
        elif mode == "open":
            self.open_preset(path)
        else:
            self.save_preset(path)

    # ---------- export ----------

    def export_path(self) -> Path:
        ext, _ = EXPORT_KINDS[dpg.get_value("export_kind")]
        folder = Path(dpg.get_value("export_dir")).expanduser()
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return folder / f"{dpg.get_value('export_name') or 'flowfield'}-{stamp}{ext}"

    def update_export_info(self, *_):
        kind = dpg.get_value("export_kind")
        c = self.params.canvas
        a = self.params.animation
        if kind.startswith("SVG mono"):
            text = f"{c.width_mm:.0f} x {c.height_mm:.0f} mm, black, one path per line"
        elif kind.startswith("SVG"):
            pens = self.params.plotter.pens.strip() or f"up to {self.params.plotter.max_pens} from the colours"
            text = f"{c.width_mm:.0f} x {c.height_mm:.0f} mm, one layer per pen ({pens})"
        elif kind.startswith("MP4"):
            text = (f"{a.width_px} x {a.height_px} px, {a.fps} fps, {a.duration_s:g} s "
                    f"({round(a.duration_s * a.fps)} frames, settings under Animation)")
        else:
            k = dpg.get_value("export_dpi") / MM_PER_INCH
            w, h = round(c.width_mm * k), round(c.height_mm * k)
            text = f"{w} x {h} px ({w * h / 1e6:.1f} MP) at {dpg.get_value('export_dpi'):.0f} dpi"
        dpg.set_value("export_info", text)

    def start_export(self, *_):
        if self.exporting:
            return
        out = self.export_path()
        _, bits = EXPORT_KINDS[dpg.get_value("export_kind")]
        dpi = float(dpg.get_value("export_dpi"))
        params = copy.deepcopy(self.params)
        if out.suffix == ".svg":
            params.plotter.layers = "pens" if "pen layers" in dpg.get_value("export_kind") else "mono"
        self.exporting = True
        dpg.configure_item("export_btn", enabled=False)
        self.say(f"Exporting {out.name}...")
        t0 = time.perf_counter()

        def progress(i, n):
            el = time.perf_counter() - t0
            self.export_msg = f"Exporting {out.name}: frame {i}/{n}, about {el / i * (n - i):.0f} s left"

        def run():
            nonlocal t0
            t0 = time.perf_counter()
            try:
                if out.suffix == ".mp4":
                    from ..animate import save_mp4
                    save_mp4(params, out, progress=progress)
                    params.to_json(out.with_suffix(".mp4.json"))
                else:
                    export(build_scene(params), params, out, dpi, bits)
                self.export_msg = f"Wrote {out} in {time.perf_counter() - t0:.1f} s"
            except Exception as e:
                self.export_msg = f"Export failed: {e}"
            self.exporting = False
            self.export_done = True

        threading.Thread(target=run, daemon=True).start()

    # ---------- view ----------

    def say(self, text: str) -> None:
        dpg.set_value("status_msg", text)

    def update_swatches(self) -> None:
        dpg.delete_item("swatches", children_only=True)
        try:
            cols = swatches(self.params)  # the picture's palette when it gives the colours
        except (OSError, ValueError):
            cols = palette(self.params.color)
        w = (CONTROLS_W - 40) / max(1, len(cols))
        for i, rgb in enumerate(cols):
            c = [int(v * 255) for v in rgb] + [255]
            dpg.draw_rectangle((i * w, 0), ((i + 1) * w - 2, 22), color=c, fill=c, parent="swatches")

    def show_texture(self, image: str, rgba: np.ndarray) -> None:
        """Update the image's texture in place, or replace it when the size changed."""
        h, w = rgba.shape[:2]
        flat = rgba.ravel()
        tag, size = self.textures.get(image, (None, None))
        if size == (w, h):
            dpg.set_value(tag, flat)
            return
        self.tex_id += 1
        new = f"{image}_tex{self.tex_id}"
        dpg.add_raw_texture(w, h, flat, format=dpg.mvFormat_Float_rgba, tag=new, parent="textures")
        if image == "sheet":  # a drawlist, so the feature markers can go on top
            dpg.configure_item("sheet", width=w, height=h)
            dpg.configure_item("sheet_img", texture_tag=new, pmax=(w, h))
        else:
            dpg.configure_item(image, texture_tag=new, width=w, height=h)
        if tag is not None:
            dpg.delete_item(tag)
        self.textures[image] = (new, (w, h))

    # ---------- mouse on the sheet ----------

    def _sheet_mouse(self) -> tuple[float, float] | None:
        """Mouse position in sheet pixels, or None when it is not over the sheet."""
        if self.preview is None or not dpg.is_item_visible("sheet"):
            return None
        mx, my = dpg.get_mouse_pos(local=False)
        x0, y0 = dpg.get_item_rect_min("sheet")
        w, h = dpg.get_item_rect_size("sheet")
        x, y = mx - x0, my - y0
        if not (0 <= x < w and 0 <= y < h):
            return None
        return x, y

    def _editing_features(self) -> bool:
        return dpg.get_value("click_mode") == CLICK_FEATURES

    def on_mouse_down(self, sender, button):
        pos = self._sheet_mouse()
        if pos is None:
            return
        if not self._editing_features():
            if button == dpg.mvMouseButton_Left:
                self.on_sheet_click(*pos)
            return
        dpi = self.preview.dpi
        i = feat.hit(self.params, *pos, dpi)
        if button == dpg.mvMouseButton_Right:
            if i is not None:
                self.delete_feature(i)
            return
        if button != dpg.mvMouseButton_Left:
            return
        if i is None:
            tmpl = self._template()
            p, i = feat.add(self.params, *pos, dpi, tmpl)
            self.set_params(p, f"feature.add.{len(p.field.features)}")
            self.say(f"Added a {tmpl.kind}. Drag it to move it, right-click it to delete it.")
        self.selected = i
        self.dragging = i
        self.refresh_features()

    def on_mouse_move(self, *_):
        if self.dragging is None:
            return
        if not dpg.is_mouse_button_down(dpg.mvMouseButton_Left):
            self.dragging = None
            return
        mx, my = dpg.get_mouse_pos(local=False)
        x0, y0 = dpg.get_item_rect_min("sheet")
        i = self.dragging
        if i >= len(self.params.field.features):
            self.dragging = None
            return
        self.set_params(feat.move(self.params, i, mx - x0, my - y0, self.preview.dpi), f"feature.move.{i}")
        self._sync_feature_widgets()

    def on_mouse_release(self, *_):
        self.dragging = None

    def on_delete_key(self, *_):
        if self.selected is not None and self._editing_features():
            self.delete_feature(self.selected)

    # ---------- composed field ----------

    def _template(self) -> Feature:
        """A new feature gets the kind picked in the panel and, if one is
        selected, its other settings, so a row of equal vortices is quick."""
        kind = dpg.get_value("new_kind")
        fs = self.params.field.features
        base = fs[self.selected] if self.selected is not None and self.selected < len(fs) else Feature()
        return Feature(**{**base.__dict__, "kind": kind})

    def delete_feature(self, i: int) -> None:
        self.set_params(feat.remove(self.params, i), "")
        self.selected = None if not self.params.field.features else min(i, len(self.params.field.features) - 1)
        self.dragging = None
        self.refresh_features()

    def clear_features(self, *_):
        if self.params.field.features:
            p = copy.deepcopy(self.params)
            p.field.features = []
            self.selected = None
            self.set_params(p, "")
            self.refresh_features()

    def on_select_feature(self, sender, label):
        names = self._feature_names()
        self.selected = names.index(label) if label in names else None
        self.refresh_features()

    def on_feature_control(self, sender, value, c: Control) -> None:
        if self.selected is None:
            return
        self.set_params(feat.set_feature_value(self.params, self.selected, c, value), f"feature.{self.selected}.{c.path}")

    def _feature_names(self) -> list[str]:
        return [f"{i + 1}: {f.kind} at {f.x:.2f}, {f.y:.2f}" for i, f in enumerate(self.params.field.features)]

    def _sync_feature_widgets(self) -> None:
        fs = self.params.field.features
        if self.selected is None or self.selected >= len(fs):
            return
        f = fs[self.selected]
        for c in FEATURE_CONTROLS:
            dpg.set_value("feat:" + c.path, getattr(f, c.path))
        names = self._feature_names()
        dpg.configure_item("feature_select", items=names)
        dpg.set_value("feature_select", names[self.selected])

    def refresh_features(self) -> None:
        """Rebuild the list and the panel of the selected feature."""
        fs = self.params.field.features
        if self.selected is not None and self.selected >= len(fs):
            self.selected = len(fs) - 1 if fs else None
        names = self._feature_names()
        dpg.configure_item("feature_select", items=names)
        dpg.set_value("feature_select", names[self.selected] if self.selected is not None else "")
        dpg.configure_item("feature_panel", show=self.selected is not None)
        if self.selected is not None:
            self._sync_feature_widgets()
        self.draw_overlay()

    def draw_overlay(self) -> None:
        if not dpg.does_item_exist("overlay"):
            return
        dpg.delete_item("overlay", children_only=True)
        if self.preview is None or not dpg.get_value("show_markers"):
            return
        dpi = self.preview.dpi
        for i, f in enumerate(self.params.field.features):
            m = feat.marker(self.params, f, dpi)
            col = MARK_SELECTED if i == self.selected else MARK_COLOR
            ring = (*col[:3], 110)
            dpg.draw_circle(m["center"], m["radius"], color=ring, thickness=1, parent="overlay")
            dpg.draw_circle(m["center"], 5, color=col, fill=(255, 255, 255, 200), thickness=2, parent="overlay")
            for a, b in m["arrows"]:
                dpg.draw_arrow(b, a, color=col, thickness=2, size=5, parent="overlay")
            dpg.draw_text((m["center"][0] + 7, m["center"][1] - 18), str(i + 1), color=col, size=14,
                          parent="overlay")

    def on_sheet_click(self, x: float, y: float):
        k = MM_PER_INCH / self.preview.dpi
        self.detail_center = (x * k, y * k)
        if not dpg.get_value("show_detail"):
            dpg.set_value("show_detail", True)
            self.on_show_detail()
        self.request_detail()

    def on_show_detail(self, *_):
        dpg.configure_item("detail_group", show=dpg.get_value("show_detail"))
        self.on_resize()
        self.request_detail()

    def on_resize(self, *_):
        vw, vh = dpg.get_viewport_client_width(), dpg.get_viewport_client_height()
        extra = DETAIL_PX + 24 if dpg.get_value("show_detail") else 0
        self.view_size = (max(64, vw - CONTROLS_W - extra - 40), max(64, vh - 70))
        self.request_preview()

    def poll(self) -> None:
        r = self.preview_worker.poll()
        if r is not None:
            _, pv, err = r
            if err:
                self.say(err.strip().splitlines()[-1])
            else:
                first = self.preview is None
                self.preview = pv
                self.show_texture("sheet", pv.rgba)
                self.draw_overlay()
                t = " | ".join(f"{k} {v:.2f}s" for k, v in pv.timings.items())
                dpg.set_value("status_info", f"{len(pv.scene.lines)} lines | {t}")
                if first and self.detail_center is None:
                    self.detail_center = (pv.scene.width_mm / 2, pv.scene.height_mm / 2)
                self.request_detail()
        dpg.set_value("status_busy", "drawing..." if self.preview_worker.working else "")
        d = self.detail_worker.poll()
        if d is not None and d[2] is None:
            self.show_texture("detail", d[1])
        if self.export_msg:
            self.say(self.export_msg)
            self.export_msg = None
        if self.export_done:
            self.export_done = False
            dpg.configure_item("export_btn", enabled=True)

    # ---------- layout ----------

    def build(self) -> None:
        dpg.add_texture_registry(tag="textures")
        blank = np.ones(4 * 4 * 4, dtype=np.float32)
        dpg.add_raw_texture(4, 4, blank, format=dpg.mvFormat_Float_rgba, tag="blank", parent="textures")

        for mode in ("open", "save"):
            with dpg.file_dialog(directory_selector=False, show=False, tag=f"dlg_{mode}", width=700, height=450,
                                 default_path=str(self.preset_dir), callback=self.on_file_dialog, user_data=mode,
                                 default_filename=self.name if mode == "save" else ""):
                dpg.add_file_extension(".json")
        with dpg.file_dialog(directory_selector=False, show=False, tag="dlg_image", width=700, height=450,
                             callback=self.on_file_dialog, user_data="image"):
            dpg.add_file_extension("Pictures (*.png *.jpg *.jpeg *.tif *.tiff *.webp *.bmp){.png,.jpg,.jpeg,.tif,.tiff,.webp,.bmp}")
            dpg.add_file_extension(".*")

        with dpg.window(tag="main"):
            with dpg.group(horizontal=True):
                with dpg.child_window(width=CONTROLS_W, tag="controls"):
                    self._build_top()
                    for title, controls in SECTIONS:
                        with dpg.collapsing_header(label=title, default_open=title in (
                                "Field", "Composed field", "Seeding & tracing", "Ribbons (phase 2)")
                                or (title == "Image map" and bool(self.params.image.path))):
                            if title == "Canvas":
                                with dpg.group(horizontal=True):
                                    dpg.add_combo(["custom", *PAPER], tag="paper", width=120,
                                                  default_value=self._paper_name(), callback=self.on_paper)
                                    dpg.add_button(label="portrait / landscape", callback=self.on_rotate)
                            for c in controls:
                                self._build_control(c)
                            if title == "Stroke & colour":
                                dpg.add_drawlist(CONTROLS_W - 40, 24, tag="swatches")
                            if title == "Composed field":
                                self._build_features()
                    self._build_export()
                with dpg.group():
                    with dpg.group(horizontal=True):
                        with dpg.drawlist(64, 64, tag="sheet"):
                            dpg.draw_image("blank", (0, 0), (64, 64), tag="sheet_img")
                            dpg.add_draw_layer(tag="overlay")
                        with dpg.group(tag="detail_group"):
                            dpg.add_text("100% detail. Click the sheet to move it.")
                            dpg.add_image("blank", tag="detail", width=DETAIL_PX, height=DETAIL_PX)
                            dpg.add_input_float(label="detail dpi", tag="detail_dpi", default_value=360, width=120,
                                                step=0, format="%.0f", callback=lambda *_: self.request_detail())
                    with dpg.group(horizontal=True):
                        dpg.add_text("", tag="status_busy", color=(230, 160, 60))
                        dpg.add_text("", tag="status_info", color=(150, 150, 150))
                    dpg.add_text("Ctrl+click a slider to type a value | Ctrl+Z / Ctrl+Y undo, redo",
                                 tag="status_msg", wrap=0)

        with dpg.handler_registry():
            dpg.add_mouse_click_handler(callback=self.on_mouse_down)
            dpg.add_mouse_move_handler(callback=self.on_mouse_move)
            dpg.add_mouse_release_handler(button=dpg.mvMouseButton_Left, callback=self.on_mouse_release)
            dpg.add_key_press_handler(dpg.mvKey_Delete, callback=self.on_delete_key)
            for key, fn in ((dpg.mvKey_Z, self.undo), (dpg.mvKey_Y, self.redo),
                            (dpg.mvKey_S, lambda *_: dpg.show_item("dlg_save")),
                            (dpg.mvKey_E, self.start_export)):
                dpg.add_key_press_handler(key, callback=self._ctrl(fn))

        self.update_swatches()
        self.update_export_info()
        self.refresh_features()

    def _ctrl(self, fn):
        def handler(*args):
            if dpg.is_key_down(dpg.mvKey_ModCtrl):
                fn()
        return handler

    def _build_top(self) -> None:
        with dpg.group(horizontal=True):
            dpg.add_combo(self.preset_names(), tag="preset_combo", default_value=self.name, width=150,
                          callback=self.on_preset)
            dpg.add_button(label="Open...", callback=lambda: dpg.show_item("dlg_open"))
            dpg.add_button(label="Save...", callback=lambda: dpg.show_item("dlg_save"))
            dpg.add_button(label="Defaults", callback=lambda: self.load_params(Params()))
        with dpg.group(horizontal=True):
            dpg.add_button(label="Undo", callback=self.undo)
            dpg.add_button(label="Redo", callback=self.redo)
            dpg.add_button(label="New seeds everywhere", callback=self.shuffle_all_seeds)
            dpg.add_checkbox(label="100% detail", tag="show_detail", default_value=True,
                             callback=self.on_show_detail)

    def _build_control(self, c: Control) -> None:
        v = get_value(self.params, c)
        kw = dict(label=c.label, tag=_tag(c), callback=self.on_control, user_data=c)
        if c.kind == "float":
            dpg.add_slider_float(default_value=v, min_value=c.lo, max_value=c.hi, format=c.fmt, width=220,
                                 clamped=False, **kw)
        elif c.kind == "int":
            dpg.add_slider_int(default_value=v, min_value=int(c.lo), max_value=int(c.hi), width=220, **kw)
        elif c.kind == "bool":
            dpg.add_checkbox(default_value=v, **kw)
        elif c.kind == "choice":
            dpg.add_combo(list(c.choices), default_value=v, width=220, **kw)
        elif c.kind == "color":
            dpg.add_color_edit([x * 255 for x in hex_to_rgb(v)] + [255], no_alpha=True, width=220, **kw)
        elif c.kind == "seed":
            with dpg.group(horizontal=True):
                dpg.add_input_int(default_value=v, width=150, step=1, **kw)
                dpg.add_button(label="new", callback=self.new_seed, user_data=c)
        elif c.kind == "path":
            with dpg.group(horizontal=True):
                dpg.add_input_text(default_value=v, width=170, on_enter=True, hint="none", **kw)
                dpg.add_button(label="...", callback=lambda: dpg.show_item("dlg_image"))
                dpg.add_button(label="x", callback=lambda: self.on_image_path(""))
        elif c.kind == "text":
            dpg.add_input_text(default_value=v, width=220, on_enter=True, hint="none", **kw)
        if c.tip:
            with dpg.tooltip(_tag(c)):
                dpg.add_text(c.tip)

    def _build_features(self) -> None:
        dpg.add_text("Clicks on the sheet:", color=(150, 150, 150))
        dpg.add_radio_button([CLICK_DETAIL, CLICK_FEATURES], tag="click_mode", default_value=CLICK_DETAIL,
                             callback=lambda *_: self.say(
                                 "Click to add, drag to move, right-click or Delete to remove."
                                 if self._editing_features() else "Click the sheet to move the 100% detail."))
        with dpg.group(horizontal=True):
            dpg.add_combo(list(FEATURE_CONTROLS[0].choices), tag="new_kind", default_value="vortex", width=110,
                          label="new")
            dpg.add_checkbox(label="show markers", tag="show_markers", default_value=True,
                             callback=lambda *_: self.draw_overlay())
            dpg.add_button(label="remove all", callback=self.clear_features)
        dpg.add_combo([], tag="feature_select", width=220, label="feature", callback=self.on_select_feature)
        with dpg.group(tag="feature_panel", show=False):
            for c in FEATURE_CONTROLS:
                kw = dict(label=c.label, tag="feat:" + c.path, callback=self.on_feature_control, user_data=c)
                v = getattr(Feature(), c.path)
                if c.kind == "float":
                    dpg.add_slider_float(default_value=v, min_value=c.lo, max_value=c.hi, format=c.fmt, width=220,
                                         clamped=False, **kw)
                elif c.kind == "bool":
                    dpg.add_checkbox(default_value=v, **kw)
                elif c.kind == "choice":
                    dpg.add_combo(list(c.choices), default_value=v, width=220, **kw)
                if c.tip:
                    with dpg.tooltip("feat:" + c.path):
                        dpg.add_text(c.tip)
            dpg.add_button(label="delete this feature",
                           callback=lambda *_: self.selected is not None and self.delete_feature(self.selected))

    def _build_export(self) -> None:
        with dpg.collapsing_header(label="Export", default_open=True):
            dpg.add_combo(list(EXPORT_KINDS), tag="export_kind", default_value="PNG colour", width=220,
                          label="format", callback=self.update_export_info)
            dpg.add_input_float(label="dpi", tag="export_dpi", default_value=360, width=220, step=0,
                                format="%.0f", callback=self.update_export_info)
            dpg.add_input_text(label="folder", tag="export_dir", default_value=str(Path("out").resolve()), width=220)
            dpg.add_input_text(label="name", tag="export_name", default_value=self.name, width=220)
            dpg.add_text("", tag="export_info", color=(150, 150, 150))
            dpg.add_button(label="Export", tag="export_btn", callback=self.start_export, width=120)
            dpg.add_text("A .json with the parameters is written next to every export.", color=(150, 150, 150),
                         wrap=CONTROLS_W - 30)


def run(preset: Path | None = None, width: int = 1600, height: int = 960, screenshot: Path | None = None) -> None:
    """Open the editor. With screenshot, save one frame once the preview is drawn and quit (for docs)."""
    dpg.create_context()
    app = App(preset)
    app.build()
    dpg.create_viewport(title="Flowfields", width=width, height=height)
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main", True)
    dpg.set_viewport_resize_callback(app.on_resize)
    app.on_resize()
    shot_at = None
    while dpg.is_dearpygui_running():
        app.poll()
        dpg.render_dearpygui_frame()
        if screenshot and app.preview is not None and not app.preview_worker.working:
            shot_at = shot_at or time.monotonic()
            if time.monotonic() - shot_at > 1.0:  # let the detail view arrive too
                dpg.output_frame_buffer(str(screenshot))
                for _ in range(3):
                    dpg.render_dearpygui_frame()
                break
    app.preview_worker.stop()
    app.detail_worker.stop()
    dpg.destroy_context()
