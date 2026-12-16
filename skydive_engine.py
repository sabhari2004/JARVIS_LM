"""
skydive_engine.py
Real-Time Desktop Awareness, UI Control, Transparent Guide Overlay, and Global Hotkeys for JARVIS
(OpenAI Skydive-inspired Linux X11/AT-SPI engine).

Features:
1. Live UI Element Inspection & Safe Cursor/Keyboard Control:
   - Discovers visible interactive widgets (buttons, links, inputs, tabs, menus) with screen bounding
     boxes via AT-SPI 2.0 (Atspi) and active window geometry via X11/wmctrl.
   - Smooth X11 XTest cursor motion, clicking, scrolling, hotkeys, and text entry.
   - Hardware Safety Override: immediately yields automation if physical mouse moves away (>28 px)
     or Escape is pressed twice within 0.7s.
2. Continuous Low-Cost Screen Context Watcher:
   - Tracks active window title, app name, top visible interactive controls, and lightweight display-hash
     diffs in Call/Skydive mode with zero VRAM cost.
3. Transparent Click-Through Guide Overlay (GTK3 + Cairo):
   - Draws a non-intrusive glowing highlight box, corner brackets, arrow pointer, and tooltip over any
     UI target so JARVIS can guide users step-by-step without stealing cursor focus.
4. Global Desktop Hotkeys:
   - Ctrl+Space toggles Live Call / Skydive attention anywhere on the desktop.
   - Double-Esc immediately aborts active desktop actions and speech.
"""

from __future__ import annotations

import difflib
import hashlib
import math
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, asdict
from typing import Any, Callable, Dict, List, Optional, Tuple


_INTERACTIVE_ROLES = {
    "push button",
    "toggle button",
    "check box",
    "radio button",
    "menu item",
    "check menu item",
    "radio menu item",
    "combo box",
    "text",
    "entry",
    "password text",
    "link",
    "page tab",
    "spin button",
    "slider",
    "list item",
    "icon",
}

_X11_KEY_ALIASES = {
    "ctrl": "Control_L",
    "control": "Control_L",
    "alt": "Alt_L",
    "shift": "Shift_L",
    "super": "Super_L",
    "win": "Super_L",
    "enter": "Return",
    "return": "Return",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "space": "space",
    "backspace": "BackSpace",
    "delete": "Delete",
    "del": "Delete",
    "up": "Up",
    "down": "Down",
    "left": "Left",
    "right": "Right",
    "home": "Home",
    "end": "End",
    "pageup": "Page_Up",
    "pagedown": "Page_Down",
}


@dataclass
class UIElement:
    name: str
    role: str
    app: str
    x: int
    y: int
    w: int
    h: int
    score: float = 0.0

    @property
    def center(self) -> Tuple[int, int]:
        return (self.x + max(1, self.w) // 2, self.y + max(1, self.h) // 2)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["cx"], d["cy"] = self.center
        return d


class SkydiveSafetyGuard:
    """Instant user override guard: halts automation on mouse movement or double-Esc."""

    def __init__(self, move_tolerance_px: float = 28.0, esc_window_sec: float = 0.7):
        self.move_tolerance_px = float(move_tolerance_px)
        self.esc_window_sec = float(esc_window_sec)
        self.abort_event = threading.Event()
        self.abort_reason: str = ""
        self._lock = threading.Lock()
        self._last_prog_pos: Optional[Tuple[int, int]] = None
        self._last_esc_ts: float = 0.0
        self._automation_active = False

    def begin_action(self) -> None:
        with self._lock:
            self.abort_event.clear()
            self.abort_reason = ""
            self._last_prog_pos = None
            self._automation_active = True

    def end_action(self) -> None:
        with self._lock:
            self._automation_active = False
            self._last_prog_pos = None

    def set_programmatic_pos(self, x: int, y: int) -> None:
        with self._lock:
            self._last_prog_pos = (int(x), int(y))

    def abort(self, reason: str = "Aborted by user.") -> None:
        with self._lock:
            self.abort_reason = reason
            self.abort_event.set()

    def is_aborted(self) -> bool:
        return self.abort_event.is_set()

    def check_pointer_override(self, current_xy: Optional[Tuple[int, int]]) -> bool:
        """Return True (and trip abort_event) if physical pointer diverged > tolerance from programmatic path."""
        if current_xy is None:
            return False
        with self._lock:
            expected = self._last_prog_pos
        if expected is None:
            return False
        dist = math.hypot(current_xy[0] - expected[0], current_xy[1] - expected[1])
        if dist > self.move_tolerance_px:
            self.abort("Physical mouse moved — yielded control.")
            return True
        return False

    def register_escape_press(self, now: Optional[float] = None) -> bool:
        """Return True and abort automation when Escape is pressed twice within esc_window_sec."""
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            delta = t - self._last_esc_ts
            self._last_esc_ts = t
            if 0.0 <= delta <= self.esc_window_sec:
                self.abort_reason = "Double-Esc safety stop."
                self.abort_event.set()
                return True
        return False


def _x11_display():
    if not os.environ.get("DISPLAY"):
        return None
    try:
        from Xlib import display
        d = display.Display()
        try:
            d.set_error_handler(lambda *_a: None)
        except Exception:
            pass
        return d
    except Exception:
        return None


def get_pointer_xy(disp=None) -> Optional[Tuple[int, int]]:
    d = disp or _x11_display()
    if d is None:
        return None
    try:
        qp = d.screen().root.query_pointer()
        return int(qp.root_x), int(qp.root_y)
    except Exception:
        return None
    finally:
        if disp is None:
            try:
                d.close()
            except Exception:
                pass


def get_active_window_info() -> Dict[str, Any]:
    """Return active window title, app name, and bounding box cleanly via Xlib / wmctrl."""
    info: Dict[str, Any] = {"title": "", "app": "", "x": 0, "y": 0, "w": 0, "h": 0}
    d = _x11_display()
    if d is not None:
        try:
            root = d.screen().root
            net_active = d.intern_atom("_NET_ACTIVE_WINDOW")
            prop = root.get_full_property(net_active, 0)
            if prop and prop.value:
                win_id = prop.value[0]
                if win_id:
                    win = d.create_resource_object("window", win_id)
                    net_name = d.intern_atom("_NET_WM_NAME")
                    utf8 = d.intern_atom("UTF8_STRING")
                    title_prop = win.get_full_property(net_name, utf8) or win.get_full_property(net_name, 0)
                    if title_prop and getattr(title_prop, "value", None):
                        val = title_prop.value
                        info["title"] = val.decode("utf-8", errors="replace") if isinstance(val, bytes) else str(val)
                    else:
                        wm_name = win.get_wm_name()
                        if wm_name:
                            info["title"] = str(wm_name)
                    wm_cls = win.get_wm_class()
                    if wm_cls:
                        info["app"] = str(wm_cls[-1] or wm_cls[0])
                    geom = win.get_geometry()
                    info["w"], info["h"] = int(geom.width), int(geom.height)
                    try:
                        trans = win.translate_coords(root, 0, 0)
                        info["x"], info["y"] = int(-trans.x), int(-trans.y)
                    except Exception:
                        pass
        except Exception:
            pass
        finally:
            try:
                d.close()
            except Exception:
                pass
    if not info["title"] and shutil.which("wmctrl") and os.environ.get("DISPLAY"):
        try:
            out = subprocess.check_output(["wmctrl", "-l"], text=True, timeout=1.5, stderr=subprocess.DEVNULL)
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            if lines:
                parts = lines[-1].split(None, 3)
                if len(parts) == 4:
                    info["title"] = parts[3]
        except Exception:
            pass
    return info


def collect_atspi_elements(
    *,
    active_app_only: bool = True,
    max_nodes: int = 380,
    max_depth: int = 12,
) -> List[UIElement]:
    """Walk the desktop AT-SPI accessibility tree to collect visible interactive UI controls."""
    if not os.environ.get("DISPLAY"):
        return []
    try:
        import gi
        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi
    except Exception:
        return []

    out: List[UIElement] = []
    try:
        desktop = Atspi.get_desktop(0)
        n_apps = desktop.get_child_count()
    except Exception:
        return []

    visited = 0

    def _walk(node, app_name: str, depth: int) -> None:
        nonlocal visited
        if visited >= max_nodes or depth > max_depth or node is None:
            return
        visited += 1
        try:
            role = (node.get_role_name() or "").lower()
            name = (node.get_name() or "").strip()
            comp = node.get_component_iface()
            if comp is not None and role in _INTERACTIVE_ROLES and name:
                ext = comp.get_extents(Atspi.CoordType.SCREEN)
                if ext.width > 4 and ext.height > 4 and ext.x >= 0 and ext.y >= 0:
                    out.append(
                        UIElement(
                            name=name,
                            role=role,
                            app=app_name,
                            x=int(ext.x),
                            y=int(ext.y),
                            w=int(ext.width),
                            h=int(ext.height),
                        )
                    )
            cnt = node.get_child_count()
            for i in range(min(cnt, 45)):
                if visited >= max_nodes:
                    break
                _walk(node.get_child_at_index(i), app_name, depth + 1)
        except Exception:
            return

    active_info = get_active_window_info() if active_app_only else {}
    active_hint = (active_info.get("app") or "").lower()

    for idx in range(n_apps):
        if visited >= max_nodes:
            break
        try:
            app_node = desktop.get_child_at_index(idx)
            app_name = (app_node.get_name() or "").strip() if app_node else ""
            if active_app_only and active_hint and active_hint not in app_name.lower() and app_name.lower() not in active_hint:
                # Check if top frame is active via state_set
                try:
                    n_wins = app_node.get_child_count()
                    has_active = any(
                        app_node.get_child_at_index(w).get_state_set().contains(Atspi.StateType.ACTIVE)
                        for w in range(min(n_wins, 5))
                    )
                    if not has_active:
                        continue
                except Exception:
                    continue
            _walk(app_node, app_name, 0)
        except Exception:
            continue
    return out


def find_ui_elements(
    query: str,
    *,
    elements: Optional[List[UIElement]] = None,
    active_app_only: bool = False,
    limit: int = 5,
) -> List[UIElement]:
    """Rank interactive UI elements matching a spoken/typed target name."""
    pool = elements if elements is not None else collect_atspi_elements(active_app_only=active_app_only)
    if not pool and active_app_only and elements is None:
        pool = collect_atspi_elements(active_app_only=False)
    q = " ".join(re.findall(r"[a-z0-9]+", (query or "").lower()))
    if not q:
        return pool[:limit]
    q_words = set(q.split())
    scored: List[UIElement] = []
    for el in pool:
        name_l = " ".join(re.findall(r"[a-z0-9]+", el.name.lower()))
        if not name_l:
            continue
        if q == name_l:
            sc = 1.0
        elif q in name_l:
            sc = 0.88 + 0.08 * (len(q) / max(1, len(name_l)))
        elif q_words and q_words <= set(name_l.split()):
            sc = 0.82
        else:
            sc = difflib.SequenceMatcher(None, q, name_l).ratio() * 0.78
        if sc >= 0.42:
            scored.append(UIElement(el.name, el.role, el.app, el.x, el.y, el.w, el.h, round(sc, 3)))
    scored.sort(key=lambda e: -e.score)
    return scored[:limit]


class DesktopGuideOverlay:
    """Transparent GTK3 + Cairo click-through highlight window for visual UI guidance."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._gtk_ready = False
        self._win = None
        self._box: Optional[Tuple[int, int, int, int, str, str]] = None
        self._hide_timer: Optional[threading.Timer] = None

    def _ensure_loop(self) -> bool:
        if not os.environ.get("DISPLAY"):
            return False
        with self._lock:
            if self._gtk_ready:
                return True
            try:
                import gi
                gi.require_version("Gtk", "3.0")
                from gi.repository import Gtk, Gdk, GLib  # noqa: F401
            except Exception:
                return False

            def _build_overlay():
                import cairo
                import gi
                gi.require_version("Gtk", "3.0")
                from gi.repository import Gtk

                win = Gtk.Window(type=Gtk.WindowType.POPUP)
                win.set_app_paintable(True)
                win.set_decorated(False)
                win.set_keep_above(True)
                win.set_accept_focus(False)
                win.set_skip_taskbar_hint(True)
                win.set_skip_pager_hint(True)
                screen = win.get_screen()
                visual = screen.get_rgba_visual()
                if visual is not None:
                    win.set_visual(visual)
                try:
                    win.input_shape_combine_region(cairo.Region())
                except Exception:
                    pass

                def _on_draw(_widget, ctx):
                    ctx.set_operator(cairo.OPERATOR_SOURCE)
                    ctx.set_source_rgba(0, 0, 0, 0)
                    ctx.paint()
                    ctx.set_operator(cairo.OPERATOR_OVER)
                    box = self._box
                    if not box:
                        return False
                    bx, by, bw, bh, label, accent = box
                    pad = 8
                    rx, ry, rw, rh = pad + 18, pad + 32, max(12, bw), max(12, bh)
                    r, g, b = (0.25, 0.85, 1.0) if accent == "cyan" else (1.0, 0.72, 0.16)

                    ctx.set_source_rgba(r, g, b, 0.14)
                    ctx.rectangle(rx, ry, rw, rh)
                    ctx.fill()

                    ctx.set_line_width(2.5)
                    ctx.set_source_rgba(r, g, b, 0.95)
                    ctx.rectangle(rx, ry, rw, rh)
                    ctx.stroke()

                    br = 10
                    ctx.set_line_width(4.0)
                    for cx, cy, sx, sy in (
                        (rx - 3, ry - 3, 1, 1),
                        (rx + rw + 3, ry - 3, -1, 1),
                        (rx - 3, ry + rh + 3, 1, -1),
                        (rx + rw + 3, ry + rh + 3, -1, -1),
                    ):
                        ctx.move_to(cx + sx * br, cy)
                        ctx.line_to(cx, cy)
                        ctx.line_to(cx, cy + sy * br)
                        ctx.stroke()

                    if label:
                        ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
                        ctx.set_font_size(13.0)
                        ext = ctx.text_extents(label)
                        pw = ext.width + 18
                        ph = 24
                        px = rx
                        py = max(4, ry - ph - 6)
                        ctx.set_source_rgba(0.05, 0.04, 0.02, 0.88)
                        ctx.rectangle(px, py, pw, ph)
                        ctx.fill()
                        ctx.set_line_width(1.5)
                        ctx.set_source_rgba(r, g, b, 0.95)
                        ctx.rectangle(px, py, pw, ph)
                        ctx.stroke()
                        ctx.set_source_rgba(1.0, 0.94, 0.78, 1.0)
                        ctx.move_to(px + 9, py + 17)
                        ctx.show_text(label)
                    return False

                win.connect("draw", _on_draw)
                self._win = win
                self._gtk_ready = True
                return win

            # CRITICAL: Never spawn a second Gtk.main() loop when pywebview already runs GTK on main thread.
            if Gtk.main_level() > 0:
                try:
                    is_main = bool(GLib.MainContext.default().is_owner())
                except Exception:
                    is_main = False
                if is_main:
                    _build_overlay()
                    return self._gtk_ready
                ready_ev = threading.Event()
                def _on_main():
                    try:
                        _build_overlay()
                    finally:
                        ready_ev.set()
                    return False
                GLib.idle_add(_on_main)
                ready_ev.wait(timeout=1.5)
                return self._gtk_ready

            ready_ev = threading.Event()
            def _run_standalone():
                try:
                    _build_overlay()
                finally:
                    ready_ev.set()
                Gtk.main()

            t = threading.Thread(target=_run_standalone, name="jarvis-skydive-overlay", daemon=True)
            t.start()
            ready_ev.wait(timeout=1.5)
            return self._gtk_ready

    def show_target(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        label: str = "JARVIS Target",
        *,
        accent: str = "gold",
        duration: float = 3.5,
    ) -> bool:
        if not self._ensure_loop():
            return False
        try:
            from gi.repository import GLib
        except Exception:
            return False

        self._box = (int(x), int(y), int(w), int(h), str(label or ""), accent)
        pad_x, pad_top, pad_bot = 26, 40, 26

        def _apply():
            win = self._win
            if win is None:
                return False
            win.resize(max(120, int(w) + pad_x * 2), max(80, int(h) + pad_top + pad_bot))
            win.move(max(0, int(x) - pad_x), max(0, int(y) - pad_top))
            win.show_all()
            win.queue_draw()
            return False

        GLib.idle_add(_apply)
        with self._lock:
            if self._hide_timer is not None:
                self._hide_timer.cancel()
            if duration and duration > 0:
                self._hide_timer = threading.Timer(float(duration), self.hide)
                self._hide_timer.daemon = True
                self._hide_timer.start()
        return True

    def hide(self) -> None:
        if not self._gtk_ready:
            return
        try:
            from gi.repository import GLib
            self._box = None
            def _do_hide():
                if self._win is not None:
                    self._win.hide()
                return False
            GLib.idle_add(_do_hide)
        except Exception:
            pass


class ScreenContextWatcher:
    """Periodic lightweight active-window awareness tracker; captures full AT-SPI UI controls
    cleanly on demand without background ImageGrab/GObject thread contention."""

    def __init__(self, interval_sec: float = 4.0):
        self.interval_sec = float(interval_sec)
        self._enabled = False
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._last_hash = ""
        self._context: Dict[str, Any] = {
            "ts": 0.0,
            "active_window": "",
            "app": "",
            "controls": [],
            "summary": "",
        }

    def is_enabled(self) -> bool:
        return self._enabled

    def start(self) -> None:
        self._enabled = True
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._run, name="jarvis-skydive-screen", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._enabled = False
        self._stop_ev.set()

    def sample_once(self, *, inspect_controls: bool = True) -> Dict[str, Any]:
        win = get_active_window_info()
        title = win.get("title", "")
        app = win.get("app", "")
        frame_sig = f"{app}::{title}"
        if inspect_controls:
            try:
                if os.environ.get("DISPLAY"):
                    from PIL import ImageGrab
                    thumb = ImageGrab.grab().resize((64, 36))
                    frame_sig += "::" + hashlib.md5(thumb.tobytes()).hexdigest()[:12]
            except Exception:
                pass

        with self._lock:
            unchanged = bool(frame_sig and frame_sig == self._last_hash and self._context.get("summary"))
            if unchanged:
                return dict(self._context)

        controls = []
        if inspect_controls and os.environ.get("DISPLAY"):
            elems = collect_atspi_elements(active_app_only=True, max_nodes=180, max_depth=9)
            seen = set()
            for e in elems:
                lbl = f"{e.name} ({e.role})"
                if lbl not in seen:
                    seen.add(lbl)
                    controls.append(e.to_dict())
                if len(controls) >= 12:
                    break

        ctrl_names = ", ".join(c["name"] for c in controls[:6])
        summary_parts = []
        if app or title:
            summary_parts.append(f"Active window: {title or app} ({app or 'desktop'})")
        if ctrl_names:
            summary_parts.append(f"Visible controls: {ctrl_names}")
        snap = {
            "ts": time.time(),
            "active_window": title,
            "app": app,
            "controls": controls,
            "summary": " | ".join(summary_parts),
        }
        with self._lock:
            self._last_hash = frame_sig
            self._context = snap
        return dict(snap)

    def get_latest_context(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._context)

    def _run(self) -> None:
        while not self._stop_ev.is_set() and self._enabled:
            try:
                if os.environ.get("DISPLAY"):
                    # Keep background loop X11-only (no Atspi/ImageGrab thread races with pywebview/GTK3)
                    self.sample_once(inspect_controls=False)
            except Exception:
                pass
            self._stop_ev.wait(self.interval_sec)


class GlobalHotkeyWatcher:
    """Lightweight X11 keymap watcher for Ctrl+Space (toggle call/attention) & double-Esc (abort)."""

    def __init__(
        self,
        safety_guard: SkydiveSafetyGuard,
        on_hotkey: Optional[Callable[[], None]] = None,
        on_double_esc: Optional[Callable[[], None]] = None,
    ):
        self.safety_guard = safety_guard
        self.on_hotkey = on_hotkey
        self.on_double_esc = on_double_esc
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> bool:
        if not os.environ.get("DISPLAY"):
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._run, name="jarvis-skydive-hotkeys", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_ev.set()
        th = self._thread
        if th is not None and th.is_alive() and threading.current_thread() is not th:
            th.join(timeout=0.5)

    def _run(self) -> None:
        d = _x11_display()
        if d is None:
            return
        try:
            from Xlib import XK
            kc_space = d.keysym_to_keycode(XK.string_to_keysym("space"))
            kc_esc = d.keysym_to_keycode(XK.string_to_keysym("Escape"))
            kc_ctrl_l = d.keysym_to_keycode(XK.string_to_keysym("Control_L"))
            kc_ctrl_r = d.keysym_to_keycode(XK.string_to_keysym("Control_R"))

            def _down(km, kc: int) -> bool:
                idx = int(kc) >> 3 if kc else -1
                return bool(kc and km and 0 <= idx < len(km) and (km[idx] & (1 << (int(kc) & 7))))

            prev_combo = False
            prev_esc = False
            while not self._stop_ev.is_set():
                km = d.query_keymap()
                if not km:
                    self._stop_ev.wait(0.06)
                    continue
                ctrl_down = _down(km, kc_ctrl_l) or _down(km, kc_ctrl_r)
                space_down = _down(km, kc_space)
                esc_down = _down(km, kc_esc)

                combo = ctrl_down and space_down
                if combo and not prev_combo and self.on_hotkey is not None:
                    threading.Thread(target=self.on_hotkey, daemon=True).start()
                prev_combo = combo

                if esc_down and not prev_esc:
                    if self.safety_guard.register_escape_press() and self.on_double_esc is not None:
                        threading.Thread(target=self.on_double_esc, daemon=True).start()
                prev_esc = esc_down
                self._stop_ev.wait(0.06)
        except Exception:
            pass
        finally:
            try:
                d.close()
            except Exception:
                pass


# Global singleton instances
safety_guard = SkydiveSafetyGuard()
guide_overlay = DesktopGuideOverlay()
screen_watcher = ScreenContextWatcher()


def _x11_move_smooth(disp, x1: int, y1: int, steps: int = 8) -> bool:
    """Move mouse smoothly in steps, aborting immediately if physical mouse diverges."""
    from Xlib import X
    from Xlib.ext import xtest

    start = get_pointer_xy(disp)
    if start is None:
        return False
    sx, sy = start
    safety_guard.set_programmatic_pos(sx, sy)
    for i in range(1, max(1, steps) + 1):
        if safety_guard.is_aborted():
            return False
        cur = get_pointer_xy(disp)
        if i > 1 and safety_guard.check_pointer_override(cur):
            return False
        nx = int(round(sx + (x1 - sx) * (i / steps)))
        ny = int(round(sy + (y1 - sy) * (i / steps)))
        xtest.fake_input(disp, X.MotionNotify, x=nx, y=ny)
        disp.sync()
        safety_guard.set_programmatic_pos(nx, ny)
        time.sleep(0.008)
    return True


def _x11_click_button(disp, button: int = 1, count: int = 1) -> None:
    from Xlib import X
    from Xlib.ext import xtest

    for _ in range(count):
        xtest.fake_input(disp, X.ButtonPress, button)
        disp.sync()
        time.sleep(0.025)
        xtest.fake_input(disp, X.ButtonRelease, button)
        disp.sync()
        if count > 1:
            time.sleep(0.07)


def _x11_press_combo(disp, keys_spec: str) -> bool:
    from Xlib import X, XK
    from Xlib.ext import xtest

    parts = [p.strip() for p in re.split(r"[+\s]+", (keys_spec or "").strip()) if p.strip()]
    if not parts:
        return False
    keycodes = []
    for p in parts:
        sym_name = _X11_KEY_ALIASES.get(p.lower(), p)
        ks = XK.string_to_keysym(sym_name)
        if not ks and len(p) == 1:
            ks = XK.string_to_keysym(p)
        kc = disp.keysym_to_keycode(ks) if ks else 0
        if not kc:
            return False
        keycodes.append(kc)

    for kc in keycodes:
        xtest.fake_input(disp, X.KeyPress, kc)
        disp.sync()
    time.sleep(0.03)
    for kc in reversed(keycodes):
        xtest.fake_input(disp, X.KeyRelease, kc)
        disp.sync()
    return True


def execute_desktop_action(
    action: str,
    *,
    target: str = "",
    x: Optional[int] = None,
    y: Optional[int] = None,
    text: str = "",
    keys: str = "",
    direction: str = "down",
    amount: int = 4,
    guide_only: bool = False,
) -> Dict[str, Any]:
    """Execute a live Skydive desktop action or visual guide with hardware mouse/Esc safety."""
    act = (action or "").strip().lower()
    if not act:
        return {"status": "error", "error_code": "MISSING_ACTION", "message": "Specify a desktop action."}

    if act == "list_ui":
        snap = screen_watcher.sample_once()
        ctrls = snap.get("controls") or []
        names = [c["name"] for c in ctrls[:8]]
        return {
            "status": "success",
            "window": snap.get("active_window", ""),
            "app": snap.get("app", ""),
            "controls": ctrls,
            "message": snap.get("summary") or f"Found {len(ctrls)} controls: {', '.join(names)}",
        }

    # Resolve target widget coordinates via AT-SPI if explicit x/y not given
    matched_el: Optional[UIElement] = None
    if target and (x is None or y is None):
        matches = find_ui_elements(target, active_app_only=True, limit=3)
        if not matches:
            matches = find_ui_elements(target, active_app_only=False, limit=3)
        if matches:
            matched_el = matches[0]
            x, y = matched_el.center

    if act == "guide" or guide_only:
        if matched_el is None and (x is None or y is None):
            return {
                "status": "error",
                "error_code": "TARGET_NOT_FOUND",
                "message": f"I couldn't find a visible UI control matching '{target}'.",
            }
        bx, by, bw, bh = (
            (matched_el.x, matched_el.y, matched_el.w, matched_el.h)
            if matched_el is not None
            else (int(x) - 24, int(y) - 16, 48, 32)
        )
        lbl = matched_el.name if matched_el is not None else (target or "Look here")
        shown = guide_overlay.show_target(bx, by, bw, bh, label=f"JARVIS: {lbl}", accent="cyan", duration=4.0)
        return {
            "status": "success",
            "action": "guide",
            "target": lbl,
            "bounds": [bx, by, bw, bh],
            "overlay_shown": shown,
            "message": f"Highlighted '{lbl}' on screen for you.",
        }

    disp = _x11_display()
    if disp is None:
        return {
            "status": "error",
            "error_code": "NO_DISPLAY",
            "message": "Desktop display X11 is unavailable in this environment.",
        }

    safety_guard.begin_action()
    try:
        if act in ("click", "double_click", "right_click", "move", "type_at"):
            if x is None or y is None:
                return {
                    "status": "error",
                    "error_code": "TARGET_NOT_FOUND",
                    "message": f"Couldn't find '{target}' on the active screen.",
                }
            if matched_el is not None:
                guide_overlay.show_target(
                    matched_el.x, matched_el.y, matched_el.w, matched_el.h,
                    label=f"JARVIS: {matched_el.name}", accent="gold", duration=1.2,
                )
            if not _x11_move_smooth(disp, int(x), int(y)):
                return {
                    "status": "aborted",
                    "error_code": "USER_OVERRIDE",
                    "message": safety_guard.abort_reason or "Yielded control to you.",
                }
            if act == "click":
                _x11_click_button(disp, button=1, count=1)
            elif act == "double_click":
                _x11_click_button(disp, button=1, count=2)
            elif act == "right_click":
                _x11_click_button(disp, button=3, count=1)
            elif act == "type_at":
                _x11_click_button(disp, button=1, count=1)
                if text:
                    for ch in text:
                        if safety_guard.is_aborted():
                            break
                        _x11_press_combo(disp, ch if ch != " " else "space")
                        time.sleep(0.02)
            label = matched_el.name if matched_el is not None else f"({x}, {y})"
            return {"status": "success", "action": act, "target": label, "message": f"Done — {act.replace('_', ' ')} on {label}."}

        if act == "scroll":
            btn = {"up": 4, "down": 5, "left": 6, "right": 7}.get((direction or "down").lower(), 5)
            ticks = max(1, min(15, int(amount or 4)))
            cur = get_pointer_xy(disp)
            if cur is not None:
                safety_guard.set_programmatic_pos(cur[0], cur[1])
            for _ in range(ticks):
                if safety_guard.is_aborted() or safety_guard.check_pointer_override(get_pointer_xy(disp)):
                    return {"status": "aborted", "error_code": "USER_OVERRIDE", "message": "Yielded control to you."}
                _x11_click_button(disp, button=btn, count=1)
                time.sleep(0.02)
            return {"status": "success", "action": "scroll", "message": f"Scrolled {direction}."}

        if act in ("hotkey", "press_key"):
            if not _x11_press_combo(disp, keys):
                return {"status": "error", "error_code": "INVALID_KEYS", "message": f"Could not press key combo '{keys}'."}
            return {"status": "success", "action": act, "keys": keys, "message": f"Pressed {keys}."}

        return {"status": "error", "error_code": "UNKNOWN_ACTION", "message": f"Unknown desktop action '{act}'."}
    finally:
        safety_guard.end_action()
        try:
            disp.close()
        except Exception:
            pass
