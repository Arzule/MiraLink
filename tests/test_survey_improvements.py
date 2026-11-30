"""Mejoras de la encuesta de uso (entrega final): (a) guía rápida, (b) estabilizador de fijación y
sugerencia del modo cabeza, (c) umbrales de clic/reposo y reposo desactivable, (d) clics con guiño y
(e) perfil de calibración estándar.

Todo sin hardware: rasgos y EAR sintéticos, mouse, atajos, tracker y pantalla de Recentrar falsos o en
la plataforma offscreen.
"""

import json
import math
import os
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QObject, Signal, qInstallMessageHandler
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QPushButton

import config_manager as cm
import control_session as cs
import eye_tracker as et
from calibration import (
    CalibrationError,
    GazeMapper,
    load_standard_profile,
    save_calibration,
    screen_geometry_from_qt,
    standard_profile_path,
)
from config_manager import DEFAULT_CONFIG
from cursor_control import FakeHotkey
from eye_tracker import BlinkEvent, TrackingFrame, WinkDetector, WinkEvent
from gaze_filters import FixationStabilizer
from test_calibration import make_dataset, synth_features
from test_cursor_control import Base as CursorBase
from test_cursor_control import FakeMouse, frame

FORBIDDEN = ("QLayout", "Could not parse", "QWidget::", "QStyleSheetStyle", "QPainter::")


# ------------------------------------------------------------------ (b) fijación
class TestFixationStabilizer(unittest.TestCase):
    def test_locks_on_centroid_and_releases_on_saccade(self):
        f = FixationStabilizer(radius_px=40, min_ms=120)
        rng = np.random.default_rng(0)
        t, outs = 0.0, []
        for _ in range(60):  # 2 s mirando (500, 400) con temblor de ~15 px
            p = (500 + rng.normal(0, 15), 400 + rng.normal(0, 15))
            outs.append(f(p, t))
            t += 1 / 30
        late = np.array(outs[30:])
        self.assertTrue(f.locked)
        self.assertLess(np.std(late, axis=0).max(), 3.0)  # temblor de entrada ~15 px -> casi quieto
        self.assertLess(math.hypot(late[-1][0] - 500, late[-1][1] - 400), 8)
        out = f((900, 400), t)  # sacada: sigue a la mirada al instante
        self.assertEqual(out, (900.0, 400.0))
        self.assertFalse(f.locked)

    def test_disabled_with_zero_radius(self):
        f = FixationStabilizer(radius_px=0)
        self.assertEqual(f((10.0, 20.0), 0.0), (10.0, 20.0))
        self.assertEqual(f((12.0, 21.0), 1.0), (12.0, 21.0))
        self.assertFalse(f.locked)

    def test_not_locked_before_min_time(self):
        f = FixationStabilizer(radius_px=40, min_ms=200)
        f((500, 400), 0.0)
        self.assertEqual(f((510, 400), 0.1), (510.0, 400.0))  # antes de 200 ms sigue a la mirada
        self.assertNotEqual(f((510, 400), 0.25), (510.0, 400.0))


class TestFixationInController(CursorBase):
    def test_absolute_mode_cursor_stays_still_while_fixating(self):
        self.cfg["fixation_radius_px"] = 40
        rng = np.random.default_rng(1)
        xs = []
        for _ in range(60):
            snap = self.ctl.update(frame(self.t, 500 + rng.normal(0, 12), 400 + rng.normal(0, 12)))
            xs.append((snap.x, snap.y))
            self.t += 1 / 30
        self.assertLess(np.std(np.array(xs[20:]), axis=0).max(), 3.0)
        snap = self.ctl.update(frame(self.t, 1200, 700))  # mirar lejos: el cursor va al instante
        self.assertEqual((snap.x, snap.y), (1200.0, 700.0))

    def test_default_radius_is_on(self):
        self.assertEqual(DEFAULT_CONFIG["interaction"]["fixation_radius_px"], 60)


class TestHeadModeHint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_hint_only_with_large_error(self):
        import calibration_ui as cui

        big = cui.CalibrationResultDialog(120.0)
        big.show()
        self.assertTrue(big.head_hint_label.isVisible())
        self.assertIn("modo cabeza", big.head_hint_label.text())
        small = cui.CalibrationResultDialog(40.0)
        small.show()
        self.assertFalse(small.head_hint_label.isVisible())
        big.close()
        small.close()


# ------------------------------------------------------- (c) clics y reposo
class TestClickAndSleepDefaults(unittest.TestCase):
    def test_new_defaults(self):
        inter = DEFAULT_CONFIG["interaction"]
        self.assertEqual((inter["blink_click_ms"], inter["blink_release_ms"]), (400, 400))
        self.assertEqual(inter["sleep_close_ms"], 3000)
        self.assertTrue(inter["sleep_enabled"])
        self.assertEqual(DEFAULT_CONFIG["version"], 2)

    def write(self, data):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "config.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        return path

    def test_v1_untouched_defaults_are_migrated(self):
        path = self.write({"version": 1, "interaction": {"blink_click_ms": 250, "blink_release_ms": 300,
                                                         "sleep_close_ms": 2000}, "tts": {"enabled": False}})
        cfg = cm.load_config(path)
        inter = cfg["interaction"]
        self.assertEqual((inter["blink_click_ms"], inter["blink_release_ms"], inter["sleep_close_ms"]), (400, 400, 3000))
        self.assertNotIn("tts", cfg)
        self.assertEqual(cfg["version"], 2)

    def test_v1_values_chosen_by_the_user_are_kept(self):
        path = self.write({"version": 1, "interaction": {"blink_click_ms": 500, "blink_release_ms": 450,
                                                         "sleep_close_ms": 4000}})
        inter = cm.load_config(path)["interaction"]
        self.assertEqual((inter["blink_click_ms"], inter["blink_release_ms"], inter["sleep_close_ms"]), (500, 450, 4000))

    def test_v2_file_is_not_migrated_again(self):
        path = self.write({"version": 2, "interaction": {"blink_click_ms": 250}})
        self.assertEqual(cm.load_config(path)["interaction"]["blink_click_ms"], 250)

    def test_blink_range_up_to_one_second(self):
        path = self.write({"interaction": {"blink_click_ms": 900, "blink_release_ms": 5000}})
        inter = cm.load_config(path)["interaction"]
        self.assertEqual((inter["blink_click_ms"], inter["blink_release_ms"]), (900, 1000))

    def test_save_setting_writes_only_that_key(self):
        path = self.write({"version": 2, "ui": {"theme": "default"}})
        cm.save_setting("ui", "show_welcome", False, path)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.assertFalse(data["ui"]["show_welcome"])
        self.assertEqual(data["ui"]["theme"], "default")


class TestSleepToggle(CursorBase):
    def test_sleep_disabled_never_sleeps(self):
        self.cfg["sleep_enabled"] = False
        self.hold_gaze(0.5)
        self.do_blink(2500)
        self.assertFalse(self.ctl.sleeping)
        self.assertNotIn("sleep", self.events)
        self.assertEqual(self.mouse.names(), [])  # 2.5 s supera blink_max_ms: tampoco es un clic

    def test_sleep_enabled_still_works(self):
        self.hold_gaze(0.5)
        self.do_blink(2100)  # sleep_close_ms = 2000 en estas pruebas (umbrales de la versión 1)
        self.assertTrue(self.ctl.sleeping)


class TestSleepLabelIsPersistent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_sleeping_paints_label_even_after_the_flash(self):
        import cursor_feedback as cf
        from cursor_control import CursorSnapshot

        clock = [0.0]
        fb = cf.CursorFeedback(clock=lambda: clock[0])
        painted = []
        fb._paint_label = lambda p: painted.append(fb._label)
        fb.show()
        fb.update_snapshot(CursorSnapshot(sleeping=True, positioned=True))
        clock[0] = 10.0  # mucho después del aviso de 1.5 s
        fb._on_anim()
        fb.grab()  # fuerza un paintEvent también en offscreen
        self.assertIn(cf.EVENT_LABELS["sleep"], painted)
        self.assertIsNone(fb._label)  # el aviso breve no se reactiva: es solo el dibujo
        fb.close()


# ------------------------------------------------------------------ (d) guiños
def run_wink(det, t0, seq, fps=30.0):
    """seq: lista de (ear_derecho, ear_izquierdo, n_cuadros). Devuelve (eventos, t final)."""
    events, t = [], t0
    for er, el, n in seq:
        for _ in range(n):
            ev = det.update(t, er, el)
            if ev:
                events.append(ev)
            t += 1 / fps
    return events, t


class TestWinkDetector(unittest.TestCase):
    def test_left_wink_is_detected(self):
        det = WinkDetector()
        events, _ = run_wink(det, 0.0, [(0.30, 0.30, 30), (0.30, 0.08, 12), (0.30, 0.30, 5)])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].eye, "left")
        self.assertAlmostEqual(events[0].duration_ms, 400, delta=40)

    def test_right_wink_is_detected(self):
        events, _ = run_wink(WinkDetector(), 0.0, [(0.30, 0.30, 30), (0.08, 0.30, 12), (0.30, 0.30, 5)])
        self.assertEqual([e.eye for e in events], ["right"])

    def test_blink_of_both_eyes_is_not_a_wink(self):
        events, _ = run_wink(WinkDetector(), 0.0, [(0.30, 0.30, 30), (0.06, 0.07, 10), (0.30, 0.30, 5)])
        self.assertEqual(events, [])

    def test_blink_that_starts_with_one_eye_is_not_a_wink(self):
        # un ojo se cierra un cuadro antes que el otro (parpadeo normal asimétrico)
        events, _ = run_wink(WinkDetector(), 0.0, [(0.30, 0.30, 30), (0.08, 0.30, 1), (0.06, 0.07, 10),
                                                   (0.30, 0.30, 5)])
        self.assertEqual(events, [])

    def test_looking_down_lowers_both_eyes_no_wink(self):
        events, _ = run_wink(WinkDetector(), 0.0, [(0.30, 0.30, 30), (0.16, 0.15, 60), (0.30, 0.30, 10)])
        self.assertEqual(events, [])

    def test_face_lost_resets(self):
        det = WinkDetector()
        run_wink(det, 0.0, [(0.30, 0.30, 30), (0.30, 0.08, 5)])
        self.assertEqual(det.winking, "left")
        det.update(2.0, 0.0, 0.0, face_found=False)
        self.assertIsNone(det.winking)

    def test_recent_wink_marks_overlapping_blink(self):
        det = WinkDetector()
        events, t = run_wink(det, 0.0, [(0.30, 0.30, 30), (0.30, 0.08, 12), (0.30, 0.30, 2)])
        ev = events[0]
        self.assertEqual(det.recent_wink(ev.start_ts + 0.03, ev.end_ts), "left")
        self.assertIsNone(det.recent_wink(t + 5.0, t + 5.3))


class _Cam:
    def __init__(self):
        self.ok = True

    def read(self):
        return True, np.zeros((4, 4, 3), np.uint8)


class _EarTracker:
    """FaceTracker falso: EAR derecho e izquierdo controlables."""

    def __init__(self):
        self.ears = (0.30, 0.30)

    def process(self, image, ts):
        er, el = self.ears
        return TrackingFrame(timestamp=ts, face_found=True, ear_right=er, ear_left=el, ear_mean=(er + el) / 2,
                             features=np.zeros(10))


class TestPipelineWinks(unittest.TestCase):
    def make(self, eye="both"):
        clock = [0.0]

        def tick():
            clock[0] += 1 / 30
            return clock[0]

        tr = _EarTracker()
        return et.EyeTrackingPipeline(_Cam(), tr, clock=tick, eye=eye), tr

    def test_wink_event_and_blink_marked_single_eye(self):
        p, tr = self.make()
        for _ in range(40):
            p.step()
        tr.ears = (0.30, 0.03)  # guiño fuerte del ojo izquierdo: el EAR medio también baja de 0.6 x base
        closed = [p.step().eyes_closed for _ in range(12)]
        self.assertTrue(all(closed))  # el cursor se congela durante el guiño
        tr.ears = (0.30, 0.30)
        winks, blinks = [], []
        for _ in range(5):
            f = p.step()
            if f.wink_event:
                winks.append(f.wink_event)
            if f.blink_event:
                blinks.append(f.blink_event)
        self.assertEqual([w.eye for w in winks], ["left"])
        for b in blinks:
            self.assertEqual(b.single_eye, "left")

    def test_one_eye_mode_has_no_winks(self):
        p, _ = self.make(eye="right")
        self.assertIsNone(p.wink_detector)


def wink(end_ts, duration_ms, eye):
    return WinkEvent(eye=eye, start_ts=end_ts - duration_ms / 1000, end_ts=end_ts, duration_ms=duration_ms)


class RightMouse(FakeMouse):
    def right_click(self):
        self.events.append(("right_click",) + self.pos)


class TestWinkClicks(CursorBase):
    def setUp(self):
        super().setUp()
        self.mouse = RightMouse()
        self.ctl.mouse = self.mouse

    def send_wink(self, duration_ms, eye):
        self.hold_gaze(0.3)
        f = frame(self.t)
        f.wink_event = wink(self.t, duration_ms, eye)
        self.ctl.update(f)
        self.t += 1 / 30

    def test_right_click_mode(self):
        self.cfg["wink_mode"] = "right_click"
        self.send_wink(300, "left")
        self.hold_gaze(0.5)
        self.send_wink(300, "right")
        self.assertEqual(self.mouse.names(), ["right_click", "right_click"])
        self.assertIn("right_click", self.events)

    def test_per_eye_mode(self):
        self.cfg["wink_mode"] = "per_eye"
        self.send_wink(300, "left")
        self.hold_gaze(0.5)
        self.send_wink(300, "right")
        self.assertEqual(self.mouse.names(), ["click", "right_click"])

    def test_off_mode_ignores_winks(self):
        self.cfg["wink_mode"] = "off"
        self.send_wink(300, "left")
        self.assertEqual(self.mouse.names(), [])

    def test_short_or_too_long_winks_are_ignored(self):
        self.cfg["wink_mode"] = "right_click"
        self.send_wink(150, "left")  # < blink_click_ms (250 en estas pruebas)
        self.send_wink(2500, "left")  # > blink_max_ms
        self.assertEqual(self.mouse.names(), [])

    def test_blink_marked_as_wink_does_not_left_click(self):
        self.cfg["wink_mode"] = "right_click"
        self.hold_gaze(0.3)
        b = BlinkEvent(self.t - 0.3, self.t, 300, single_eye="left")
        f = frame(self.t, blink=b)
        f.wink_event = wink(self.t, 300, "left")
        self.ctl.update(f)
        self.assertEqual(self.mouse.names(), ["right_click"])  # un solo clic, el derecho

    def test_blink_marked_as_wink_clicks_when_winks_are_off(self):
        self.cfg["wink_mode"] = "off"
        self.hold_gaze(0.3)
        self.ctl.update(frame(self.t, blink=BlinkEvent(self.t - 0.3, self.t, 300, single_eye="left")))
        self.assertEqual(self.mouse.names(), ["click"])  # como antes de los guiños

    def test_no_wink_click_while_sleeping(self):
        self.cfg["wink_mode"] = "right_click"
        self.hold_gaze(0.5)
        self.do_blink(2100)
        self.assertTrue(self.ctl.sleeping)
        self.send_wink(300, "left")
        self.assertEqual(self.mouse.names(), [])

    def test_wink_mode_validation(self):
        bad = cm._validate_config(cm._deep_merge(DEFAULT_CONFIG, {"interaction": {"wink_mode": "x"}}))
        self.assertEqual(bad["interaction"]["wink_mode"], "right_click")


class TestMiceForwardRightClick(unittest.TestCase):
    def test_backends(self):
        from cursor_control import DryRunMouse, PyAutoGUIMouse
        from magnifier import ZoomedMouse, ZoomView

        class PG:
            FAILSAFE = True
            PAUSE = 1

            def __init__(self):
                self.calls = []

            def click(self, **kw):
                self.calls.append(kw)

        pg = PG()
        PyAutoGUIMouse(pg).right_click()
        self.assertEqual(pg.calls[-1].get("button"), "right")
        dry = DryRunMouse(log=None)
        ZoomedMouse(dry, ZoomView(1920, 1080)).right_click()
        self.assertEqual(dry.events[-1][0], "right_click")


# ------------------------------------------------------ (e) perfil estándar
class TestStandardProfile(unittest.TestCase):
    def test_bundled_profile_loads_and_scales_to_the_screen(self):
        self.assertTrue(os.path.isfile(standard_profile_path()))
        small = load_standard_profile({"x": 0, "y": 0, "width": 1920, "height": 1080})
        big = load_standard_profile({"x": 0, "y": 0, "width": 3840, "height": 2160})
        self.assertTrue(small.is_standard)
        self.assertIsNone(small.blink_model)
        self.assertEqual(small.feature_set, "eyes")
        feats = np.zeros(10)
        feats[0] = feats[2] = 0.05
        a, b = np.array(small.predict_one(feats)), np.array(big.predict_one(feats))
        np.testing.assert_allclose(b, a * 2, rtol=1e-9)

    def test_missing_profile_raises(self):
        with self.assertRaises(CalibrationError):
            load_standard_profile({"x": 0, "y": 0, "width": 10, "height": 10}, path="no_existe.json")


class FakeTracker(QObject):
    frame_ready = Signal(object)
    failed = Signal(str)

    def start(self):
        pass

    def stop(self):
        pass


class FakeFeedback:
    visible = False

    def __init__(self, **kw):
        pass

    def show(self):
        self.visible = True

    def hide(self):
        self.visible = False

    def deleteLater(self):
        pass

    def update(self):
        pass

    def update_snapshot(self, snap):
        pass

    def notify(self, name):
        pass


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


class TestControlSessionProfiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.messages = []
        qInstallMessageHandler(lambda t, c, m: self.messages.append(str(m)))
        self.tmp = tempfile.TemporaryDirectory()
        self.cal_path = os.path.join(self.tmp.name, "calibration.json")
        self.screen = QGuiApplication.primaryScreen()
        self.geom = screen_geometry_from_qt(self.screen)

    def tearDown(self):
        qInstallMessageHandler(None)
        self.tmp.cleanup()
        for m in self.messages:
            for token in FORBIDDEN:
                self.assertNotIn(token, m, f"Mensaje Qt prohibido: {m}")

    def fitted(self, standard=False):
        x, y, groups, _ = make_dataset()
        m = GazeMapper.from_fit_options()
        m.fit(x, y, groups)
        m.is_standard = standard
        return m

    def session(self, profile):
        self.tracker = FakeTracker()
        self.clock = Clock()
        self.loaded = []

        def loader(geom):
            self.loaded.append(geom)
            return self.fitted(standard=True)

        s = cs.ControlSession(
            config_getter=lambda: dict(DEFAULT_CONFIG["interaction"]),
            screen=self.screen,
            calibration_path=self.cal_path,
            tracker_factory=lambda i: self.tracker,
            mouse_factory=FakeMouse,
            hotkey_factory=lambda cb: FakeHotkey(cb),
            recenter_hotkey_factory=lambda cb: FakeHotkey(cb),
            feedback_factory=lambda **kw: FakeFeedback(),
            screen_size_fn=lambda: (self.geom["width"], self.geom["height"]),
            clock=self.clock,
            profile_getter=lambda: profile,
            standard_profile_loader=loader,
        )
        self.results = []
        s.recentered.connect(self.results.append)
        return s

    def gaze(self, t, target):
        feats = synth_features(np.array([target]), np.random.default_rng(int(t * 1000)), noise=0.0005)[0]
        return TrackingFrame(timestamp=t, face_found=True, features=feats)

    def test_personal_without_calibration_is_refused(self):
        s = self.session("personal")
        ok, msg = s.start()
        self.assertFalse(ok)
        self.assertIn("perfil estándar", msg)
        self.assertEqual(self.loaded, [])

    def test_standard_profile_recenters_on_first_frame_and_does_not_save(self):
        s = self.session("standard")
        ok, msg = s.start()
        self.assertTrue(ok, msg)
        self.assertIn("Perfil estándar", msg)
        self.assertTrue(s.using_standard_profile)
        self.assertIsNone(s.recenter_screen)  # todavía sin cuadros de la cámara
        cx, cy = self.geom["width"] / 2, self.geom["height"] / 2
        t = 0.0
        self.tracker.frame_ready.emit(self.gaze(t, (cx + 100, cy + 50)))
        self.assertIsNotNone(s.recenter_screen)  # el primer cuadro abre Recentrar
        while s.recenter_screen is not None and t < 6:
            t += 1 / 30
            self.tracker.frame_ready.emit(self.gaze(t, (cx + 100, cy + 50)))
        self.assertIsNone(s.recenter_screen)
        self.assertIn("no se guarda", self.results[-1])
        self.assertFalse(os.path.exists(self.cal_path))  # nunca escribe calibration.json
        self.assertAlmostEqual(s.controller.mapper.offset[0], -100, delta=40)
        s.stop()

    def test_auto_uses_personal_when_valid(self):
        save_calibration(self.cal_path, self.fitted(), self.geom)
        s = self.session("auto")
        ok, msg = s.start()
        self.assertTrue(ok, msg)
        self.assertFalse(s.using_standard_profile)
        self.assertEqual(self.loaded, [])
        s.stop()

    def test_auto_falls_back_to_standard(self):
        s = self.session("auto")
        ok, msg = s.start()
        self.assertTrue(ok, msg)
        self.assertTrue(s.using_standard_profile)
        self.assertEqual(len(self.loaded), 1)
        s.stop()


# ------------------------------------------------------------ (a) guía rápida
class TestWelcome(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.messages = []
        qInstallMessageHandler(lambda t, c, m: self.messages.append(str(m)))
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "config.json")
        cm.save_config(json.loads(json.dumps(DEFAULT_CONFIG)), self.path)

    def tearDown(self):
        qInstallMessageHandler(None)
        self.tmp.cleanup()
        for m in self.messages:
            for token in FORBIDDEN:
                self.assertNotIn(token, m, f"Mensaje Qt prohibido: {m}")

    def test_gestures_follow_the_config(self):
        from welcome_ui import welcome_gestures

        text = " ".join(g + " " + a for g, a in welcome_gestures(DEFAULT_CONFIG))
        self.assertIn("400 ms", text)
        self.assertIn("Clic derecho", text)
        self.assertIn("3 s", text)
        self.assertIn("Ctrl+Alt+P", text)
        self.assertIn("modo cabeza", text)
        cfg = json.loads(json.dumps(DEFAULT_CONFIG))
        cfg["interaction"].update(wink_mode="off", sleep_enabled=False)
        text = " ".join(g + " " + a for g, a in welcome_gestures(cfg))
        self.assertNotIn("Guiño", text)
        self.assertNotIn("Reposo", text)

    def test_window_shows_welcome_at_start_and_checkbox_saves(self):
        from config_ui import ConfigWindow

        win = ConfigWindow(config_path=self.path)
        win.show()
        dialog = win.show_welcome_if_needed()
        self.assertIsNotNone(dialog)
        self.assertTrue(dialog.isVisible())
        for b in dialog.findChildren(QPushButton):
            self.assertGreaterEqual(b.minimumHeight(), 48)
            self.assertTrue(b.accessibleName())
        self.assertGreaterEqual(dialog.chk_show.sizeHint().height(), 48)
        dialog.chk_show.setChecked(False)
        with open(self.path, encoding="utf-8") as f:
            self.assertFalse(json.load(f)["ui"]["show_welcome"])
        dialog.btn_start.click()
        self.assertFalse(dialog.isVisible())
        self.assertIsNone(win.show_welcome_if_needed())  # ya no se abre al iniciar
        again = win.open_welcome()  # pero sí con el botón "Guía rápida"
        self.assertFalse(again.chk_show.isChecked())
        again.btn_help.click()
        self.assertIsNotNone(win.help_dialog)
        win.close()

    def test_config_window_new_controls(self):
        from config_ui import ConfigWindow

        win = ConfigWindow(config_path=self.path)
        win.show()
        self.assertEqual(win.btn_welcome.text(), "Guía rápida")
        for combo in (win.wink_combo, win.sleep_combo, win.profile_combo):
            self.assertGreaterEqual(combo.minimumHeight(), 48)
            self.assertTrue(combo.accessibleName())
        self.assertEqual(win.wink_combo.currentData(), "right_click")
        self.assertEqual(win.profile_combo.currentData(), "auto")
        win.wink_combo.setCurrentIndex(win.wink_combo.findData("per_eye"))
        win.sleep_combo.setCurrentIndex(win.sleep_combo.findData(False))
        win.profile_combo.setCurrentIndex(win.profile_combo.findData("standard"))
        self.assertEqual(win._config["interaction"]["wink_mode"], "per_eye")
        self.assertFalse(win._config["interaction"]["sleep_enabled"])
        self.assertEqual(win._config["tracking"]["profile"], "standard")
        self.assertEqual(win.blink_click_slider.maximum(), 1000)
        self.assertEqual(win.blink_click_slider.value(), 400)
        session = win._default_control_session()
        self.assertEqual(session.profile_getter(), "standard")
        win.close()


if __name__ == "__main__":
    unittest.main()
