"""Control del cursor: suavizado, máquina de estados (IDLE/DWELL/HOLD), backends de mouse y hotkey.

CursorController es lógica pura: usa solo los timestamps de TrackingFrame (sin reloj propio ni
tasa de cuadros fija), un MouseBackend inyectado y los umbrales de la configuración en vivo.
Los backends reales (PyAutoGUI, RegisterHotKey) van detrás de interfaces delgadas con versiones
falsas para los tests.

Pipeline por cuadro: mediana corta de los rasgos (feature_median_window) -> mapeo -> límites de
pantalla -> filtro One Euro con los timestamps (min_cutoff desde smoothing_percent, beta y d_cutoff
de la configuración; ver gaze_filters) -> [modo híbrido] -> radio magnético -> zona muerta (deadzone_px)
-> mouse.

Modo del puntero (interaction.pointer_mode = modo con el que arranca; 3 parpadeos cortos, más breves que
blink_click_ms, en 2 s lo alternan en vivo: mode_blinks / mode_blink_window_ms, evento "mode_<modo>"):
- "absolute" (por defecto): el cursor es la mirada filtrada. Sin dwell ni hold (la mirada sola es
  imprecisa y el dwell molestaba): solo clic por parpadeo.
- "hybrid" (la mirada para lo grueso, la cabeza para lo fino): la mirada pasa por un One Euro propio y
  rápido (HYBRID_GAZE_CUTOFF_HZ, independiente de smoothing_percent: con un suavizado alto la mirada
  tardaba ~1 s en llegar, el cursor se anclaba a medio camino y volvía a saltar en plena fijación; su
  temblor no se ve porque anclado el cursor ya no sigue a la mirada). Cuando esa mirada se aleja más de
  hybrid_jump_px del punto del último salto durante hybrid_jump_ms, el cursor salta y sigue a la mirada
  hybrid_settle_ms. Después queda anclado: el temblor de la mirada ya no lo mueve y la cabeza lo mueve
  como un joystick: el centro es la pose (yaw y pitch de MediaPipe, suavizados) al entrar en el modo
  cabeza (al iniciar el control en ese modo, al cambiar a él con parpadeos, al reanudar la pausa o al
  salir del reposo) y se mantiene en los saltos de la mirada; dentro de
  head_deadzone_deg no se mueve (movimientos involuntarios); fuera, va en la dirección del giro a
  head_speed_px_s_per_deg px/s por cada grado más allá de la zona muerta (sensibilidad baja: es para
  afinar). Girar hacia la izquierda lo lleva a la izquierda y subir la barbilla, hacia arriba. Con la
  cabeza fuera de la zona muerta no hay saltos de la mirada (girarla desplaza la mirada estimada
  ~30-45 px/°). El salto se mide contra el punto donde aterrizó la mirada, no contra el cursor. Solo en
  este modo hay dwell -> hold, y solo con el cursor completamente quieto: si se mueve más de
  dwell_still_px, si la cabeza está fuera de la zona muerta o mientras sigue a la mirada tras un salto,
  el dwell vuelve a empezar (antes un movimiento corto dentro de dwell_radius_px no lo reiniciaba).

Reposo: cerrar los ojos >= sleep_close_ms (2 s, más que cualquier umbral de clic) desactiva el cursor
(no se mueve, no hace clic ni dwell; la cámara sigue). En reposo, cerrarlos >= wake_close_ms (1 s) lo
reactiva. Eventos "sleep" y "wake". Para leer o ver un video sin que el cursor interfiera.

El suavizado exponencial anterior se conserva como `filter_kind="exponential"` para comparar en
scripts/replay_session.py: alpha = 1 - 0.95 * smoothing_percent / 100 (referido a 30 fps); con
intervalo dt, alpha_efectivo = 1 - (1 - alpha) ** (dt * 30).
"""

from __future__ import annotations

import atexit
import math
import queue
import threading
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from config_manager import DEFAULT_CONFIG
from gaze_filters import FixationStabilizer, MedianFilter, OneEuroFilter, apply_deadzone, smoothing_to_min_cutoff, snap_center, snap_strength

STATE_IDLE = "IDLE"
STATE_DWELL = "DWELL"
STATE_HOLD = "HOLD"

POST_ACTION_IGNORE_S = 0.3  # tras un clic o soltar se ignoran parpadeos
REFERENCE_FPS = 30.0
MAX_SMOOTHING_DT_S = 0.25  # un intervalo mayor se trata como este máximo (cámara con tirones)
POINTER_MODES = ("absolute", "hybrid")
# Guiños (un ojo cerrado, el otro abierto): "off"; "right_click" = guiño de cualquier ojo -> clic derecho (el
# parpadeo de los dos ojos sigue siendo el clic izquierdo); "per_eye" = ojo izquierdo -> clic izquierdo y ojo
# derecho -> clic derecho (ojos del sujeto). Duración como un clic: blink_click_ms..blink_max_ms.
WINK_MODES = ("off", "right_click", "per_eye")
YAW_INDEX, PITCH_INDEX = 7, 8  # eye_tracker.FEATURE_NAMES: giro e inclinación de la cabeza (radianes)
HEAD_MIN_CUTOFF_HZ = 1.0  # One Euro de la cabeza (en grados): ruido de 0.05-0.09° por cuadro
HEAD_BETA = 0.3  # 1/(°/s): al girar de verdad el corte sube y el cursor responde sin retraso
HYBRID_GAZE_CUTOFF_HZ = 1.0  # One Euro de la mirada del híbrido (como smoothing_percent ~40 %)
HYBRID_GAZE_BETA = 0.002
MAX_HEAD_DT_S = 0.25  # un intervalo mayor no acumula más desplazamiento de joystick
HOTKEY_LABEL = "Ctrl+Alt+P"
RECENTER_HOTKEY_LABEL = "Ctrl+Alt+R"


# ----------------------------------------------------------------- backends de mouse
class MouseBackend:
    """Interfaz mínima del mouse. Coordenadas en píxeles físicos de pantalla."""

    def move(self, x: float, y: float) -> None:
        raise NotImplementedError

    def down(self) -> None:
        raise NotImplementedError

    def up(self) -> None:
        raise NotImplementedError

    def click(self) -> None:
        raise NotImplementedError

    def right_click(self) -> None:
        raise NotImplementedError


class PyAutoGUIMouse(MouseBackend):
    """Mouse real con PyAutoGUI (FAILSAFE desactivado: la mirada llega legítimamente a las esquinas)."""

    def __init__(self, pyautogui_module=None):
        if pyautogui_module is None:
            import pyautogui as pyautogui_module  # noqa: PLC0415
        self._pg = pyautogui_module
        self._pg.FAILSAFE = False
        self._pg.PAUSE = 0
        self._is_down = False
        atexit.register(self.safe_release)  # último recurso si el proceso termina con el botón presionado

    def move(self, x, y):
        self._pg.moveTo(int(round(x)), int(round(y)), _pause=False)

    def down(self):
        self._pg.mouseDown(_pause=False)
        self._is_down = True

    def up(self):
        try:
            self._pg.mouseUp(_pause=False)
        finally:
            self._is_down = False

    def click(self):
        self._pg.click(_pause=False)

    def right_click(self):
        self._pg.click(button="right", _pause=False)

    def safe_release(self):
        """Suelta el botón si quedó presionado (idempotente, no lanza)."""
        if self._is_down:
            try:
                self.up()
            except Exception:  # noqa: BLE001
                pass


class DryRunMouse(MouseBackend):
    """Backend de simulación: solo registra eventos (consola y lista), no mueve ni hace clic."""

    def __init__(self, log: Optional[Callable[[str], None]] = print):
        self.log = log
        self.events: List[Tuple[str, float, float]] = []
        self.position = (0.0, 0.0)

    def _record(self, name):
        self.events.append((name, self.position[0], self.position[1]))
        if self.log:
            self.log(f"[dry-run] {name} en ({self.position[0]:.0f}, {self.position[1]:.0f})")

    def move(self, x, y):
        self.position = (x, y)

    def down(self):
        self._record("mouse_down")

    def up(self):
        self._record("mouse_up")

    def click(self):
        self._record("click")

    def right_click(self):
        self._record("right_click")


# ------------------------------------------------------------------- hotkey global
class _WinHotkeyApi:
    """Llamadas reales a user32 para el atajo global. Se usa solo desde Win32Hotkey."""

    MOD_ALT = 0x0001
    MOD_CONTROL = 0x0002
    MOD_NOREPEAT = 0x4000
    VK_P = 0x50
    VK_R = 0x52
    WM_HOTKEY = 0x0312
    WM_QUIT = 0x0012
    HOTKEY_ID = 0x4D4C
    RECENTER_HOTKEY_ID = 0x4D4D

    def __init__(self, vk: int = VK_P, hotkey_id: int = HOTKEY_ID, label: str = HOTKEY_LABEL):
        import ctypes
        from ctypes import wintypes

        self._ctypes = ctypes
        self._wintypes = wintypes
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._thread_id = None
        self.vk = vk
        self.hotkey_id = hotkey_id
        self.label = label

    def register(self) -> Tuple[bool, str]:
        self._thread_id = self.kernel32.GetCurrentThreadId()
        ok = self.user32.RegisterHotKey(
            None, self.hotkey_id, self.MOD_CONTROL | self.MOD_ALT | self.MOD_NOREPEAT, self.vk
        )
        if ok:
            return True, ""
        code = self._ctypes.get_last_error()
        if code == 1409:
            return False, f"El atajo {self.label} ya está en uso por otra aplicación (código 1409)."
        return False, f"No se pudo registrar el atajo {self.label} (código de Windows {code})."

    def get_message(self) -> str:
        msg = self._wintypes.MSG()
        r = self.user32.GetMessageW(self._ctypes.byref(msg), None, 0, 0)
        if r <= 0:
            return "quit"
        return "hotkey" if msg.message == self.WM_HOTKEY else "other"

    def unregister(self):
        self.user32.UnregisterHotKey(None, self.hotkey_id)

    def post_quit(self):
        if self._thread_id is not None:
            self.user32.PostThreadMessageW(self._thread_id, self.WM_QUIT, 0, 0)


class HotkeyBackend:
    """Interfaz del atajo global de emergencia."""

    registered = False
    error = ""

    def start(self) -> bool:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError


class Win32Hotkey(HotkeyBackend):
    """Atajo global Ctrl+Alt+<tecla> con RegisterHotKey en su propio hilo (Ctrl+Alt+P por defecto).

    `callback` se llama desde ese hilo. Ctrl+Alt+R (Recentrar) usa la misma clase con vk=VK_R.
    """

    def __init__(
        self,
        callback: Callable[[], None],
        api_factory: Optional[Callable[[], object]] = None,
        vk: int = _WinHotkeyApi.VK_P,
        label: str = HOTKEY_LABEL,
        hotkey_id: int = _WinHotkeyApi.HOTKEY_ID,
    ):
        self.callback = callback
        self.label = label
        self._api_factory = api_factory or (lambda: _WinHotkeyApi(vk, hotkey_id, label))
        self._api = None
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self.registered = False
        self.error = ""

    def start(self, timeout: float = 2.0) -> bool:
        self._thread = threading.Thread(target=self._run, name="miralink-hotkey", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout):
            self.error = f"No se pudo iniciar el atajo {self.label} a tiempo."
            return False
        return self.registered

    def _run(self):
        try:
            self._api = self._api_factory()
            ok, err = self._api.register()
        except Exception as e:  # noqa: BLE001
            ok, err = False, f"No se pudo registrar el atajo {self.label}: {e}"
        self.registered = bool(ok)
        self.error = "" if ok else err
        self._ready.set()
        if not ok:
            return
        try:
            while True:
                kind = self._api.get_message()
                if kind == "quit":
                    break
                if kind == "hotkey":
                    try:
                        self.callback()
                    except Exception:  # noqa: BLE001 - el hilo del atajo nunca debe morir por la GUI
                        pass
        finally:
            self._api.unregister()
            self.registered = False

    def stop(self):
        if self._thread is not None and self._thread.is_alive() and self._api is not None:
            self._api.post_quit()
            self._thread.join(2.0)
        self._thread = None


class FakeHotkey(HotkeyBackend):
    """Versión falsa para tests: `press()` simula el atajo."""

    def __init__(self, callback: Callable[[], None], register_ok: bool = True, error: str = ""):
        self.callback = callback
        self._ok = register_ok
        self._err = error
        self.registered = False
        self.error = ""
        self.stopped = False

    def start(self):
        self.registered = self._ok
        self.error = "" if self._ok else self._err
        return self.registered

    def stop(self):
        self.stopped = True
        self.registered = False

    def press(self):
        if self.registered:
            self.callback()


# --------------------------------------------------------------- máquina de estados
@dataclass
class CursorSnapshot:
    """Estado observable del controlador tras un cuadro (para la retroalimentación visual)."""

    state: str = STATE_IDLE
    x: float = 0.0  # píxeles físicos de pantalla (incluye el origen del monitor)
    y: float = 0.0
    dwell_elapsed_ms: float = 0.0
    dwell_total_ms: float = 0.0
    frozen: bool = False
    paused: bool = False
    face_found: bool = False
    positioned: bool = False  # ya hay una posición válida de cursor
    sleeping: bool = False  # en reposo (ojos cerrados >= sleep_close_ms): el cursor no actúa
    pointer_mode: str = "absolute"


class CursorController:
    """Pipeline mirada -> cursor y máquina de estados IDLE / DWELL / HOLD (ver docstring del módulo)."""

    def __init__(
        self,
        mapper,
        mouse: MouseBackend,
        screen_width: int,
        screen_height: int,
        origin: Tuple[int, int] = (0, 0),
        config_getter: Callable[[], Dict] = lambda: {},
        listener: Optional[Callable[[str, float, float], None]] = None,
        filter_kind: str = "one_euro",
        snap_targets: Optional[Callable[[], list]] = None,
        click_interceptor: Optional[Callable[[Tuple[float, float]], bool]] = None,
    ):
        if filter_kind not in ("one_euro", "exponential"):
            raise ValueError(f"filtro desconocido: {filter_kind}")
        self.mapper = mapper
        self.mouse = mouse
        self.width = int(screen_width)
        self.height = int(screen_height)
        self.origin = origin
        self.config_getter = config_getter
        self.listener = listener
        self.filter_kind = filter_kind
        # radio magnético: rectángulos (x, y, ancho, alto) en las coordenadas del cursor (botones flotantes)
        self.snap_targets = snap_targets or (lambda: [])
        # clic sobre un botón propio de MiraLink: lo atiende la sesión sin clic del sistema (con la lupa a
        # pantalla completa el clic simulado no llegaba a la barra). Recibe la posición mostrada (sin origen).
        self.click_interceptor = click_interceptor
        self._snapped: Optional[Tuple[float, float]] = None
        self.state = STATE_IDLE
        self.paused = False
        self.pos: Optional[Tuple[float, float]] = None  # salida del filtro, relativa a la pantalla (sin origen)
        self.display: Optional[Tuple[float, float]] = None  # posición mostrada tras la zona muerta
        self._euro = OneEuroFilter()
        self._median = MedianFilter(1)
        self._fixation = FixationStabilizer()  # modo mirada: fija el cursor durante una fijación
        self._anchor: Optional[Tuple[float, float]] = None
        self._dwell_start = 0.0
        self._hold_start = 0.0
        self._ignore_until = -1e18
        self._freeze_until = -1e18
        self._prev_closed = False
        self._last_ts: Optional[float] = None
        self._frozen = False
        self._face_found = False
        # modo híbrido
        self._head_euro = OneEuroFilter(HEAD_MIN_CUTOFF_HZ, HEAD_BETA, 1.0)
        self._gaze_euro = OneEuroFilter(HYBRID_GAZE_CUTOFF_HZ, HYBRID_GAZE_BETA, 1.0)
        self._reset_hybrid()
        self._mode_override: Optional[str] = None  # modo elegido con parpadeos (None = el de la config)
        self._mode_blinks: List[float] = []
        self.sleeping = False

    def _reset_hybrid(self):
        self._cursor: Optional[Tuple[float, float]] = None  # cursor híbrido (antes del imán y la zona muerta)
        self._jump_anchor: Optional[Tuple[float, float]] = None  # mirada donde aterrizó el último salto
        self._far_since: Optional[float] = None
        self._following = True  # tras un salto (y al empezar) el cursor sigue a la mirada
        self._follow_start: Optional[float] = None
        self._head_ref: Optional[Tuple[float, float]] = None  # centro del joystick (pose al entrar al modo)
        self._joystick_active = False
        self._gaze_euro.reset()
        self._head_euro.reset()

    @property
    def pointer_mode(self) -> str:
        mode = self._mode_override or self._cfg("pointer_mode")
        return mode if mode in POINTER_MODES else "absolute"

    def set_pointer_mode(self, mode: str):
        """Cambia el modo en vivo (lo usan los parpadeos de cambio de modo)."""
        if mode not in POINTER_MODES:
            raise ValueError(f"modo desconocido: {mode}")
        if mode == self.pointer_mode:
            return
        self._mode_override = mode
        self._reset_hybrid()  # al entrar en el híbrido empieza siguiendo a la mirada
        if self.state != STATE_HOLD:  # el dwell solo existe en el híbrido; un hold activo se conserva
            self.state = STATE_IDLE
            self._anchor = None
        self._emit("mode_" + mode)

    # ------------------------------------------------------------- configuración
    def _cfg(self, key):
        value = self.config_getter().get(key)
        return DEFAULT_CONFIG["interaction"][key] if value is None else value

    def smoothing_alpha(self) -> float:
        return 1.0 - 0.95 * float(self._cfg("smoothing_percent")) / 100.0

    # ----------------------------------------------------------------- utilidades
    @property
    def holding(self) -> bool:
        return self.state == STATE_HOLD

    def _emit(self, name):
        if self.listener:
            x, y = self.screen_pos()
            self.listener(name, x, y)

    def screen_pos(self) -> Tuple[float, float]:
        if self.display is None:
            return float(self.origin[0]), float(self.origin[1])
        return self.display[0] + self.origin[0], self.display[1] + self.origin[1]

    def snapshot(self, ts: Optional[float] = None) -> CursorSnapshot:
        elapsed = 0.0
        if self.state == STATE_DWELL and ts is not None:
            elapsed = max(0.0, (ts - self._dwell_start) * 1000.0)
        x, y = self.screen_pos()
        return CursorSnapshot(
            state=self.state,
            x=x,
            y=y,
            sleeping=self.sleeping,
            pointer_mode=self.pointer_mode,
            dwell_elapsed_ms=elapsed,
            dwell_total_ms=float(self._cfg("dwell_hold_ms")),
            frozen=self._frozen,
            paused=self.paused,
            face_found=self._face_found,
            positioned=self.display is not None,
        )

    # ---------------------------------------------------------------------- pausa
    def set_paused(self, paused: bool):
        """Pausar libera cualquier hold e ignora todo; reanudar vuelve a IDLE."""
        if paused == self.paused:
            return
        if paused:
            self._release("pause")
            self.paused = True
            self._emit("paused")
        else:
            self.paused = False
            self.state = STATE_IDLE
            self._anchor = None
            self._last_ts = None
            self._prev_closed = False
            self._freeze_until = -1e18
            self._reset_hybrid()  # al reanudar el cursor vuelve a la mirada
            self._fixation.reset()
            self._emit("resumed")

    def toggle_pause(self) -> bool:
        self.set_paused(not self.paused)
        return self.paused

    def release_all(self):
        """Suelta el botón si estaba presionado (idempotente). Usar al cerrar, fallar o salir."""
        self._release("close")

    def _release(self, reason: str, ts: Optional[float] = None):
        was_holding = self.state == STATE_HOLD
        self.state = STATE_IDLE
        self._anchor = None
        if was_holding:
            try:
                self.mouse.up()
            finally:
                if ts is not None and reason == "blink":
                    self._ignore_until = ts + POST_ACTION_IGNORE_S
            self._emit("hold_end")

    # ---------------------------------------------------------------------- tick
    def tick(self, ts: float):
        """Revisión por tiempo sin cuadro nuevo (auto-liberación del hold)."""
        if not self.paused:
            self._check_hold_timeout(ts)

    def _check_hold_timeout(self, ts: float):
        if self.state == STATE_HOLD and ts - self._hold_start >= float(self._cfg("hold_timeout_s")):
            self._release("timeout", ts)
            self._emit("hold_timeout")

    # ------------------------------------------------------------------- cuadro
    def update(self, frame) -> CursorSnapshot:
        """Procesa un TrackingFrame y devuelve el estado resultante."""
        ts = float(frame.timestamp)
        if self.paused:
            return self.snapshot(ts)
        if self.sleeping:  # en reposo solo se escucha el cierre largo que lo reactiva
            self._last_ts = ts
            self._frozen = True
            event = frame.blink_event
            if event is not None and frame.face_found:
                self._handle_blink(event, ts)
            return self.snapshot(ts)
        self._check_hold_timeout(ts)

        dt = 0.0 if self._last_ts is None else max(0.0, ts - self._last_ts)
        self._last_ts = ts
        face = bool(frame.face_found and frame.features is not None)
        closed = bool(frame.eyes_closed) and face
        self._face_found = face
        if self._prev_closed and not closed:
            self._freeze_until = ts + float(self._cfg("freeze_after_blink_ms")) / 1000.0
        self._prev_closed = closed
        frozen = (not face) or closed or ts < self._freeze_until
        self._frozen = frozen
        if frozen:
            self._head_euro.reset()  # al volver, la pose filtrada parte del valor real (sin arrastre)

        # 1) parpadeo: ocurre en la posición congelada, antes de mover el cursor
        event = frame.blink_event
        if event is not None and face:
            self._handle_blink(event, ts)

        wink = getattr(frame, "wink_event", None)
        if wink is not None and face:
            self._handle_wink(wink, ts)

        # 2) movimiento
        if not face:
            self._median.reset()  # sin rostro: la próxima mediana no mezcla con muestras viejas
        if not frozen:
            self._move(frame.features, dt, ts)

        # 3) dwell
        self._update_dwell(ts, dt, frozen)
        return self.snapshot(ts)

    def _filter(self, gx: float, gy: float, dt: float, ts: float) -> Tuple[float, float]:
        """Suavizado de la estimación (One Euro por defecto; exponencial solo para comparar)."""
        if self.pos is None:
            self._euro.reset()
        if self.filter_kind == "exponential":
            if self.pos is None:
                return gx, gy
            alpha = self.smoothing_alpha()
            a = 1.0 if alpha >= 1.0 else 1.0 - (1.0 - alpha) ** (min(dt, MAX_SMOOTHING_DT_S) * REFERENCE_FPS)
            return self.pos[0] + a * (gx - self.pos[0]), self.pos[1] + a * (gy - self.pos[1])
        min_cutoff = smoothing_to_min_cutoff(float(self._cfg("smoothing_percent")))
        if min_cutoff is None:
            self._euro.reset()  # 0 %: sin suavizado, el cursor sigue la estimación cruda
            return gx, gy
        self._euro.min_cutoff = min_cutoff
        self._euro.beta = float(self._cfg("one_euro_beta"))
        self._euro.d_cutoff = float(self._cfg("one_euro_d_cutoff"))
        out = self._euro((gx, gy), ts)
        return float(out[0]), float(out[1])

    def _move(self, features, dt: float, ts: float):
        try:
            self._median.window = int(self._cfg("feature_median_window"))
            filtered = self._median(features)
            gx, gy = self.mapper.predict_one(filtered)
        except Exception:  # noqa: BLE001 - un cuadro corrupto no debe tumbar el control
            return
        if not (math.isfinite(gx) and math.isfinite(gy)):
            return
        gx = min(max(gx, 0.0), self.width - 1.0)
        gy = min(max(gy, 0.0), self.height - 1.0)
        self.pos = self._filter(gx, gy, dt, ts)
        target = self.pos
        if self.pointer_mode == "hybrid":
            target = self._hybrid((gx, gy), features, dt, ts)
        else:
            self._fixation.radius_px = float(self._cfg("fixation_radius_px"))
            target = self._fixation(self.pos, ts)
            self._cursor = None  # al volver al híbrido empieza siguiendo a la mirada
            self._following = True
            self._head_ref = None  # ... y toma como centro la pose de ese momento
        shown = apply_deadzone(self.display, self._snap(target, dt), float(self._cfg("deadzone_px")))
        moved = self.display is None or abs(shown[0] - self.display[0]) >= 0.5 or abs(shown[1] - self.display[1]) >= 0.5
        if moved:
            self.display = shown
            self.mouse.move(shown[0] + self.origin[0], shown[1] + self.origin[1])

    def _hybrid(self, raw_gaze: Tuple[float, float], features, dt: float, ts: float) -> Tuple[float, float]:
        """Modo híbrido (ver docstring del módulo): salto con la mirada, ajuste fino con la cabeza."""
        if smoothing_to_min_cutoff(float(self._cfg("smoothing_percent"))) is None:
            self._gaze_euro.reset()  # 0 %: sin filtro también en el híbrido (la estimación cruda)
            gaze = (float(raw_gaze[0]), float(raw_gaze[1]))
        else:
            g = self._gaze_euro(raw_gaze, ts)
            gaze = (float(g[0]), float(g[1]))
        head = None
        try:
            yaw, pitch = math.degrees(float(features[YAW_INDEX])), math.degrees(float(features[PITCH_INDEX]))
            if math.isfinite(yaw) and math.isfinite(pitch):
                h = self._head_euro((yaw, pitch), ts)
                head = (float(h[0]), float(h[1]))
        except (IndexError, TypeError, ValueError):
            head = None
        if head is not None and self._head_ref is None:
            self._head_ref = head  # primera pose en el modo cabeza: centro fijo del joystick
        if self._cursor is None:
            self._start_follow(gaze, ts)
        elif not self._following and not self._joystick_active:  # girando la cabeza no hay saltos
            anchor = self._jump_anchor or gaze
            if math.hypot(gaze[0] - anchor[0], gaze[1] - anchor[1]) > float(self._cfg("hybrid_jump_px")):
                if self._far_since is None:
                    self._far_since = ts
                if (ts - self._far_since) * 1000.0 >= float(self._cfg("hybrid_jump_ms")):
                    self._start_follow(gaze, ts)
                    self._emit("gaze_jump")
            else:
                self._far_since = None

        if self._following:
            self._cursor = gaze
            self._jump_anchor = gaze
            elapsed = ts - (self._follow_start if self._follow_start is not None else ts)
            if elapsed * 1000.0 >= float(self._cfg("hybrid_settle_ms")):
                self._following = False  # anclado: desde aquí lo mueve la cabeza
        elif head is not None and self._head_ref is not None:
            self._joystick(head, dt)
        return self._cursor

    def _joystick(self, head: Tuple[float, float], dt: float):
        """La cabeza como joystick: zona muerta y velocidad proporcional al giro que la supera."""
        dyaw, dpitch = head[0] - self._head_ref[0], head[1] - self._head_ref[1]
        r = math.hypot(dyaw, dpitch)
        excess = r - float(self._cfg("head_deadzone_deg"))
        self._joystick_active = excess > 0.0
        if not self._joystick_active or r <= 0.0:
            return
        step = float(self._cfg("head_speed_px_s_per_deg")) * excess * min(dt, MAX_HEAD_DT_S)
        # girar hacia la izquierda sube el yaw -> cursor a la izquierda; subir la barbilla baja el pitch
        x = self._cursor[0] - step * dyaw / r
        y = self._cursor[1] + step * dpitch / r
        self._cursor = (min(max(x, 0.0), self.width - 1.0), min(max(y, 0.0), self.height - 1.0))

    def _start_follow(self, gaze: Tuple[float, float], ts: float):
        self._cursor = gaze
        self._jump_anchor = gaze
        self._following = True
        self._follow_start = ts
        self._far_since = None
        self._joystick_active = False

    def _snap(self, pos: Tuple[float, float], dt: float) -> Tuple[float, float]:
        """Radio magnético (tras el One Euro, antes de la zona muerta): mientras la mirada filtrada esté a
        menos de snap_radius_px de un botón, la posición mostrada se acerca a su centro de forma suave
        (snap_strength, independiente de los fps) y se queda ahí; al salir del radio vuelve a la mirada."""
        try:
            targets = self.snap_targets() or []
        except Exception:  # noqa: BLE001 - sin botones no hay atracción
            targets = []
        center = snap_center(pos, targets, float(self._cfg("snap_radius_px")))
        if center is None:
            self._snapped = None
            return pos
        base = self._snapped if self._snapped is not None else pos
        k = snap_strength(dt)
        self._snapped = (base[0] + k * (center[0] - base[0]), base[1] + k * (center[1] - base[1]))
        return self._snapped

    @property
    def wink_mode(self) -> str:
        mode = self._cfg("wink_mode")
        return mode if mode in WINK_MODES else "off"

    def _handle_wink(self, event, ts: float):
        """Guiño voluntario (ver WINK_MODES): clic derecho, o clic del lado del ojo con "per_eye"."""
        mode = self.wink_mode
        if mode == "off" or self.sleeping or ts < self._ignore_until or self.state == STATE_HOLD:
            return
        duration = float(event.duration_ms)
        if not float(self._cfg("blink_click_ms")) <= duration <= float(self._cfg("blink_max_ms")):
            return
        self._mode_blinks.clear()
        if mode == "per_eye" and getattr(event, "eye", "") == "left":
            self.mouse.click()
            name = "click"
        else:
            right = getattr(self.mouse, "right_click", None)
            if right is None:
                return
            right()
            name = "right_click"
        self._ignore_until = ts + POST_ACTION_IGNORE_S
        self._anchor = None
        self._emit(name)

    def _handle_blink(self, event, ts: float):
        if getattr(event, "single_eye", None) and self.wink_mode != "off":
            return  # era un guiño (un solo ojo): lo atiende _handle_wink
        duration = float(event.duration_ms)
        if self.sleeping:
            if duration >= float(self._cfg("wake_close_ms")):
                self._wake(ts)
            return
        if self._cfg("sleep_enabled") and duration >= float(self._cfg("sleep_close_ms")):
            self._sleep(ts)
            return
        if ts < self._ignore_until:
            return
        if self.state == STATE_HOLD:
            if duration >= float(self._cfg("blink_release_ms")):
                self._release("blink", ts)
            else:
                self._count_mode_blink(ts)
            return
        if duration < float(self._cfg("blink_click_ms")):
            self._count_mode_blink(ts)  # parpadeo normal: solo cuenta para cambiar de modo
            return
        self._mode_blinks.clear()
        if duration <= float(self._cfg("blink_max_ms")):
            if getattr(event, "gaze_suspect", False):
                # Mirada por debajo de la fila más baja calibrada: el párpado baja solo y el "parpadeo"
                # puede no ser intencional. No se hace clic (el hold con dwell sigue disponible).
                self._emit("click_blocked")
                return
            if not self._intercepted_click():
                self.mouse.click()
            self._ignore_until = ts + POST_ACTION_IGNORE_S
            self._anchor = None  # el clic reinicia el dwell
            self._emit("click")

    def _intercepted_click(self) -> bool:
        hook = self.click_interceptor
        if hook is None or self.display is None:
            return False
        try:
            return bool(hook(self.display))
        except Exception:  # noqa: BLE001 - ante la duda, clic normal del sistema
            return False

    def _count_mode_blink(self, ts: float):
        """N parpadeos cortos dentro de la ventana alternan el modo (absoluto <-> híbrido)."""
        window = float(self._cfg("mode_blink_window_ms")) / 1000.0
        self._mode_blinks = [t for t in self._mode_blinks if ts - t <= window] + [ts]
        if len(self._mode_blinks) >= int(self._cfg("mode_blinks")):
            self._mode_blinks.clear()
            self.set_pointer_mode("absolute" if self.pointer_mode == "hybrid" else "hybrid")

    def _sleep(self, ts: float):
        self._release("blink", ts)  # un hold activo se suelta antes del reposo
        self.sleeping = True
        self.state = STATE_IDLE
        self._anchor = None
        self._mode_blinks.clear()
        self._frozen = True
        self._emit("sleep")

    def _wake(self, ts: float):
        self.sleeping = False
        self.state = STATE_IDLE
        self._anchor = None
        self._prev_closed = False
        self._freeze_until = ts + float(self._cfg("freeze_after_blink_ms")) / 1000.0
        self._ignore_until = ts + POST_ACTION_IGNORE_S
        self._reset_hybrid()  # vuelve con el cursor donde se mira
        self._fixation.reset()
        self._emit("wake")

    def _update_dwell(self, ts: float, dt: float, frozen: bool):
        if self.state == STATE_HOLD or self.display is None:
            return
        if self.pointer_mode != "hybrid":  # el dwell solo existe con el control por cabeza
            self.state = STATE_IDLE
            self._anchor = None
            return
        if frozen:
            if self._anchor is not None:
                self._dwell_start += dt  # el reloj del dwell se detiene mientras no hay mirada fiable
            return
        p = self.display  # el dwell se mide sobre la posición que ve el usuario
        if self._following or self._joystick_active:  # el cursor se está moviendo: no hay dwell
            self._anchor = p
            self._dwell_start = ts
            self.state = STATE_IDLE
            return
        radius = float(self._cfg("dwell_still_px"))
        if self._anchor is None or math.hypot(p[0] - self._anchor[0], p[1] - self._anchor[1]) > radius:
            self._anchor = p
            self._dwell_start = ts
            self.state = STATE_IDLE
            return
        self.state = STATE_DWELL
        if self._cfg("hold_enabled") and (ts - self._dwell_start) * 1000.0 >= float(self._cfg("dwell_hold_ms")):
            self.mouse.down()
            self.state = STATE_HOLD
            self._hold_start = ts
            self._emit("hold_start")
