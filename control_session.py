"""Sesión de control del cursor: une tracker, CursorController, hotkey de emergencia y retroalimentación.

Todas las piezas con hardware (hilo de cámara, mouse, hotkey, ventana de feedback) se crean con
fábricas inyectables para poder probar la orquestación sin hardware.

"Recentrar" (botón o Ctrl+Alt+R) reutiliza el mismo tracker: mientras la pantalla del punto central
está abierta, los cuadros van a ella y el cursor no se mueve.

Botones flotantes (overlay_buttons, etapa 5): solo existen mientras el control está en marcha; se ocultan
en pausa y durante Recentrar. Sus rectángulos alimentan el radio magnético del CursorController; el
teclado y el filtro de color los ejecuta windows_integration.WindowsActions y "Acercar"/"Alejar" la
lupa propia (magnifier): el cursor va a lo que se ve ampliado, mirar los bordes desplaza la vista y la
barra se mantiene dentro de la zona visible. Pausar, Recentrar, detener o un fallo devuelven el zoom a 1x.
"""

from __future__ import annotations

import atexit
import dataclasses
import logging
import time
from typing import Callable, Optional, Tuple

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QGuiApplication

from calibration import (
    CalibrationError,
    PoseDriftMonitor,
    RecenterSession,
    default_calibration_path,
    load_calibration,
    load_standard_profile,
    save_offset,
    screen_geometry_from_qt,
)
from cursor_control import (
    HOTKEY_LABEL,
    RECENTER_HOTKEY_LABEL,
    CursorController,
    DryRunMouse,
    PyAutoGUIMouse,
    Win32Hotkey,
    _WinHotkeyApi,
)

logger = logging.getLogger(__name__)

MSG_NEEDS_CALIBRATION = "Primero calibra el rastreador (o elige el perfil estándar en la tarjeta Calibración)"
MSG_STANDARD_PROFILE = (
    "Perfil estándar (sin calibrar): mira el punto central para recentrar. Calibra para más precisión."
)
# mensajes de la etiqueta de estado para los cambios de modo y el reposo (eventos del controlador)
STATUS_MESSAGES = {
    "mode_hybrid": "Modo cabeza: la mirada salta y la cabeza afina (3 parpadeos cortos: volver a mirada).",
    "mode_absolute": "Modo mirada: el cursor sigue la mirada (3 parpadeos cortos: modo cabeza).",
    "sleep": "Control en reposo: el cursor no se mueve. Cierra los ojos 1 s para volver "
    "(si no quieres el reposo, desactívalo en la tarjeta Gestos).",
    "wake": "Control activo de nuevo.",
}
OVERLAY_CHECK_TICKS = 5  # el temporizador va a 100 ms: la ventana activa se revisa cada 0.5 s (menos CPU)
MSG_RECENTER_NEEDS_CONTROL = f"Inicia el control del cursor para usar Recentrar ({RECENTER_HOTKEY_LABEL})."


def default_recenter_hotkey(callback):
    return Win32Hotkey(
        callback, vk=_WinHotkeyApi.VK_R, label=RECENTER_HOTKEY_LABEL, hotkey_id=_WinHotkeyApi.RECENTER_HOTKEY_ID
    )


def default_screen_size() -> Tuple[int, int]:
    import pyautogui

    size = pyautogui.size()
    return int(size[0]), int(size[1])


class ControlSession(QObject):
    paused_changed = Signal(bool)  # True = control en pausa
    tracker_active_changed = Signal(bool)
    event_occurred = Signal(str)  # click, hold_start, hold_end, ...
    failed = Signal(str)
    recentered = Signal(str)  # resultado de "Recentrar" (aplicado o motivo del fallo)
    pose_warning = Signal(str)  # aviso de deriva de la cabeza ("" = se quitó el aviso)
    camera_status = Signal(str)  # resolución y fps que entrega la cámara (al medirse y si cambian)
    overlay_message = Signal(str)  # resultado de un botón flotante (p. ej. "Lupa: acercar")
    _hotkey_pressed = Signal()  # el hilo del atajo emite; se atiende en el hilo de la GUI
    _recenter_pressed = Signal()

    def __init__(
        self,
        config_getter: Callable[[], dict],
        dry_run: bool = False,
        screen=None,
        calibration_path: Optional[str] = None,
        camera_index_getter: Callable[[], int] = lambda: 0,
        tracker_factory: Optional[Callable[[int], object]] = None,
        mouse_factory: Optional[Callable[[], object]] = None,
        hotkey_factory: Optional[Callable[[Callable[[], None]], object]] = None,
        feedback_factory: Optional[Callable[..., object]] = None,
        screen_size_fn: Callable[[], Tuple[int, int]] = default_screen_size,
        clock: Callable[[], float] = time.monotonic,
        parent=None,
        recenter_hotkey_factory: Optional[Callable[[Callable[[], None]], object]] = None,
        recenter_screen_factory: Optional[Callable[..., object]] = None,
        camera_size_getter: Callable[[], Optional[Tuple[int, int]]] = lambda: None,  # None = nativa
        camera_exposure_getter: Callable[[], str] = lambda: "auto",  # config.json camera.exposure
        overlay_config_getter: Callable[[], dict] = lambda: {"enabled": False},  # config.json overlay
        overlay_factory: Optional[Callable[..., object]] = None,  # (pantalla, config, on_action) -> barra
        actions_factory: Optional[Callable[[bool], object]] = None,  # (dry_run) -> WindowsActions
        magnifier_factory: Optional[Callable[[], object]] = None,  # -> backend con apply(zoom, x, y) y close()
        foreground_is_desktop: Optional[Callable[[], bool]] = None,  # la barra solo se muestra en el escritorio
        desktop_button_factory: Optional[Callable[..., object]] = None,  # botón "Ir al escritorio"
        profile_getter: Callable[[], str] = lambda: "personal",  # config.json tracking.profile
        standard_profile_loader: Callable[[dict], object] = load_standard_profile,
    ):
        super().__init__(parent)
        self.config_getter = config_getter
        self.profile_getter = profile_getter
        self.standard_profile_loader = standard_profile_loader
        self.using_standard_profile = False
        self._recenter_on_first_frame = False  # perfil estándar: Recentrar en cuanto llegue el primer cuadro
        self.dry_run = dry_run
        self._screen = screen
        self.calibration_path = calibration_path or default_calibration_path()
        self.camera_index_getter = camera_index_getter
        self._tracker_factory = tracker_factory
        self._mouse_factory = mouse_factory
        self._hotkey_factory = hotkey_factory
        self._feedback_factory = feedback_factory
        self.screen_size_fn = screen_size_fn
        self.clock = clock
        self.camera_size_getter = camera_size_getter
        self.camera_exposure_getter = camera_exposure_getter
        self.overlay_config_getter = overlay_config_getter
        self._overlay_factory = overlay_factory
        self._actions_factory = actions_factory
        self.overlay = None
        self.actions = None
        self._magnifier_factory = magnifier_factory
        self._foreground_is_desktop = foreground_is_desktop
        self._desktop_button_factory = desktop_button_factory
        self.desktop_button = None  # sustituye a la barra cuando hay una aplicación delante
        self._overlay_shown: Optional[Tuple[bool, bool]] = None  # (barra, botón del escritorio) visibles
        self._timer_ticks = 0
        self.magnifier = None  # backend de la lupa, creado al primer zoom
        self.zoom_view = None  # magnifier.ZoomView de la pantalla del control
        self.zoomed_mouse = None
        self._last_frame_ts: Optional[float] = None
        # Ctrl+Alt+R real solo si el atajo de pausa también es el real (los tests nunca registran el real)
        if recenter_hotkey_factory is None and hotkey_factory is None:
            recenter_hotkey_factory = default_recenter_hotkey
        self._recenter_hotkey_factory = recenter_hotkey_factory
        self._recenter_screen_factory = recenter_screen_factory
        self.tracker = None
        self.controller: Optional[CursorController] = None
        self.hotkey = None
        self.recenter_hotkey = None
        self.recenter_screen = None
        self.pose_monitor: Optional[PoseDriftMonitor] = None
        self._pose_warning_shown = False
        self.camera_status_text = ""
        self._camera_status_at = None
        self.feedback = None
        self.mouse = None
        self.running = False
        self.hotkey_warning = ""
        self._atexit_registered = False
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._on_timer)
        self._hotkey_pressed.connect(self.toggle_pause)
        self._recenter_pressed.connect(self._on_recenter_hotkey)

    # ----------------------------------------------------------- comprobaciones
    def _target_screen(self):
        return self._screen or QGuiApplication.primaryScreen()

    def check_can_start(self):
        """(ok, mensaje, mapper, geometría). Valida calibración (o el perfil estándar) y escala de pantalla.

        Perfil (tracking.profile): "personal" = calibration.json; "standard" = perfil genérico sin calibrar;
        "auto" = la calibración personal si es válida y, si no, el perfil estándar."""
        screen = self._target_screen()
        geom = screen_geometry_from_qt(screen)
        try:
            profile = str(self.profile_getter() or "personal")
        except Exception:  # noqa: BLE001
            profile = "personal"
        mapper = None
        if profile != "standard":
            try:
                mapper = load_calibration(self.calibration_path, geom)
            except CalibrationError as e:
                if profile != "auto":
                    if "No hay calibración" in str(e):
                        return False, MSG_NEEDS_CALIBRATION, None, geom
                    return False, f"La calibración no es válida ({e}). Calibra el rastreador de nuevo.", None, geom
                logger.info("Sin calibración personal válida (%s): perfil estándar", e)
        if mapper is None:
            try:
                mapper = self.standard_profile_loader(geom)
            except CalibrationError as e:
                return False, f"{MSG_NEEDS_CALIBRATION}. ({e})", None, geom
        if not self.dry_run:
            try:
                sw, sh = self.screen_size_fn()
            except Exception as e:  # noqa: BLE001
                return False, f"No se pudo leer la resolución del sistema ({e}). El control real no se inicia.", None, geom
            if (sw, sh) != (geom["width"], geom["height"]):
                return (
                    False,
                    f"La resolución del sistema ({sw}x{sh}) no coincide con la pantalla física que usa la "
                    f"calibración ({geom['width']}x{geom['height']}); por seguridad no se inicia el control real. "
                    "Puedes probar con --dry-run.",
                    None,
                    geom,
                )
        return True, "", mapper, geom

    # ----------------------------------------------------------------- arranque
    def start(self) -> Tuple[bool, str]:
        """Inicia tracker y control. Devuelve (ok, mensaje)."""
        if self.running:
            return True, ""
        ok, msg, mapper, geom = self.check_can_start()
        if not ok:
            return False, msg
        screen = self._target_screen()

        try:
            hotkey = (self._hotkey_factory or (lambda cb: Win32Hotkey(cb)))(self._hotkey_pressed.emit)
            registered = hotkey.start()
            self.hotkey_warning = ""
            if not registered:
                reason = getattr(hotkey, "error", "") or f"No se pudo registrar el atajo {HOTKEY_LABEL}."
                if not self.dry_run:
                    hotkey.stop()
                    return False, f"{reason} Sin el atajo de emergencia no se permite el control real; usa --dry-run."
                self.hotkey_warning = f"{reason} (solo simulación)"
            self.hotkey = hotkey
            self._start_recenter_hotkey()

            self.mouse = (self._mouse_factory or (DryRunMouse if self.dry_run else PyAutoGUIMouse))()
            from magnifier import ZoomedMouse, ZoomView

            # lupa propia: sin zoom ZoomedMouse no cambia nada; con zoom lleva el cursor a lo que se ve
            self.zoom_view = ZoomView(geom["width"], geom["height"])
            self.zoom_view_primary = (geom["x"], geom["y"]) == (0, 0)  # la ampliación de Windows es del principal
            self.zoomed_mouse = ZoomedMouse(self.mouse, self.zoom_view, (geom["x"], geom["y"]))
            if self._feedback_factory is None:
                from cursor_feedback import CursorFeedback

                self._feedback_factory = CursorFeedback
            self.feedback = self._feedback_factory(dpr=float(screen.devicePixelRatio()), dry_run=self.dry_run)
            self._create_overlay(screen)
            self.controller = CursorController(
                mapper,
                self.zoomed_mouse,
                geom["width"],
                geom["height"],
                origin=(geom["x"], geom["y"]),
                config_getter=self.config_getter,
                listener=self._on_controller_event,
                snap_targets=self._snap_targets,
                click_interceptor=self._click_own_button,
            )
            ref = getattr(mapper, "pose_ref", None)
            self.pose_monitor = PoseDriftMonitor(ref) if ref is not None else None
            self._pose_warning_shown = False
            if not self._atexit_registered:
                atexit.register(self._atexit_release)
                self._atexit_registered = True

            factory = self._tracker_factory
            if factory is None:
                from eye_tracker import TrackerThread

                size = self.camera_size_getter()
                exposure = self.camera_exposure_getter()
                blink_model = getattr(mapper, "blink_model", None)  # EAR esperado según la altura de la mirada
                eye = getattr(mapper, "eye", "both")  # los parpadeos se detectan con el ojo de la calibración
                net = getattr(mapper, "gaze_model", None)  # la red con la que se calibró (híbrido iris + red)
                factory = lambda i: TrackerThread(  # noqa: E731
                    i, camera_size=size, blink_model=blink_model, eye=eye, camera_exposure=exposure, gaze_model=net
                )
            self.tracker = factory(self.camera_index_getter())
            self.tracker.frame_ready.connect(self._on_frame)
            self.tracker.failed.connect(self._on_tracker_failed)
            self.running = True
            self.tracker.start()
            self.feedback.show()
            self._sync_overlay()
            self._timer.start()
            self.tracker_active_changed.emit(True)
            self.paused_changed.emit(False)
            self.using_standard_profile = bool(getattr(mapper, "is_standard", False))
            if self.using_standard_profile:
                # el perfil genérico no conoce el sesgo de esta persona: se corrige con un Recentrar en cuanto
                # la cámara entregue el primer cuadro (abrirla puede tardar varios segundos; la pantalla de
                # Recentrar se rinde a los ~7 s sin cuadros)
                self._recenter_on_first_frame = True
                return True, f"{MSG_STANDARD_PROFILE} {self.hotkey_warning}".strip()
            return True, self.hotkey_warning
        except Exception as e:  # noqa: BLE001 - no dejar piezas a medio iniciar
            self.stop()
            return False, f"No se pudo iniciar el control del cursor: {e}"

    # --------------------------------------------------------- botones flotantes
    def _create_overlay(self, screen):
        cfg = dict(self.overlay_config_getter() or {})
        if not cfg.get("enabled", False):
            return
        factory = self._actions_factory
        if factory is None:
            from windows_integration import WindowsActions

            factory = lambda dry: WindowsActions(dry_run=dry)  # noqa: E731
        self.actions = factory(self.dry_run)
        overlay_factory = self._overlay_factory
        if overlay_factory is None:
            from overlay_buttons import make_overlay

            overlay_factory = make_overlay
        self.overlay = overlay_factory(screen, cfg, self._on_overlay_action)
        button_factory = self._desktop_button_factory
        if button_factory is None:
            from overlay_buttons import make_desktop_button

            button_factory = make_desktop_button
        self.desktop_button = button_factory(screen, cfg, self._on_overlay_action)

    def _snap_targets(self):
        """Botones en las coordenadas del cursor (lo que se ve: con zoom, ampliados y desplazados)."""
        # solo la barra: el botón "Ir al escritorio" no atrae el cursor (está junto a la barra de
        # desplazamiento de las aplicaciones y el imán estorbaría al usarla)
        overlay = self.overlay
        if overlay is None:
            return []
        rects = overlay.target_rects()  # vacío si está oculta
        view = self.zoom_view
        if view is not None and view.active:
            rects = [view.rect_to_display(r) for r in rects]
        return rects

    def _click_own_button(self, display_pos) -> bool:
        """Clic por parpadeo sobre un botón flotante de MiraLink: se ejecuta su acción directamente, sin clic
        del sistema. Con la lupa a pantalla completa (API de ampliación) el clic simulado no llegaba a la
        barra y el zoom no se podía quitar. `display_pos` = lo que se ve (relativo a la pantalla)."""
        if not self.running:
            return False
        x, y = float(display_pos[0]), float(display_pos[1])
        view = self.zoom_view
        if view is not None and view.active:
            x, y = view.to_desktop(x, y)
        for widget in (self.overlay, self.desktop_button):
            finder = getattr(widget, "action_at", None) if widget is not None else None
            action = finder(x, y) if finder is not None else None
            if action:
                logger.info("Clic en botón flotante (directo): %s", action)
                QTimer.singleShot(0, self, lambda a=action: self._on_overlay_action(a))  # fuera del cuadro actual
                return True
        return False

    def _desktop_in_front(self) -> bool:
        check = self._foreground_is_desktop
        if check is None:
            from windows_integration import foreground_is_desktop

            check = self._foreground_is_desktop = foreground_is_desktop
        try:
            return bool(check())
        except Exception:  # noqa: BLE001 - si no se puede saber, no tapar las aplicaciones
            return False

    def _sync_overlay(self):
        """Con el control en marcha, sin pausa y sin la pantalla de Recentrar: con el escritorio delante la
        barra; con una aplicación delante (la barra taparía su barra de desplazamiento) solo el botón "Ir al
        escritorio". Lo revisa también el temporizador (OVERLAY_CHECK_TICKS)."""
        overlay = self.overlay
        if overlay is None:
            self._overlay_shown = None
            return
        sleeping = bool(getattr(self.controller, "sleeping", False))
        active = self.running and not self.paused and self.recenter_screen is None and not sleeping
        on_desktop = active and self._desktop_in_front()
        state = (on_desktop, active and not on_desktop)
        if state == self._overlay_shown:
            return
        self._overlay_shown = state
        for widget, visible in ((overlay, state[0]), (self.desktop_button, state[1])):
            if widget is None:
                continue
            widget.setVisible(visible)
            if visible:
                widget.raise_()

    def _on_overlay_action(self, action: str):
        if self.actions is None or not self.running:
            return
        logger.info("Botón flotante: %s", action)
        if action == "zoom":
            message = self.toggle_zoom()
        elif action in ("zoom_in", "zoom_out"):
            message = self.change_zoom(+1 if action == "zoom_in" else -1)
        else:
            message = self.actions.run(action)
        if action == "show_desktop":
            QTimer.singleShot(400, self, self._sync_overlay)  # Win + D tarda un momento: la barra vuelve ya
        self.overlay_message.emit(message)

    # ------------------------------------------------------------------- lupa
    @property
    def zoom(self) -> float:
        return self.zoom_view.zoom if self.zoom_view is not None else 1.0

    def toggle_zoom(self) -> str:
        """Botón "Lupa 200%": activa el 200 % o vuelve a 1x."""
        view = self.zoom_view
        if view is None or not self.running:
            return "Inicia el control del cursor para usar la lupa."
        return self.change_zoom(-1 if view.active else +1)

    def change_zoom(self, step: int) -> str:
        """Acercar (+1) o alejar (-1) con la lupa de MiraLink. Devuelve el mensaje para la interfaz."""
        view = self.zoom_view
        if view is None or not self.running:
            return "Inicia el control del cursor para usar la lupa."
        if not getattr(self, "zoom_view_primary", True):
            return "La lupa solo funciona en la pantalla principal."
        changed = view.zoom_in() if step > 0 else view.zoom_out()
        if not changed:
            return f"Lupa: zoom {view.zoom:g}x ({'máximo' if step > 0 else 'sin zoom'})."
        if not self._apply_view():
            return "No se pudo cambiar el zoom; se volvió a 1x."
        return f"Lupa: zoom {view.zoom:g}x" + (" · mira un borde para desplazar la vista" if view.active else "")

    def _apply_view(self) -> bool:
        """Aplica el zoom y la zona visible al sistema, recoloca la barra y el cursor. False si falló."""
        view = self.zoom_view
        if view is None:
            return False
        try:
            if self.magnifier is None:
                if view.active or self._magnifier_factory is not None:
                    self.magnifier = self._new_magnifier()
            if self.magnifier is not None:
                self.magnifier.apply(view.zoom, view.ox, view.oy)
        except Exception as e:  # noqa: BLE001 - sin lupa se sigue sin zoom
            logger.exception("No se pudo aplicar el zoom")
            view.reset()
            self._close_magnifier()
            self.overlay_message.emit(f"No se pudo usar la lupa: {e}")
            return False
        for widget in (self.overlay, self.desktop_button):
            if widget is not None and hasattr(widget, "set_view"):
                widget.set_view(view.view_rect() if view.active else None, view.zoom)
        if self.zoomed_mouse is not None:
            self.zoomed_mouse.refresh()
        return True

    def _new_magnifier(self):
        if self._magnifier_factory is not None:
            return self._magnifier_factory()
        from magnifier import FakeMagnification, MagnificationApi

        return FakeMagnification() if self.dry_run else MagnificationApi()  # --dry-run no amplía la pantalla

    def reset_zoom(self):
        """Vuelve a 1x (pausa, Recentrar, detener, fallo). Siempre seguro de llamar."""
        view = self.zoom_view
        if view is not None and view.reset():
            logger.info("Lupa: zoom restablecido a 1x")
            self._apply_view()

    def _close_magnifier(self):
        mag, self.magnifier = self.magnifier, None
        if mag is not None:
            try:
                mag.close()
            except Exception:  # noqa: BLE001
                logger.exception("No se pudo cerrar la lupa")

    def _update_zoom_pan(self, frame):
        """Con zoom, mirar una franja del borde desplaza la vista (no sobre los botones flotantes)."""
        ts = float(frame.timestamp)
        dt = 0.0 if self._last_frame_ts is None else max(0.0, ts - self._last_frame_ts)
        self._last_frame_ts = ts
        view, ctrl = self.zoom_view, self.controller
        if view is None or not view.active or ctrl is None:
            return
        gaze = None if ctrl._frozen or ctrl.display is None else ctrl.display
        blocked = ctrl._snapped is not None  # mirando (o yendo a) un botón flotante: no desplazar
        if view.update_pan(gaze, dt, blocked=blocked):
            self._apply_view()

    def _desktop_snapshot(self, snap):
        """El indicador del cursor es una ventana: con zoom se coloca en el punto del escritorio que se ve."""
        view = self.zoom_view
        if view is None or not view.active or self.zoomed_mouse is None:
            return snap
        x, y = self.zoomed_mouse.desktop_point(snap.x, snap.y)
        return dataclasses.replace(snap, x=x, y=y)

    def _start_recenter_hotkey(self):
        """Ctrl+Alt+R no es de seguridad: si no se puede registrar, se avisa y queda el botón."""
        if self._recenter_hotkey_factory is None:
            return
        hk = self._recenter_hotkey_factory(self._recenter_pressed.emit)
        if hk.start():
            self.recenter_hotkey = hk
            return
        hk.stop()
        reason = getattr(hk, "error", "") or f"No se pudo registrar el atajo {RECENTER_HOTKEY_LABEL}."
        note = f"{reason} Recentrar sigue disponible con el botón."
        self.hotkey_warning = f"{self.hotkey_warning} {note}".strip()

    # ---------------------------------------------------------------- recentrar
    def _on_recenter_hotkey(self):
        ok, message = self.recenter()
        if not ok and message:
            self.recentered.emit(message)

    def recenter(self) -> Tuple[bool, str]:
        """Muestra un punto central, recoge ~1 s de muestras con el mismo tracker y aplica un offset."""
        if not self.running or self.controller is None:
            return False, MSG_RECENTER_NEEDS_CONTROL
        if self.recenter_screen is not None:
            self.recenter_screen.raise_()
            return True, ""
        screen = self._target_screen()
        geom = screen_geometry_from_qt(screen)
        self.controller.release_all()  # un hold activo se suelta antes de recentrar
        self.reset_zoom()  # el punto central de Recentrar se dibuja sin ampliar
        factory = self._recenter_screen_factory
        if factory is None:
            from calibration_ui import RecenterScreen

            factory = RecenterScreen
        scr = factory(RecenterSession(geom["width"], geom["height"]), self.controller.mapper, clock=self.clock)
        scr.completed.connect(self._on_recenter_completed)
        scr.aborted.connect(self._on_recenter_aborted)
        self.recenter_screen = scr
        if self.feedback is not None:
            self.feedback.hide()
        self._sync_overlay()
        scr.setGeometry(screen.geometry())
        scr.showFullScreen()
        scr.raise_()
        scr.activateWindow()
        scr.start()
        logger.info("Recentrar: pantalla mostrada")
        return True, ""

    def _close_recenter_screen(self):
        scr, self.recenter_screen = self.recenter_screen, None
        if scr is not None:
            scr.stop()
            scr.hide()
            scr.deleteLater()
        if self.running and self.feedback is not None:
            self.feedback.show()
        self._sync_overlay()

    def _on_recenter_completed(self, offset):
        self._close_recenter_screen()
        if self.controller is None:
            return
        self.controller.mapper.offset = np.asarray(offset, dtype=float)
        message = f"Recentrado: desplazamiento ({offset[0]:+.0f}, {offset[1]:+.0f}) px"
        if getattr(self.controller.mapper, "is_standard", False):
            message += " aplicado al perfil estándar (no se guarda; calibra para más precisión)."
        else:
            try:
                save_offset(self.calibration_path, offset)
                message += " guardado en la calibración."
            except (CalibrationError, OSError) as e:
                message += f" aplicado, pero no se pudo guardar: {e}"
        logger.info(message)
        if self.pose_monitor is not None:  # la pose actual pasa a ser la referencia
            self.pose_monitor.rebase()
            if self._pose_warning_shown:
                self._set_pose_warning("")
        self.recentered.emit(message)

    def _on_recenter_aborted(self, message: str):
        self._close_recenter_screen()
        logger.warning("Recentrar: %s", message)
        self.recentered.emit(message)

    # ------------------------------------------------------------------ eventos
    def _on_frame(self, frame):
        if not self.running or self.controller is None:
            return
        self._check_camera(frame)
        self._check_pose(frame)
        if self._recenter_on_first_frame:
            self._recenter_on_first_frame = False
            self.recenter()
            return
        if self.recenter_screen is not None:
            self.recenter_screen.on_frame(frame)  # mientras se recentra, el cursor no se mueve
            return
        try:
            snap = self.controller.update(frame)
            self._update_zoom_pan(frame)
        except Exception as e:  # noqa: BLE001 - ante cualquier fallo, soltar y detener
            self._fail(f"Error en el control del cursor: {e}")
            return
        if self.feedback is not None:
            self.feedback.update_snapshot(self._desktop_snapshot(snap))

    def _check_camera(self, frame):
        """Resolución y fps reales de la cámara para la etiqueta de estado (cada 5 s como mucho)."""
        fps = float(getattr(frame, "fps", 0.0) or 0.0)
        ts = float(getattr(frame, "timestamp", 0.0))
        if not fps or (self._camera_status_at is not None and ts - self._camera_status_at < 5.0):
            return
        from eye_tracker import MIN_CAMERA_FPS

        self._camera_status_at = ts
        info = getattr(frame, "camera_info", "") or ""
        text = f"Cámara: {info} · {fps:.0f} fps" if info else f"Cámara: {fps:.0f} fps"
        if fps < MIN_CAMERA_FPS:
            text += f" (menos de {MIN_CAMERA_FPS:.0f}: mejora la iluminación)"
        if text != self.camera_status_text:
            self.camera_status_text = text
            self.camera_status.emit(text)

    def _check_pose(self, frame):
        """Aviso de deriva: compara la pose de la cabeza con la de la calibración."""
        monitor = self.pose_monitor
        if getattr(self.controller, "sleeping", False):
            return  # en reposo no se avisa (la persona puede estar leyendo o viendo un video)
        if getattr(self.controller, "pointer_mode", "absolute") == "hybrid":
            # en el modo híbrido girar la cabeza es como se afina el cursor: no es una deriva
            if self._pose_warning_shown:
                self._set_pose_warning("")
            return
        features = getattr(frame, "features", None)
        if monitor is None or not getattr(frame, "face_found", False) or features is None:
            return
        try:
            now = monitor.update(float(frame.timestamp), features)
        except (TypeError, ValueError):
            return
        if now != self._pose_warning_shown and self.recenter_screen is None:
            self._set_pose_warning(monitor.message() if now else "")

    def _set_pose_warning(self, message: str):
        from cursor_feedback import DRIFT_WARNING_TEXT

        self._pose_warning_shown = bool(message)
        setter = getattr(self.feedback, "set_warning", None)
        if setter is not None:
            setter(DRIFT_WARNING_TEXT if message else None)
        if message:
            logger.warning("Deriva de la cabeza: %s", message)
        self.pose_warning.emit(message)

    def _on_controller_event(self, name: str, x: float, y: float):
        if self.feedback is not None:
            self.feedback.notify(name)
        if name in STATUS_MESSAGES:
            logger.info("Control: %s", name)
            self._sync_overlay()  # en reposo no hay botones flotantes
            self.overlay_message.emit(STATUS_MESSAGES[name])
        self.event_occurred.emit(name)

    def _on_timer(self):
        if self.controller is not None:
            self.controller.tick(self.clock())
        self._timer_ticks += 1
        if self._timer_ticks % OVERLAY_CHECK_TICKS == 0:
            self._sync_overlay()  # barra o botón del escritorio según la ventana activa (2 veces por segundo)

    def _on_tracker_failed(self, message: str):
        self._fail(f"Se detuvo el seguimiento: {message}")

    def _fail(self, message: str):
        self.stop()
        self.failed.emit(message)

    # ------------------------------------------------------------------- pausa
    @property
    def paused(self) -> bool:
        return bool(self.controller and self.controller.paused)

    def set_paused(self, paused: bool):
        if self.controller is None:
            return
        self.controller.set_paused(paused)
        if self.controller.paused:
            self.reset_zoom()  # en pausa la pantalla vuelve a 1x (Ctrl+Alt+P también quita el zoom)
        if self.feedback is not None:
            self.feedback.update()
        self._sync_overlay()
        self.paused_changed.emit(self.controller.paused)

    def toggle_pause(self):
        """Alterna la pausa (también lo llama el atajo global Ctrl+Alt+P)."""
        if self.controller is not None:
            self.set_paused(not self.controller.paused)

    # ------------------------------------------------------------------- cierre
    def _atexit_release(self):
        try:
            if self.controller is not None:
                self.controller.release_all()
        except Exception:  # noqa: BLE001
            pass
        self._close_magnifier()  # nunca dejar la pantalla ampliada al salir

    def stop(self):
        """Detiene todo y suelta siempre el botón del mouse. Idempotente."""
        was_running = self.running
        self.running = False
        self._recenter_on_first_frame = False
        self._timer.stop()
        self._close_recenter_screen()
        try:
            if self.controller is not None:
                self.controller.release_all()
        finally:
            if self.zoom_view is not None:
                self.zoom_view.reset()
            self._close_magnifier()  # la pantalla vuelve siempre a 1x
            self._last_frame_ts = None
            tracker, self.tracker = self.tracker, None
            if tracker is not None:
                try:
                    tracker.frame_ready.disconnect(self._on_frame)
                    tracker.failed.disconnect(self._on_tracker_failed)
                except (RuntimeError, TypeError):
                    pass
                tracker.stop()
            hotkey, self.hotkey = self.hotkey, None
            if hotkey is not None:
                hotkey.stop()
            recenter_hotkey, self.recenter_hotkey = self.recenter_hotkey, None
            if recenter_hotkey is not None:
                recenter_hotkey.stop()
            safe = getattr(self.mouse, "safe_release", None)
            if safe:
                safe()
            feedback, self.feedback = self.feedback, None
            if feedback is not None:
                feedback.hide()
                feedback.deleteLater()
            overlay, self.overlay = self.overlay, None
            button, self.desktop_button = self.desktop_button, None
            self._overlay_shown = None
            for widget in (overlay, button):
                if widget is not None:
                    widget.hide()
                    widget.deleteLater()
            self.actions = None
        if was_running:
            self.tracker_active_changed.emit(False)
