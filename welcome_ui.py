"""Guía rápida de bienvenida: los gestos de MiraLink en una sola pantalla (mejora (a) de la encuesta de uso).

Se abre al iniciar la aplicación mientras config.json ui.show_welcome sea true y con el botón "Guía rápida"
de la ventana de configuración. Los valores (tiempos de parpadeo, reposo, guiños) salen de la configuración
actual, como en la Ayuda. Botones de 48 px con nombre accesible; hereda el tema de la ventana dueña.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from help_ui import _fmt_s, _inter

WELCOME_TITLE = "Bienvenido a MiraLink"

DIALOG_STYLE = """
QCheckBox { min-height: 48px; spacing: 12px; background: transparent; }
"""
# el recuadro de la casilla usa el color del texto del tema (palette(text) no sigue al .qss)
INDICATOR_STYLE = """
QCheckBox::indicator {{ width: 24px; height: 24px; border: 2px solid {c}; border-radius: 4px; background: transparent; }}
QCheckBox::indicator:checked {{ background: {c}; }}
"""


def welcome_gestures(config: Optional[dict] = None) -> List[Tuple[str, str]]:
    """(gesto, qué hace) con los valores de la configuración actual."""
    from cursor_control import HOTKEY_LABEL, RECENTER_HOTKEY_LABEL

    i = _inter(config)
    rows = [
        ("Mirar", "El cursor va adonde miras."),
        (f"Parpadeo largo ({int(i['blink_click_ms'])} ms o más)", "Clic. Los parpadeos normales no hacen nada."),
    ]
    wink = i.get("wink_mode", "off")
    if wink == "right_click":
        rows.append(("Guiño (cerrar un solo ojo)", "Clic derecho."))
    elif wink == "per_eye":
        rows.append(("Guiño del ojo izquierdo / derecho", "Clic izquierdo / clic derecho."))
    rows.append((
        f"{int(i['mode_blinks'])} parpadeos rápidos",
        "Cambia entre modo mirada y modo cabeza. Para botones pequeños usa el modo cabeza: la mirada "
        "acerca el cursor y un giro suave de la cabeza lo afina.",
    ))
    if i.get("sleep_enabled", True):
        rows.append((
            f"Ojos cerrados {_fmt_s(i['sleep_close_ms'])}",
            f"Reposo: el cursor se detiene (se ve \"En reposo\"). Ciérralos {_fmt_s(i['wake_close_ms'])} para "
            "volver. Se puede desactivar en la tarjeta Gestos.",
        ))
    rows += [
        (HOTKEY_LABEL, "Pausa o reanuda el control en cualquier momento."),
        (RECENTER_HOTKEY_LABEL, "Recentrar: si el cursor queda corrido, mira el punto central."),
    ]
    return rows


WELCOME_STEPS = (
    "Pulsa «Calibrar Rastreador Ocular» y mira cada punto (o elige el perfil estándar para empezar sin calibrar).",
    "Pulsa «Iniciar Control del Cursor».",
    "Usa los gestos de abajo. La Ayuda tiene la guía completa.",
)


class WelcomeDialog(QDialog):
    """Guía rápida no modal. `show_on_start_changed(bool)` avisa del cambio de la casilla."""

    show_on_start_changed = Signal(bool)
    help_requested = Signal()

    def __init__(self, config: Optional[dict] = None, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle(WELCOME_TITLE)
        self.setAccessibleName("Guía rápida de MiraLink")
        self.setModal(False)
        self.resize(900, 760)
        self.setMinimumSize(640, 520)
        self.setStyleSheet(DIALOG_STYLE)
        ui = (config or {}).get("ui", {}) if isinstance(config, dict) else {}
        self.gestures = welcome_gestures(config)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(16)

        title = QLabel(WELCOME_TITLE, self)
        title.setObjectName("title")
        title.setAccessibleName(f"Título: {WELCOME_TITLE}")
        root.addWidget(title)
        subtitle = QLabel("Controla el cursor con la mirada y los parpadeos. Así se empieza:", self)
        subtitle.setObjectName("subtitle")
        subtitle.setWordWrap(True)
        subtitle.setAccessibleName("Subtítulo de la guía rápida")
        root.addWidget(subtitle)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        content = QWidget(scroll)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(16)
        scroll.setWidget(content)
        root.addWidget(scroll, 1)

        steps = QFrame(content)
        steps.setObjectName("card")
        steps_layout = QVBoxLayout(steps)
        steps_layout.setContentsMargins(16, 16, 16, 16)
        steps_layout.setSpacing(8)
        for n, text in enumerate(WELCOME_STEPS, 1):
            label = QLabel(f"{n}. {text}", steps)
            label.setObjectName("description")
            label.setWordWrap(True)
            label.setAccessibleName(f"Paso {n}: {text}")
            steps_layout.addWidget(label)
        content_layout.addWidget(steps)

        card = QFrame(content)
        card.setObjectName("card")
        grid = QGridLayout(card)
        grid.setContentsMargins(16, 16, 16, 16)
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(12)
        header = QLabel("Gestos", card)
        header.setObjectName("title")
        header.setAccessibleName("Título: gestos")
        grid.addWidget(header, 0, 0, 1, 2)
        self.gesture_labels: List[Tuple[QLabel, QLabel]] = []
        for row, (gesture, action) in enumerate(self.gestures, 1):
            g = QLabel(f"<b>{gesture}</b>", card)
            g.setWordWrap(True)
            g.setAccessibleName(gesture)
            a = QLabel(action, card)
            a.setObjectName("description")
            a.setWordWrap(True)
            a.setAccessibleName(f"{gesture}: {action}")
            grid.addWidget(g, row, 0, Qt.AlignTop)
            grid.addWidget(a, row, 1, Qt.AlignTop)
            self.gesture_labels.append((g, a))
        grid.setColumnStretch(0, 2)
        grid.setColumnStretch(1, 3)
        content_layout.addWidget(card)
        content_layout.addStretch(1)

        footer = QWidget(self)
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(0, 0, 0, 0)
        footer_layout.setSpacing(16)
        self.chk_show = QCheckBox("Mostrar esta guía al abrir MiraLink", footer)
        self.chk_show.setAccessibleName("Mostrar la guía rápida al abrir MiraLink")
        self.chk_show.setChecked(bool(ui.get("show_welcome", True)))
        footer_layout.addWidget(self.chk_show, 1)
        self.btn_help = QPushButton("Abrir la Ayuda completa", footer)
        self.btn_help.setProperty("variant", "secondary")
        self.btn_help.setAccessibleName("Abrir la ayuda completa")
        self.btn_help.setMinimumHeight(48)
        footer_layout.addWidget(self.btn_help)
        self.btn_start = QPushButton("Empezar", footer)
        self.btn_start.setProperty("variant", "primary")
        self.btn_start.setAccessibleName("Cerrar la guía rápida y empezar")
        self.btn_start.setMinimumHeight(48)
        self.btn_start.setDefault(True)
        footer_layout.addWidget(self.btn_start)
        root.addWidget(footer)

        self.chk_show.toggled.connect(self.show_on_start_changed.emit)
        self._indicator_color = None
        self.btn_help.clicked.connect(self.help_requested.emit)
        self.btn_start.clicked.connect(self.close)

    def showEvent(self, event):
        super().showEvent(event)
        self.chk_show.ensurePolished()
        color = self.chk_show.palette().color(self.chk_show.foregroundRole()).name()
        if color != self._indicator_color:
            self._indicator_color = color
            self.chk_show.setStyleSheet(INDICATOR_STYLE.format(c=color))
