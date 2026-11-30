"""Genera el perfil de calibración estándar (profiles/standard_profile.json) a partir de sesiones grabadas.

El perfil estándar permite usar MiraLink sin calibrar: es un mapeo genérico solo con el iris (los rasgos
del iris ya van divididos por el ancho del ojo, así que no dependen de la distancia a la cámara) ajustado
con los puntos de calibración y validación de varias sesiones, con los objetivos en fracciones de la
pantalla (x1000). Al usarlo se escala a la pantalla real (calibration.load_standard_profile) y el control
empieza con un Recentrar, que corrige el sesgo propio de cada persona.

Evaluación (--evaluate, dejando una sesión fuera; 9 sesiones reales de una sola persona, 2560x1440):
genérico ~276 px; tras Recentrar ~161 px (la calibración propia sin corregir daba ~160 px). No probado con
otras personas.

Uso: .\\venv\\Scripts\\python.exe scripts\\build_standard_profile.py [sesiones...] [--evaluate]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import datetime

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from calibration import STANDARD_PROFILE_FIT, STANDARD_PROFILE_SCALE, GazeMapper  # noqa: E402
import gaze_session  # noqa: E402

MIN_SAMPLES = 50


def session_points(session):
    """(rasgos, objetivos en fracción de la pantalla, grupo) de calibración y validación (filtrados)."""
    xs, ys, gs = [], [], []
    for stage, base in (("calibration", 0), ("validation", 50)):
        x, y, g = gaze_session.robust_samples(session, stage)
        if len(x):
            xs.append(np.asarray(x)[:, :10])
            ys.append(np.asarray(y, dtype=float) / [session.width, session.height])
            gs.append(np.asarray(g) + base)
    if not xs:
        return None
    return np.vstack(xs), np.vstack(ys), np.concatenate(gs)


def fit_profile(points):
    x = np.vstack([p[0] for p in points])
    y = np.vstack([p[1] for p in points]) * STANDARD_PROFILE_SCALE
    g = np.concatenate([p[2] + 1000 * i for i, p in enumerate(points)])
    mapper = GazeMapper.from_fit_options(STANDARD_PROFILE_FIT)
    mapper.fit(x, y, g)
    return mapper


def evaluate(names, points, sessions):
    """Dejando una sesión fuera: error en sus puntos de validación sin corregir y tras un Recentrar."""
    raw, recentered = [], []
    for i, s in enumerate(sessions):
        others = [p for j, p in enumerate(points) if j != i]
        m = fit_profile(others)
        vx, vy, vg = s.samples("validation")
        if len(vx) < 20:
            continue
        pred = m.predict(vx[:, :10]) / STANDARD_PROFILE_SCALE * [s.width, s.height]
        meds = {k: np.median(pred[vg == k], axis=0) for k in np.unique(vg)}
        tgt = {k: vy[vg == k][0] for k in meds}
        center = min(meds, key=lambda k: np.hypot(*(tgt[k] - [s.width / 2, s.height / 2])))
        off = tgt[center] - meds[center]  # lo que hace Recentrar con el punto central
        e_raw = np.mean([np.hypot(*(meds[k] - tgt[k])) for k in meds])
        e_rec = np.mean([np.hypot(*(meds[k] + off - tgt[k])) for k in meds if k != center])
        raw.append(e_raw)
        recentered.append(e_rec)
        print(f"  {names[i]}: genérico {e_raw:5.0f} px · tras Recentrar {e_rec:5.0f} px")
    if raw:
        print(f"  media: genérico {np.mean(raw):.0f} px · tras Recentrar {np.mean(recentered):.0f} px")
    return raw, recentered


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sessions", nargs="*", help="sesiones .npz (por defecto, todas las de sessions/)")
    parser.add_argument("--evaluate", action="store_true", help="evalúa dejando una sesión fuera")
    parser.add_argument("--output", default=os.path.join(ROOT, "profiles", "standard_profile.json"))
    args = parser.parse_args(argv)
    paths = args.sessions or sorted(glob.glob(os.path.join(ROOT, "sessions", "session_*.npz")))
    names, points, sessions = [], [], []
    for path in paths:
        s = gaze_session.load_session(path)
        p = session_points(s)
        if p is None or len(p[0]) < MIN_SAMPLES or not s.has_validation:
            print(f"Se omite {os.path.basename(path)} (sin muestras suficientes de calibración y validación)")
            continue
        names.append(os.path.basename(path))
        points.append(p)
        sessions.append(s)
    if len(points) < 2:
        print("Hacen falta al menos 2 sesiones válidas.")
        return 1
    if args.evaluate:
        evaluate(names, points, sessions)
    mapper = fit_profile(points)
    data = mapper.to_dict({"x": 0, "y": 0, "width": STANDARD_PROFILE_SCALE, "height": STANDARD_PROFILE_SCALE})
    data["created"] = datetime.now().isoformat(timespec="seconds")
    data["profile"] = {"kind": "standard", "sessions": names, "targets": "fracción de la pantalla x 1000"}
    data["pose_ref"] = None  # genérico: sin aviso de deriva de la cabeza
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"Perfil estándar guardado en {args.output} ({len(points)} sesiones)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
