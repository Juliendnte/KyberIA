"""Trajectoire du ballon : nettoyage, lissage, angles, changements de direction.

Repris de l'ancien `worker/trajectory.py` (mêmes paramètres, mêmes défauts), avec une
correction : l'angle est attribué au point MILIEU p[t] du triplet p[t-k], p[t], p[t+k],
c'est-à-dire à l'instant du changement de direction, et non au dernier point (l'ancien
code datait chaque contact avec `lookback` frames de retard).

Par segment de jeu continu (ballon visible, pas de saut aberrant) :
- filtre anti-téléportation : un saut > `max_jump_px` coupe le segment ;
- Savitzky-Golay sur x et y (préserve les pics, pas de retard) ;
- angle entre (p[t-k] -> p[t]) et (p[t] -> p[t+k]) ; > `angle_threshold_deg` = changement.
"""

import numpy as np
from scipy.signal import savgol_filter

from kyberia.analysis.base import AnalysisStep, runs
from kyberia.analysis.match import MatchData
from kyberia.core.registry import ANALYZERS

_DIRECTIONS = [
    "droite",
    "bas-droite",
    "bas",
    "bas-gauche",
    "gauche",
    "haut-gauche",
    "haut",
    "haut-droite",
]


def split_on_jumps(xs: np.ndarray, ys: np.ndarray, max_jump: float) -> list[tuple[int, int]]:
    """Découpe un segment là où le ballon « téléporte ». Le point aberrant est écarté."""
    jumps = np.flatnonzero(np.hypot(np.diff(xs), np.diff(ys)) > max_jump) + 1
    bounds, start = [], 0
    for j in jumps:
        bounds.append((start, j))
        start = j + 1
    bounds.append((start, len(xs)))
    return [(s, e) for s, e in bounds if e > s]


def smooth(values: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    n = len(values)
    w = min(window if window % 2 else window - 1, n if n % 2 else n - 1)
    if w < 3:
        return values.astype(float)
    return savgol_filter(values, window_length=w, polyorder=min(polyorder, w - 1))


def turning_angles(xs: np.ndarray, ys: np.ndarray, lookback: int) -> np.ndarray:
    """Angle (degrés) au point t entre t-k->t et t->t+k ; 0 là où il n'est pas calculable."""
    n, k = len(xs), lookback
    out = np.zeros(n)
    if n < 2 * k + 1:
        return out
    p = np.stack([xs, ys], axis=1)
    v1 = p[k : n - k] - p[: n - 2 * k]
    v2 = p[2 * k :] - p[k : n - k]
    norms = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)
    cos = np.divide((v1 * v2).sum(axis=1), norms, out=np.ones_like(norms), where=norms > 0)
    out[k : n - k] = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return out


def direction_labels(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Direction en 8 secteurs (repère image : dy > 0 = vers le bas)."""
    sector = ((np.degrees(np.arctan2(dy, dx)) % 360 + 22.5) // 45).astype(int) % 8
    return np.where(np.hypot(dx, dy) < 0.5, "", np.array(_DIRECTIONS)[sector])


@ANALYZERS.register("trajectory")
class Trajectory(AnalysisStep):
    """Ajoute smooth_x, smooth_y, angle, traj_change, direction à `ball`."""

    requires = ("ball", "rallies")

    def __init__(
        self,
        savgol_window: int = 11,
        savgol_poly: int = 2,
        max_jump_px: float = 200.0,
        angle_lookback: int = 4,
        angle_threshold_deg: float = 60.0,
        angle_source: str = "raw",
    ) -> None:
        if angle_source not in ("raw", "smooth"):
            raise ValueError("angle_source : 'raw' ou 'smooth'")
        self.window, self.poly, self.max_jump = savgol_window, savgol_poly, max_jump_px
        self.lookback, self.threshold, self.angle_source = (
            angle_lookback,
            angle_threshold_deg,
            angle_source,
        )

    def run(self, match: MatchData) -> None:
        ball = match.ball
        n = len(ball)
        sx, sy, angle = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n)
        direction = np.full(n, "", dtype=object)

        usable = (ball["game_state"] == "JEU").to_numpy() & ball["visible"].to_numpy(dtype=bool)
        x, y = ball["x"].to_numpy(), ball["y"].to_numpy()
        for start, end in runs(usable):
            for s, e in split_on_jumps(x[start:end], y[start:end], self.max_jump):
                idx = np.arange(start + s, start + e)
                xs, ys = x[idx], y[idx]
                sx[idx], sy[idx] = (
                    smooth(xs, self.window, self.poly),
                    smooth(ys, self.window, self.poly),
                )
                src = (xs, ys) if self.angle_source == "raw" else (sx[idx], sy[idx])
                angle[idx] = turning_angles(*src, self.lookback)
                if len(idx) > 1:
                    direction[idx[1:]] = direction_labels(np.diff(sx[idx]), np.diff(sy[idx]))

        ball["smooth_x"], ball["smooth_y"] = sx, sy
        ball["angle"] = angle.round(2)
        ball["traj_change"] = (angle > self.threshold).astype(int)
        ball["direction"] = direction
