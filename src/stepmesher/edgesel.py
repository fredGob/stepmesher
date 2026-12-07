"""Sélection d'arêtes par l'utilisateur (`stepmesher pick`) : format du fichier, échantillonnage,
correspondance géométrique.

Le fichier `<pièce>.keep.json` (à côté du STEP) décrit chaque arête choisie par ses POINTS, pas
par son numéro : le nettoyage OCP, le bouchage des trous ou la découpe changent la numérotation,
la géométrie reste. Deux actions :

- ``keep``   : arête à GARDER. Sur la peau de référence : protégée des fusions (topologie
  virtuelle, tranches) ; sur l'autre peau (lâcher de plis côté non-moule) : projetée sur la peau
  d'en face et imprimée (face découpée), les rangées d'éléments suivent la ligne ;
- ``remove`` : arête à SUPPRIMER du maillage (faces de peau voisines fusionnées dans le modèle de
  maillage, sommets du contour retirés).

Numpy/scipy seulement (pas de gmsh, pas d'OCP) : utilisé par l'interface, l'import OCP et les essais.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

FORMAT = "stepmesher-edges"
VERSION = 1
SUFFIX = ".keep.json"
ACTIONS = ("keep", "remove")


@dataclass
class EdgeRecord:
    action: str                      # "keep" | "remove"
    points: list                     # polyligne [[x, y, z], ...] (mm), extrémités comprises
    length: float = 0.0
    chain: int = -1                  # n° de ligne (sélection « ligne entière »), -1 = arête seule
    tag: int = 0                     # numéro gmsh dans le STEP brut (information seulement)

    def array(self) -> np.ndarray:
        return np.asarray(self.points, float).reshape(-1, 3)


@dataclass
class EdgeSelection:
    step: str = ""
    step_sha1: str = ""
    records: list = field(default_factory=list)
    created: str = ""
    note: str = ""

    def by_action(self, action: str) -> list:
        return [r for r in self.records if r.action == action]

    def to_json(self) -> dict:
        return dict(format=FORMAT, version=VERSION, step=self.step, step_sha1=self.step_sha1,
                    created=self.created or time.strftime("%Y-%m-%d %H:%M:%S"), note=self.note,
                    edges=[asdict(r) for r in self.records])

    @classmethod
    def from_json(cls, d: dict) -> "EdgeSelection":
        if d.get("format") != FORMAT:
            raise ValueError(f"fichier de sélection inconnu (format {d.get('format')!r})")
        recs = []
        for e in d.get("edges", []):
            if e.get("action") not in ACTIONS:
                raise ValueError(f"action inconnue : {e.get('action')!r}")
            recs.append(EdgeRecord(action=e["action"], points=e["points"], length=float(e.get("length", 0.0)),
                                   chain=int(e.get("chain", -1)), tag=int(e.get("tag", 0))))
        return cls(step=d.get("step", ""), step_sha1=d.get("step_sha1", ""), records=recs,
                   created=d.get("created", ""), note=d.get("note", ""))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_json(), indent=1, ensure_ascii=False))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "EdgeSelection":
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def sidecar_path(step: str | Path) -> Path:
    """`piece.stp` -> `piece.keep.json` (même dossier)."""
    step = Path(step)
    return step.with_name(step.stem + SUFFIX)


def find_sidecar(step: str | Path) -> Path | None:
    p = sidecar_path(step)
    return p if p.exists() else None


def file_sha1(path: str | Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- échantillonnage

def adaptive_sample(evaluate: Callable[[np.ndarray], np.ndarray], t0: float, t1: float, eps: float = 0.005,
                    n0: int = 9, max_iter: int = 14, max_points: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    """Polyligne d'une courbe paramétrée dont la flèche est < eps (mm) : segments coupés en deux
    tant que le point milieu s'écarte de la corde. `evaluate(t)` -> (n, 3). Retourne (t, X).
    Pas uniforme en paramètre insuffisant : un petit arc dans une longue courbe concaténée
    n'aurait que quelques points (cf. occ/virtual.skin_maps)."""
    t = np.linspace(t0, t1, n0)
    X = np.asarray(evaluate(t), float).reshape(-1, 3)
    for _ in range(max_iter):
        tm = 0.5 * (t[:-1] + t[1:])
        Xm = np.asarray(evaluate(tm), float).reshape(-1, 3)
        dev = np.linalg.norm(Xm - 0.5 * (X[:-1] + X[1:]), axis=1)
        cut = dev > eps
        if not cut.any() or len(t) + int(cut.sum()) > max_points:
            break
        t_new = np.empty(len(t) + int(cut.sum()))
        X_new = np.empty((len(t_new), 3))
        k = 0
        for i in range(len(t) - 1):
            t_new[k], X_new[k] = t[i], X[i]
            k += 1
            if cut[i]:
                t_new[k], X_new[k] = tm[i], Xm[i]
                k += 1
        t_new[k], X_new[k] = t[-1], X[-1]
        t, X = t_new, X_new
    return t, X


def polyline_length(X: np.ndarray) -> float:
    X = np.asarray(X, float).reshape(-1, 3)
    return float(np.linalg.norm(np.diff(X, axis=0), axis=1).sum()) if len(X) > 1 else 0.0


# ----------------------------------------------------------------------------- distances

def point_polyline_distance(Q: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Distance exacte de chaque point de Q (m, 3) à la polyligne P (n, 3)."""
    Q = np.asarray(Q, float).reshape(-1, 3)
    P = np.asarray(P, float).reshape(-1, 3)
    if len(P) == 1:
        return np.linalg.norm(Q - P[0], axis=1)
    A, B = P[:-1], P[1:]
    AB = B - A
    L2 = np.maximum((AB * AB).sum(1), 1e-30)
    out = np.empty(len(Q))
    # par blocs : m x (n-1) peut être gros (7 m de ligne)
    step = max(1, int(2_000_000 // max(len(A), 1)))
    for s in range(0, len(Q), step):
        q = Q[s:s + step, None, :]
        u = np.clip(((q - A[None]) * AB[None]).sum(2) / L2[None], 0.0, 1.0)
        d = np.linalg.norm(q - (A[None] + u[..., None] * AB[None]), axis=2)
        out[s:s + step] = d.min(1)
    return out


def _bbox_gap(P: np.ndarray, Q: np.ndarray) -> float:
    lo = np.maximum(P.min(0), Q.min(0))
    hi = np.minimum(P.max(0), Q.max(0))
    return float(np.linalg.norm(np.maximum(lo - hi, 0.0)))


def match_curves(record_pts: np.ndarray, curves: dict, tol: float, end_skip: float = 0.0) -> dict:
    """Courbes du modèle courant portées par une arête enregistrée.

    `curves` : {tag: polyligne (n, 3)}. Une courbe appartient à l'arête si tous ses points
    (hors `end_skip` mm à chaque bout : sommets déplacés par l'effondrement des micro-arêtes)
    sont à moins de `tol` de la polyligne enregistrée. Retourne dict(tags, coverage, gap) :
    coverage = fraction de la longueur enregistrée couverte par ces courbes."""
    R = np.asarray(record_pts, float).reshape(-1, 3)
    lo, hi = R.min(0) - tol, R.max(0) + tol
    tags = []
    for tag, C in curves.items():
        C = np.asarray(C, float).reshape(-1, 3)
        if len(C) < 2 or (C.max(0) < lo).any() or (C.min(0) > hi).any():
            continue
        Q = C
        if end_skip > 0:
            s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
            keep = (s >= end_skip) & (s <= s[-1] - end_skip)
            if keep.sum() < 1:
                keep = np.zeros(len(C), bool)
                keep[len(C) // 2] = True
            Q = C[keep]
        if point_polyline_distance(Q, R).max() <= tol:
            tags.append(tag)
    coverage, gap = 0.0, float("inf")
    if tags:
        # points de l'arête enregistrée, rééchantillonnés tous les ~tol, couverts par les courbes
        Rd = densify(R, max(tol, 1e-3) * 4)
        d = np.full(len(Rd), np.inf)
        for t in tags:
            d = np.minimum(d, point_polyline_distance(Rd, np.asarray(curves[t], float).reshape(-1, 3)))
        coverage = float((d <= 2 * tol + end_skip).mean())
        gap = float(d.max())
    return dict(tags=tags, coverage=coverage, gap=gap)


def densify(P: np.ndarray, step: float) -> np.ndarray:
    """Points de la polyligne P tous les `step` (sommets d'origine compris)."""
    P = np.asarray(P, float).reshape(-1, 3)
    out = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / max(step, 1e-9))))
        u = np.linspace(0, 1, n + 1)[1:, None]
        out.append(a + u * (b - a))
    return np.vstack(out)


def tangent_at(P: np.ndarray, end: int, span: float = 0.0) -> np.ndarray:
    """Tangente unitaire sortante de la polyligne à son extrémité `end` (0 = début, -1 = fin),
    moyennée sur `span` mm (0 = premier segment non dégénéré)."""
    P = np.asarray(P, float).reshape(-1, 3)
    Q = P if end == 0 else P[::-1]
    a = Q[0]
    for b in Q[1:]:
        v = b - a
        n = np.linalg.norm(v)
        if n > 1e-9 and n >= span:
            return -v / n          # sens sortant : du point intérieur vers l'extrémité
    v = Q[-1] - Q[0]
    return -v / max(np.linalg.norm(v), 1e-30)
