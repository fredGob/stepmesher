"""Géométrie à afficher dans l'interface de sélection : triangulation des faces, polylignes des
arêtes CAO, topologie arêtes / faces / sommets. Lecture du STEP BRUT par gmsh (aucun
nettoyage) : l'utilisateur voit les arêtes de la CAO telle qu'elle est.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import gmsh
import numpy as np

from ..edgesel import adaptive_sample, polyline_length

log = logging.getLogger(__name__)


@dataclass
class Scene:
    P: np.ndarray                       # (N, 3) sommets de la triangulation
    T: np.ndarray                       # (M, 3) triangles
    tri_face: np.ndarray                # (M,) face CAO de chaque triangle
    curves: dict                        # courbe -> polyligne (n, 3)
    curve_len: dict                     # courbe -> longueur (mm)
    curve_faces: dict                   # courbe -> faces adjacentes
    curve_ends: dict                    # courbe -> (sommet début, sommet fin) ; -1 si courbe fermée sans sommet
    vertex_xyz: dict                    # sommet -> (3,)
    face_curves: dict                   # face -> courbes du bord
    diag: float
    n_faces: int
    failed_faces: list = field(default_factory=list)
    seconds: float = 0.0

    def vertex_curves(self) -> dict:
        vc: dict = {}
        for c, (a, b) in self.curve_ends.items():
            for v in (a, b):
                if v >= 0:
                    vc.setdefault(v, set()).add(c)
        return vc


def _curve_polyline(c: int, eps: float) -> np.ndarray:
    lo, hi = gmsh.model.getParametrizationBounds(1, c)

    def ev(t):
        return np.asarray(gmsh.model.getValue(1, c, np.asarray(t, float).tolist())).reshape(-1, 3)

    _, X = adaptive_sample(ev, float(lo[0]), float(hi[0]), eps=eps)
    return X


def build_scene(step: str | Path, size: float | None = None, eps: float = 0.005,
                target_unit: str = "MM") -> Scene:
    """Lit `step` (gmsh, sans nettoyage) et construit la scène. `size` : taille des triangles
    d'affichage (défaut : 1 % de la diagonale, plafonnée à 20 mm, comme l'analyse)."""
    t0 = time.time()
    own = not gmsh.isInitialized()
    if own:
        gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.Verbosity", 1)
        gmsh.option.setString("Geometry.OCCTargetUnit", target_unit)
        gmsh.model.add("pick")
        gmsh.model.occ.importShapes(str(step))
        gmsh.model.occ.synchronize()
        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(-1, -1)
        diag = float(np.linalg.norm([xmax - xmin, ymax - ymin, zmax - zmin]))
        if size is None:
            size = min(0.01 * diag, 20.0)
        # --- arêtes : polylignes à flèche < eps (aussi enregistrées dans le fichier de sélection)
        curves, clen, cfaces, cends = {}, {}, {}, {}
        for _, c in gmsh.model.getEntities(1):
            try:
                X = _curve_polyline(c, eps)
            except Exception:  # noqa: BLE001 - courbe dégénérée
                continue
            L = polyline_length(X)
            if L <= 0:
                continue
            curves[c], clen[c] = X, L
            up, down = gmsh.model.getAdjacencies(1, c)
            cfaces[c] = [int(f) for f in up]
            d = [int(p) for p in down]
            if len(d) == 2:
                # sens : le sommet le plus proche du premier point de la polyligne est le début
                pa = np.asarray(gmsh.model.getValue(0, d[0], []))
                pb = np.asarray(gmsh.model.getValue(0, d[1], []))
                if np.linalg.norm(pa - X[0]) > np.linalg.norm(pb - X[0]):
                    d = [d[1], d[0]]
                cends[c] = (d[0], d[1])
            elif len(d) == 1:
                cends[c] = (d[0], d[0])
            else:
                cends[c] = (-1, -1)
        vxyz = {int(p): np.asarray(gmsh.model.getValue(0, p, []), float) for _, p in gmsh.model.getEntities(0)}
        fcurves = {int(f): sorted(abs(int(t)) for _, t in gmsh.model.getBoundary([(2, f)], oriented=False))
                   for _, f in gmsh.model.getEntities(2)}
        # --- faces : triangulation d'affichage
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.option.setNumber("Mesh.MeshSizeMin", size * 0.02)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
        try:
            gmsh.model.mesh.generate(2)
        except Exception as e:  # noqa: BLE001 - quelques faces peuvent échouer
            log.warning("triangulation d'affichage : %s", e)
        tags, coords, _ = gmsh.model.mesh.getNodes()
        P = coords.reshape(-1, 3)
        idx = np.full(int(tags.max()) + 1 if len(tags) else 1, -1, np.int64)
        idx[tags.astype(np.int64)] = np.arange(len(tags))
        Ts, Fs, failed = [], [], []
        for _, f in gmsh.model.getEntities(2):
            et, _, en = gmsh.model.mesh.getElements(2, f)
            got = False
            for t_, n_ in zip(et, en):
                if t_ == 2 and len(n_):
                    tri = idx[np.asarray(n_, np.int64).reshape(-1, 3)]
                    Ts.append(tri)
                    Fs.append(np.full(len(tri), f, np.int64))
                    got = True
            if not got:
                failed.append(int(f))
        T = np.vstack(Ts) if Ts else np.zeros((0, 3), np.int64)
        F = np.concatenate(Fs) if Fs else np.zeros(0, np.int64)
        n_faces = len(gmsh.model.getEntities(2))
    finally:
        if own:
            gmsh.finalize()
        else:
            gmsh.model.remove()
    return Scene(P=P, T=T, tri_face=F, curves=curves, curve_len=clen, curve_faces=cfaces, curve_ends=cends,
                 vertex_xyz=vxyz, face_curves=fcurves, diag=diag, n_faces=n_faces, failed_faces=failed,
                 seconds=time.time() - t0)


def tangent_chain(scene: Scene, start: int, max_turn_deg: float = 20.0, allowed: set | None = None) -> list[int]:
    """Ligne entière : depuis la courbe `start`, prolongement à chaque sommet par LA courbe la plus
    tangente (virage < max_turn_deg ; si deux candidates à moins de 5° l'une de l'autre :
    arrêt, ambigu). Une ligne de lâcher est souvent découpée en plusieurs arêtes CAO."""
    from ..edgesel import tangent_at
    vc = scene.vertex_curves()
    cos_max = np.cos(np.radians(max_turn_deg))
    chain = [start]
    seen = {start}
    for end in (1, 0):                          # vers la fin, puis vers le début
        cur, cur_end = start, end
        while True:
            v = scene.curve_ends.get(cur, (-1, -1))[cur_end]
            if v < 0:
                break
            t_out = tangent_at(scene.curves[cur], 0 if cur_end == 0 else -1)
            best = []
            for c in vc.get(v, ()):
                if c in seen or (allowed is not None and c not in allowed):
                    continue
                a, b = scene.curve_ends[c]
                if a == b:
                    continue
                e = 0 if a == v else 1
                t_in = -tangent_at(scene.curves[c], 0 if e == 0 else -1)   # direction d'entrée dans c
                cs = float(np.dot(t_out, t_in))
                if cs >= cos_max:
                    best.append((cs, c, 1 - e))
            if not best:
                break
            best.sort(reverse=True)
            if len(best) > 1 and np.degrees(np.arccos(min(1, best[1][0]))) - \
                    np.degrees(np.arccos(min(1, best[0][0]))) < 5.0:
                break
            _, c, nxt = best[0]
            seen.add(c)
            if end == 1:
                chain.append(c)
            else:
                chain.insert(0, c)
            cur, cur_end = c, nxt
    return chain
