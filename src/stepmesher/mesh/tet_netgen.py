"""Tétraèdres par Netgen (paquet `netgen-mesher`), premier essai du repli tétra.

Sur les ferrures, maillage de peau nettement plus régulier que gmsh (sauts de taille 3 % -> 1 %,
« étoiles » 6 % -> 1,5 %) pour un nombre d'éléments voisin à taille x1,25.
Exécuté en sous-processus isolé (Netgen peut planter) qui ne charge ni gmsh ni OCP : Netgen
embarque son propre OpenCASCADE.
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import numpy as np

from .tetcheck import ABQ_EDGES, TET_EDGES, abaqus_order, c3d10_detj_ratio, corner_quality, evaluate_tet, flat_tets


def _linear(mesh):
    X = np.array([p.p for p in mesh.Points()], float)
    T = np.array([[v.nr - 1 for v in el.vertices] for el in mesh.Elements3D()], np.int64)
    return X, T


def run_netgen_attempt(step: str, out_prefix: str, h: float, hmin: float, volume_cad: float,
                       min_q: float, flat_q: float, order: int = 2, grading: float = 0.3,
                       curvature_safety: float = 2.0, refine_rounds: int = 3, label: str = "",
                       micro_pts=None) -> dict:
    """Un essai Netgen sur `step`. Tétra plat (qualité < flat_q, hors micro-arête CAO) : taille
    réduite autour de lui (RestrictH) et remaillage complet, au plus `refine_rounds` fois.
    Les passes d'optimisation de Netgen n'y font rien (011 : 0,027 inchangé) ; baisser `minh`
    globalement fait exploser le nombre d'éléments (raffinement de courbure : x3)."""
    t0 = time.time()
    out = Path(out_prefix)
    res = dict(kind="tet", mesher="netgen", passed=False, status="error", timings={}, size=h,
               algorithms=dict(geometry=label, mesher="netgen", grading=grading, curvature_safety=curvature_safety))
    try:
        try:
            import netgen.meshing as ngm
            from netgen.occ import OCCGeometry
        except ImportError as e:
            raise RuntimeError(f"netgen indisponible ({e}) : pip install netgen-mesher") from e
        mp = ngm.MeshingParameters(maxh=h, minh=hmin, grading=grading, curvaturesafety=curvature_safety,
                                   optsteps2d=5, optsteps3d=5)
        mesh = OCCGeometry(str(step)).GenerateMesh(mp=mp)
        X, T = _linear(mesh)
        if not len(T):
            raise RuntimeError("aucun tétraèdre")
        hist = []
        for _ in range(refine_rounds):
            bad = flat_tets(X, T, hmin, flat_q, micro_pts)
            hist.append(int(len(bad)))
            if not len(bad):
                break
            for e in bad:
                P = X[T[e]]
                lm = float(np.mean([np.linalg.norm(P[j] - P[i]) for i, j in TET_EDGES]))
                c = P.mean(0)
                mp.RestrictH(float(c[0]), float(c[1]), float(c[2]), 0.5 * lm)
            mesh = OCCGeometry(str(step)).GenerateMesh(mp=mp)
            X, T = _linear(mesh)
        res["flat_refinement"] = hist
        res["timings"]["mesh"] = time.time() - t0
        if order == 2:
            mesh.SecondOrder()
        X = np.array([p.p for p in mesh.Points()], float)
        conn = np.array([[v.nr - 1 for v in el.points] for el in mesh.Elements3D()], np.int64)
        skin = np.unique(np.array([v.nr - 1 for el in mesh.Elements2D() for v in el.points], np.int64))
        vol, _ = corner_quality(X, conn[:, :4])
        if (vol <= 0).all():            # orientation globale inversée (milieux replacés par abaqus_order)
            conn[:, [1, 2]] = conn[:, [2, 1]]
        if order == 2:
            conn = abaqus_order(X, conn)
            # nœuds milieux sur la CAO ; élément courbe invalide -> ses milieux sur les arêtes droites
            bad = c3d10_detj_ratio(X, conn) <= 0
            res["curved_invalid"] = int(bad.sum())
            for _ in range(2):
                if not bad.any():
                    break
                for k, (i, j) in enumerate(ABQ_EDGES):
                    sel = conn[bad]
                    X[sel[:, 4 + k]] = 0.5 * (X[sel[:, i]] + X[sel[:, j]])
                bad = c3d10_detj_ratio(X, conn) <= 0
            res["midnodes"] = "sur la CAD" + (f" ({res['curved_invalid']} élément(s) redressé(s))"
                                              if res["curved_invalid"] else "")
        m, reasons, vol, q = evaluate_tet(X, conn, h, hmin, min_q, flat_q, volume_cad, label, micro_pts)
        if order == 2 and bad.any():
            reasons.append(f"{int(bad.sum())} C3D10 courbe(s) invalide(s)")
        m["mesher"] = "netgen"
        res.update(metrics=m, passed=not reasons, reasons=reasons, status="passed" if not reasons else "failed")
        np.savez_compressed(out.with_suffix(".npz"), nodes=X, conn=conn, skin=skin, quality=q)
        res["mesh_file"] = str(out.with_suffix(".npz"))
    except Exception as e:  # noqa: BLE001
        res["status"] = "error"
        res["reasons"] = [f"{type(e).__name__}: {e}"]
        res["traceback"] = traceback.format_exc()[-2000:]
    res["timings"]["total"] = time.time() - t0
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    return res
