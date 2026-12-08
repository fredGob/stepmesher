"""Faces choisies « régulières » (stepmesher pick) : enregistrement par points, correspondance
géométrique, maillage en rangées (4 coins automatiques), refus motivé d'une face sans 4 coins.

Pièces synthétiques : plaque trapézoïdale (300 mm, côtés 200 / 120 mm, t = 2 mm), dont la face
du dessus maillée en libre a des nœuds irréguliers ; plaque en L (6 coins).
"""
from __future__ import annotations

from pathlib import Path

import gmsh
import numpy as np
import pytest

from stepmesher.edgesel import EdgeSelection, FaceRecord, face_samples, match_faces, sidecar_path

T = 2.0


def _write_plate(path: Path, outline) -> Path:
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("plaque")
        occ = gmsh.model.occ
        pts = [occ.addPoint(x, y, 0) for x, y in outline]
        lines = [occ.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
        s = occ.addPlaneSurface([occ.addCurveLoop(lines)])
        occ.extrude([(2, s)], 0, 0, T)
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


TRAPEZE = [(0, 0), (300, 0), (300, 200), (0, 120)]
EL = [(0, 0), (240, 0), (240, 70), (70, 70), (70, 200), (0, 200)]


@pytest.fixture(scope="module")
def trapeze(tmp_path_factory) -> Path:
    return _write_plate(tmp_path_factory.mktemp("trapeze") / "trapeze.step", TRAPEZE)


def _face_at_z(scene, z):
    """Face plane du dessus (z = T) ou du dessous (z = 0) : la plus grande à cette cote."""
    best, area = None, -1.0
    for f in np.unique(scene.tri_face):
        Tf = scene.T[scene.tri_face == f]
        X = scene.P[Tf]
        if not np.allclose(X[..., 2], z, atol=1e-6):
            continue
        a = 0.5 * np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1).sum()
        if a > area:
            best, area = int(f), a
    assert best is not None
    return best


def _select_faces(step: Path, faces) -> Path:
    from stepmesher.pick.scene import build_scene
    sc = build_scene(step)
    recs = []
    for z in faces:
        f = _face_at_z(sc, z)
        recs.append(FaceRecord("regular", face_samples(sc.P, sc.T[sc.tri_face == f]).tolist(), tag=f))
    return EdgeSelection(step=step.name, faces=recs).save(sidecar_path(step))


# ----------------------------------------------------------------------------- numpy seul

def test_face_record_roundtrip_and_match(tmp_path):
    P = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0], [20, 0, 0], [20, 10, 0]], float)
    Tr = np.array([[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2]])
    F = np.array([7, 7, 9, 9])
    pts = face_samples(P, Tr[F == 7])
    assert len(pts) == 2 and np.all(pts[:, 0] <= 10 + 1e-9)
    sel = EdgeSelection(step="p.stp", faces=[FaceRecord("regular", pts.tolist(), area=100.0, tag=7)])
    back = EdgeSelection.load(sel.save(tmp_path / "p.keep.json"))
    assert len(back.faces) == 1 and back.faces[0].action == "regular" and back.faces[0].tag == 7
    m = match_faces(back.faces[0].array(), P, Tr, F, tol=0.01)
    assert list(m["faces"]) == [7] and m["missed"] == 0
    # même face déplacée de 1 mm : hors tolérance
    m2 = match_faces(back.faces[0].array() + [0, 0, 1.0], P, Tr, F, tol=0.01)
    assert not m2["faces"]


# ----------------------------------------------------------------------------- maillage

def test_regular_face_is_meshed_in_rows(trapeze, tmp_path, cfg):
    """Face du dessus choisie (peau opposée : reportée sur la peau de référence) : rangées
    régulières, aucun nœud irrégulier ; sans sélection, le maillage libre en a."""
    from stepmesher.process import process_part
    step = tmp_path / trapeze.name
    step.write_bytes(trapeze.read_bytes())
    rep0 = process_part(step, tmp_path / "sans", cfg)
    assert rep0["status"] in ("OK", "OK_APPROX"), rep0.get("reasons")
    n0 = (rep0["metrics"].get("topology") or {}).get("n_irregular", 0)
    _select_faces(step, [T])
    rep1 = process_part(step, tmp_path / "avec", cfg)
    assert rep1["status"] in ("OK", "OK_APPROX"), rep1.get("reasons")
    ur = rep1["user_regular"]
    assert len(ur["asked"]) == 1 and ur["structured"] == ur["asked"] and not ur["refused"]
    n1 = (rep1["metrics"].get("topology") or {}).get("n_irregular", 0)
    assert n1 == 0 and n0 > 0, (n0, n1)


def test_regular_face_without_four_corners_is_refused(tmp_path, cfg):
    from stepmesher.process import process_part
    step = _write_plate(tmp_path / "plaque_L.step", EL)
    _select_faces(step, [0.0])
    rep = process_part(step, tmp_path / "out", cfg)
    assert rep["status"] in ("OK", "OK_APPROX"), rep.get("reasons")
    ur = rep["user_regular"]
    assert len(ur["asked"]) == 1 and not ur["structured"]
    why = list(ur["refused"].values())
    assert why and "coins" in why[0], why


def test_tet_direct_family_with_faces_selected_goes_sc8r(trapeze, tmp_path):
    """Famille en tétra direct par défaut + faces choisies : SC8R tenté (la sélection vaut demande)."""
    from stepmesher.config import load_config
    from stepmesher.process import process_part
    step = tmp_path / trapeze.name
    step.write_bytes(trapeze.read_bytes())
    _select_faces(step, [T])
    cfg = load_config(overrides={"family": {"tet_direct": ["peau", "clip_autre", "fitting", "clip_plat"]}})
    rep = process_part(step, tmp_path / "out", cfg)
    assert rep["status"] in ("OK", "OK_APPROX"), rep.get("reasons")
    assert (rep.get("metrics") or {}).get("element_type", "SC8R") == "SC8R"
    assert rep["user_regular"]["structured"]
