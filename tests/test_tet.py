"""Contrôles tétra (mesh/tetcheck.py), absorption des lanières (occ/clean.py) et essai Netgen."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from stepmesher.mesh.tetcheck import (c3d10_detj_ratio, corner_quality, evaluate_tet, flat_tets, imposed_tets,
                                      skin_regularity)

REG = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)


def _cube_tets(n=4):
    """Cube unité découpé en n^3 cubes de 6 tétras (maillage conforme)."""
    g = np.linspace(0, 1, n + 1)
    X = np.array([[x, y, z] for z in g for y in g for x in g])
    idx = lambda i, j, k: i + (n + 1) * (j + (n + 1) * k)  # noqa: E731
    T = []
    for k in range(n):
        for j in range(n):
            for i in range(n):
                c = [idx(i + a, j + b, k + d) for d in (0, 1) for b in (0, 1) for a in (0, 1)]
                for t in ((0, 1, 3, 7), (0, 3, 2, 7), (0, 2, 6, 7), (0, 6, 4, 7), (0, 4, 5, 7), (0, 5, 1, 7)):
                    T.append([c[m] for m in t])
    T = np.array(T)
    v, _ = corner_quality(X, T)
    T[v < 0] = T[v < 0][:, [0, 2, 1, 3]]
    return X, T


def test_regular_tet_quality_is_one():
    _, q = corner_quality(REG, np.array([[0, 1, 2, 3]]))
    assert abs(q[0] - 1.0) < 1e-9


def test_straight_c3d10_detj_ratio_is_one():
    X = REG.copy()
    mids = [0.5 * (X[i] + X[j]) for i, j in ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))]
    X10 = np.vstack([X, mids])
    conn = np.array([list(range(10))])
    v, _ = corner_quality(X10, conn[:, :4])
    if v[0] < 0:
        X10 = X10[[0, 2, 1, 3, 6, 5, 4, 7, 9, 8]]
    assert np.allclose(c3d10_detj_ratio(X10, conn), 1.0)
    X10[4] += 2.0 * (X10[3] - X10[4])          # milieu très décalé -> élément courbe invalide
    assert c3d10_detj_ratio(X10, conn)[0] <= 0


def test_flat_tet_detected_unless_imposed():
    X, T = _cube_tets(2)
    # tétra plat ajouté (4 points presque coplanaires, arêtes ~0,5)
    F = np.array([[2, 0, 0], [2.5, 0, 0], [2, 0.5, 0], [2.25, 0.25, 0.01]])
    X2 = np.vstack([X, F])
    T2 = np.vstack([T, [len(X) + np.arange(4)]])
    v, _ = corner_quality(X2, T2[-1:])
    if v[0] < 0:
        T2[-1] = T2[-1][[0, 2, 1, 3]]
    assert list(flat_tets(X2, T2, hmin=0.5, flat_q=0.1)) == [len(T2) - 1]
    # posé sur un sommet CAO de micro-géométrie : imposé, plus bloquant
    assert imposed_tets(X2, T2, 0.5, micro_pts=[F[0]])[-1]
    m, reasons, _, _ = evaluate_tet(X2, T2, 0.5, 0.5, 0.05, 0.1, 1.0, "test")
    assert any("plat" in r for r in reasons)
    assert any("morceaux" in r for r in reasons)
    m, reasons, _, _ = evaluate_tet(X2, T2, 0.5, 0.5, 0.05, 0.1, 1.0, "test", micro_pts=[F[0]])
    assert not any("plat" in r for r in reasons) and m["geometry_imposed"]["count"] == 1


def test_skin_regularity_of_structured_cube():
    X, T = _cube_tets(4)
    r = skin_regularity(X, T)
    assert r["n_skin_tri"] == 6 * 16 * 2
    assert r["jump_pct"] == 0.0
    m, reasons, _, _ = evaluate_tet(X, T, 0.25, 0.25, 0.05, 0.1, 1.0, "cube")
    assert not reasons and abs(m["volume_mesh"] - 1.0) < 1e-9
    assert m["regularity"]["penalty"] == r["jump_pct"] + r["irregular_pct"]


def _strip_step(path: Path, w=0.4):
    """Prisme : congé R4 à 90°, plat tangent de largeur w, puis pli à 45° (lanière à absorber)."""
    pytest.importorskip("OCP")
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.GC import GC_MakeArcOfCircle
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    P = lambda x, y: gp_Pnt(x, y, 0)  # noqa: E731
    s = 2 ** -0.5
    pts = [P(0, 0), P(20, 0), None, P(24, 4), P(24, 4 + w), P(30, 10 + w), P(30, 20), P(0, 20)]
    w_ = BRepBuilderAPI_MakeWire()
    w_.Add(BRepBuilderAPI_MakeEdge(pts[0], pts[1]).Edge())
    arc = GC_MakeArcOfCircle(P(20, 0), P(20 + 4 * s, 4 - 4 * s), P(24, 4)).Value()
    w_.Add(BRepBuilderAPI_MakeEdge(arc).Edge())
    for a, b in ((3, 4), (4, 5), (5, 6), (6, 7), (7, 0)):
        w_.Add(BRepBuilderAPI_MakeEdge(pts[a], pts[b]).Edge())
    solid = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(w_.Wire()).Face(), gp_Vec(0, 0, 30)).Shape()
    wr = STEPControl_Writer()
    wr.Transfer(solid, STEPControl_AsIs)
    wr.Write(str(path))
    return path


def test_absorb_strip_into_tangent_fillet(tmp_path):
    from stepmesher.occ.clean import absorb_strips
    src = _strip_step(tmp_path / "strip.step")
    r = absorb_strips(src, tmp_path / "out.step", max_width=0.6)
    assert r.status == "cleaned", r.messages
    assert r.stats["strips_found"] == 1 and r.stats["strips_absorbed"] == 1
    assert r.stats["dv_rel"] < 1e-4
    r2 = absorb_strips(r.path, tmp_path / "out2.step", max_width=0.6)
    assert r2.status == "unchanged" and r2.stats["strips_found"] == 0


def test_netgen_attempt_on_strip_part(tmp_path):
    if importlib.util.find_spec("netgen") is None:
        pytest.skip("netgen-mesher absent")
    from stepmesher.strategy.runner import run_isolated
    src = _strip_step(tmp_path / "strip.step", w=2.0)
    # sous-processus : Netgen embarque son OpenCASCADE, OCP est déjà chargé ici
    r = run_isolated("stepmesher.mesh.tet_netgen:run_netgen_attempt",
                     dict(step=str(src), out_prefix=str(tmp_path / "ng"), h=5.0, hmin=1.25, volume_cad=18000.0,
                          min_q=0.05, flat_q=0.1, label="test"), tmp_path / "ng.json", timeout=300)
    assert r["status"] in ("passed", "failed"), r.get("reasons")
    m = r["metrics"]
    assert m["element_type"] == "C3D10" and m["n_negative_volume"] == 0 and m["n_pieces"] == 1
    d = np.load(r["mesh_file"])
    assert d["conn"].shape[1] == 10 and len(d["skin"]) > 0
    assert (c3d10_detj_ratio(d["nodes"], d["conn"]) > 0).all()
    assert r["mesher"] == "netgen"


def test_compare_runs_tet_quality(tmp_path):
    spec = importlib.util.spec_from_file_location("compare_runs", Path(__file__).parents[1] / "tools" / "compare_runs.py")
    cr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cr)
    for d, q in ((tmp_path / "a", 0.2), (tmp_path / "b", 0.05)):
        d.mkdir()
        r = dict(part="p1", status="OK_TET", analysis=dict(kind="massive"), timings=dict(total=1.0),
                 metrics=dict(n_elements=1000, element_type="C3D10", shape_quality=dict(min=q),
                              regularity=dict(jump_pct=1.0, irregular_pct=1.0, penalty=2.0)))
        (d / "p1.json").write_text(json.dumps(r), encoding="utf-8")
    rows = {r["part"]: r["flags"] for r in cr.compare(cr.load_run(tmp_path / "a"), cr.load_run(tmp_path / "b"))}
    assert any(f.startswith("REGRESSION qualité tétra") for f in rows["p1"])
    assert cr.main([str(tmp_path / "a"), str(tmp_path / "b")]) == 1
