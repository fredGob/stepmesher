"""Arêtes choisies par l'utilisateur (stepmesher pick) : fichier de sélection, correspondance
géométrique, chaîne tangente, projection / découpe OCP, prise en compte au maillage, interface VTK.

Pièce synthétique « plaque à lâcher de pli » : dessous plat (face moule, une seule face par
moitié), dessus à 2,0 mm pour x < 97,3, rampe jusqu'à 107,3, 1,5 mm au-delà ; deux moitiés
en y (0-50, 50-100) fusionnées : la ligne de lâcher x = 97,3 du dessus = 2 arêtes CAO.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import gmsh
import numpy as np
import pytest

from stepmesher.edgesel import (EdgeRecord, EdgeSelection, adaptive_sample, match_curves, point_polyline_distance,
                                sidecar_path, tangent_at)

X_DROP, X_END = 97.3, 107.3            # abscisses « non rondes » : pas sur la grille par hasard


def _write_ply_drop_plate(path: Path) -> Path:
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Geometry.OCCBooleanSimplify", 0)     # faces des deux moitiés gardées
        gmsh.model.add("lacher")
        occ = gmsh.model.occ
        prof = [(0, 0), (200, 0), (200, 1.5), (X_END, 1.5), (X_DROP, 2.0), (0, 2.0)]
        vols = []
        for y0 in (0.0, 50.0):
            pts = [occ.addPoint(x, y0, z) for x, z in prof]
            lines = [occ.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
            s = occ.addPlaneSurface([occ.addCurveLoop(lines)])
            ex = occ.extrude([(2, s)], 0, 50, 0)
            vols += [d for d in ex if d[0] == 3]
        occ.fuse([vols[0]], [vols[1]])
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


@pytest.fixture(scope="module")
def plate(tmp_path_factory) -> Path:
    return _write_ply_drop_plate(tmp_path_factory.mktemp("lacher") / "plaque_lacher.step")


def _drop_line_selection(scene, x=X_DROP, z=2.0) -> EdgeSelection:
    tags = [c for c, X in scene.curves.items()
            if np.allclose(X[:, 0], x, atol=1e-6) and np.allclose(X[:, 2], z, atol=1e-6)]
    assert len(tags) == 2, tags
    recs = [EdgeRecord("keep", scene.curves[c].tolist(), scene.curve_len[c], chain=0, tag=c) for c in tags]
    return EdgeSelection(step="plaque_lacher.step", records=recs)


# ----------------------------------------------------------------------------- numpy seul

def test_selection_roundtrip(tmp_path):
    sel = EdgeSelection(step="p.stp", records=[
        EdgeRecord("keep", [[0, 0, 0], [1, 0, 0]], 1.0, chain=3, tag=7),
        EdgeRecord("remove", [[0, 1, 0], [0, 2, 0]], 1.0)])
    p = sel.save(tmp_path / "p.keep.json")
    back = EdgeSelection.load(p)
    assert [r.action for r in back.records] == ["keep", "remove"]
    assert back.records[0].chain == 3 and back.records[0].tag == 7
    assert sidecar_path("/a/b/piece.stp") == Path("/a/b/piece.keep.json")
    bad = json.loads(p.read_text())
    bad["edges"][0]["action"] = "garder"
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        EdgeSelection.load(tmp_path / "bad.json")


def test_adaptive_sample_chord_error():
    R = 2000.0                      # longue courbe peu cintrée : le pas uniforme ne suffit pas
    ev = lambda t: np.c_[R * np.cos(t), R * np.sin(t), 0 * t]  # noqa: E731
    t, X = adaptive_sample(ev, 0.0, 3.5 / R * 1000, eps=0.005)
    mid = ev(0.5 * (t[:-1] + t[1:]))
    assert np.linalg.norm(mid - 0.5 * (X[:-1] + X[1:]), axis=1).max() <= 0.005
    assert np.allclose(tangent_at(np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]]), -1), [1, 0, 0])
    assert np.allclose(tangent_at(np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]]), 0), [-1, 0, 0])


def test_match_curves_split_and_offset():
    rec = np.c_[np.linspace(0, 100, 11), np.zeros(11), np.zeros(11)]
    curves = {1: np.array([[0, 0, 0], [40, 0, 0]]), 2: np.array([[40, 0, 0], [100, 0, 0]]),
              3: np.array([[0, 0.2, 0], [100, 0.2, 0]]),          # parallèle à 0,2 mm : pas elle
              4: np.array([[100, 0, 0], [100, 50, 0]])}           # touche le bout seulement
    m = match_curves(rec, curves, tol=0.05)
    assert sorted(m["tags"]) == [1, 2] and m["coverage"] > 0.99
    assert point_polyline_distance(np.array([[50, 3, 0]]), rec)[0] == pytest.approx(3.0)


# ----------------------------------------------------------------------------- gmsh / OCP

def test_scene_tangent_chain(plate):
    from stepmesher.pick.scene import build_scene, tangent_chain
    sc = build_scene(plate)
    line = [c for c, X in sc.curves.items()
            if np.allclose(X[:, 0], X_DROP, atol=1e-6) and np.allclose(X[:, 2], 2.0, atol=1e-6)]
    assert len(line) == 2
    assert sorted(tangent_chain(sc, line[0])) == sorted(line)     # ligne entière : les 2 arêtes
    # bord en y = 0 du dessus : la chaîne s'arrête au coin (virage de 90°)
    assert all(len(sc.curve_faces[c]) == 2 for c in line)


def test_imprint_projects_ply_drop_on_mould_face(plate, tmp_path):
    pytest.importorskip("OCP")
    from stepmesher.occ.imprint import imprint_kept_edges
    from stepmesher.pick.scene import build_scene
    sel = _drop_line_selection(build_scene(plate))
    r = imprint_kept_edges(plate, tmp_path / "imp.step", sel)
    assert r.status == "imprinted", r.messages
    assert r.stats["projected_edges"] == 2 and r.stats["valid"]
    assert r.stats["n_faces_after"] == r.stats["n_faces_before"] + 2      # dessous coupé dans les 2 moitiés
    # la ligne existe maintenant sur la face moule (z = 0)
    sc2 = build_scene(r.path)
    assert len([c for c, X in sc2.curves.items()
                if np.allclose(X[:, 0], X_DROP, atol=1e-4) and np.allclose(X[:, 2], 0.0, atol=1e-4)]) == 2
    # déjà présente : rien à faire la seconde fois (ligne retrouvée sur la peau d'en face)
    r2 = imprint_kept_edges(r.path, tmp_path / "imp2.step", sel)
    assert r2.status == "unchanged" and r2.stats["already_present"] == 2


def test_mesh_follows_kept_line(plate, tmp_path, cfg):
    """Maillage complet : avec la sélection, la face moule (peau de référence) porte une rangée
    de nœuds sur la ligne de lâcher ; sans, non."""
    pytest.importorskip("OCP")
    from stepmesher.pick.scene import build_scene
    from stepmesher.process import process_part
    step = tmp_path / "plaque_lacher.step"
    step.write_bytes(plate.read_bytes())

    def nodes_on_line(rep):
        inp = Path(rep.get("output", ""))
        assert inp.is_file(), rep.get("output")
        X = _inp_nodes(inp)
        on = X[(np.abs(X[:, 0] - X_DROP) < 1e-3) & (np.abs(X[:, 2]) < 1e-3)]
        return len(np.unique(np.round(on[:, 1], 3)))

    rep0 = process_part(step, tmp_path / "sans", cfg)
    n0 = nodes_on_line(rep0)
    _drop_line_selection(build_scene(step)).save(sidecar_path(step))
    rep1 = process_part(step, tmp_path / "avec", cfg)
    assert rep1["status"] in ("OK", "OK_APPROX"), rep1.get("reasons")
    assert rep1["edges"]["imprint"] == "imprinted"
    n1 = nodes_on_line(rep1)
    assert n1 >= 6 > n0


def test_mesh_removed_inner_line(plate, tmp_path, cfg):
    """Ligne de jonction y = 50 de la face moule (deux moitiés) désignée « à supprimer » : les deux
    faces de peau de référence sont réunies dans le modèle de maillage, maillage toujours valide."""
    pytest.importorskip("OCP")
    from stepmesher.pick.scene import build_scene
    from stepmesher.process import process_part
    step = tmp_path / "plaque_lacher.step"
    step.write_bytes(plate.read_bytes())
    sc = build_scene(step)
    tags = [c for c, X in sc.curves.items()
            if np.allclose(X[:, 1], 50.0, atol=1e-6) and np.allclose(X[:, 2], 0.0, atol=1e-6)]
    assert len(tags) == 1
    EdgeSelection(step=step.name, records=[EdgeRecord("remove", sc.curves[c].tolist(), sc.curve_len[c], tag=c)
                                           for c in tags]).save(sidecar_path(step))
    rep = process_part(step, tmp_path / "out", cfg)
    assert rep["status"] in ("OK", "OK_APPROX"), rep.get("reasons")
    assert rep["edges"]["remove"] == 1 and "imprint" not in rep["edges"]
    msgs = " | ".join(rep["analysis"]["messages"])
    assert "réunies" in msgs, msgs


# panneau composite : renfort central à 2 lâchers en BOUCLES FERMÉES (rampes 1:20, palier) +
# chute traversante ; face moule plane d'un seul tenant
PANEL_C = (250.0, 150.0)
PANEL_LOOPS = [(130.0, 80.0, 40.0, 2.0), (120.0, 70.0, 30.0, 2.5), (105.0, 55.0, 15.0, 2.5), (95.0, 45.0, 5.0, 3.0)]


def _write_composite_panel(path: Path) -> Path:
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("panneau")
        occ = gmsh.model.occ
        cx, cy = PANEL_C

        def rrect(a, b, r, z):
            P = lambda x, y: occ.addPoint(cx + x, cy + y, z)  # noqa: E731
            c = [P(sx * (a - r), sy * (b - r)) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
            p = [P(a, -(b - r)), P(a, b - r), P(a - r, b), P(-(a - r), b), P(-a, b - r), P(-a, -(b - r)),
                 P(-(a - r), -b), P(a - r, -b)]
            cs = []
            for k in range(4):
                cs.append(occ.addLine(p[2 * k], p[2 * k + 1]))
                cs.append(occ.addCircleArc(p[2 * k + 1], c[k], p[(2 * k + 2) % 8]))
            return occ.addWire(cs)
        prof = [(0, 0), (500, 0), (500, 1.5), (410, 1.5), (400, 2.0), (0, 2.0)]
        pts = [occ.addPoint(x, 0, z) for x, z in prof]
        s_ = occ.addPlaneSurface([occ.addCurveLoop([occ.addLine(pts[i], pts[(i + 1) % 6]) for i in range(6)])])
        base = [d for d in occ.extrude([(2, s_)], 0, 300, 0) if d[0] == 3]
        L = PANEL_LOOPS
        parts = (occ.addThruSections([rrect(*L[0]), rrect(*L[1])], makeSolid=True, makeRuled=True)
                 + occ.addThruSections([rrect(*L[2]), rrect(*L[3])], makeSolid=True, makeRuled=True)
                 + occ.addThruSections([rrect(*L[1][:3], 2.0), rrect(*L[1])], makeSolid=True, makeRuled=True))
        occ.fuse(base, [d for d in parts if d[0] == 3])
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def _on_loop(X, a, b, r, tol=1e-3):
    dx = np.abs(X[:, 0] - PANEL_C[0]) - (a - r)
    dy = np.abs(X[:, 1] - PANEL_C[1]) - (b - r)
    d = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - r
    return np.abs(d) < tol


def test_composite_panel_closed_ply_drop_loops(tmp_path):
    """Panneau composite plan à lâchers de plis : classé plaque (SC8R, configuration par défaut,
    pas de tétra direct) ; chaque boucle de lâcher choisie d'un Maj+clic est imprimée sur la face
    moule (boucle FERMÉE à l'intérieur d'une face) et porte une rangée de nœuds ; les 4 bandes
    entre deux lignes successives (rampes, palier) sont coupées en deux pour être maillées en
    rangées régulières (`[edges] band_cuts`)."""
    pytest.importorskip("OCP")
    from stepmesher.config import load_config
    from stepmesher.pick.scene import build_scene, tangent_chain
    from stepmesher.process import process_part
    step = _write_composite_panel(tmp_path / "panneau.step")
    sc = build_scene(step)
    recs = []
    for k, (a, b, r, z) in enumerate(PANEL_LOOPS):
        seed = next(c for c, X in sc.curves.items() if _on_loop(X, a, b, r).all() and np.allclose(X[:, 2], z, atol=1e-4))
        loop = tangent_chain(sc, seed)                       # Maj+clic : la boucle entière
        assert len(loop) == 8
        recs += [EdgeRecord("keep", sc.curves[c].tolist(), sc.curve_len[c], chain=k) for c in loop]
    EdgeSelection(step=step.name, records=recs).save(sidecar_path(step))
    rep = process_part(step, tmp_path / "out", load_config())
    assert rep["analysis"]["family"] == "peau", rep["analysis"].get("family_reason")
    assert rep["status"] in ("OK", "OK_APPROX"), rep.get("reasons")
    assert rep["edges"]["imprint"] == "imprinted"
    assert rep["edges"]["imprint_stats"]["bands_cut"] == 4, rep["edges"]["imprint_stats"]
    # 3 bandes de la face moule coupées en deux = 6 faces à 4 coins maillées en rangées (sans
    # coupe : anneaux, 0 face attendue régulière, 1,3 % de petits éléments)
    assert rep["metrics"]["topology"]["n_expected_faces"] >= 6, rep["metrics"]["topology"]
    assert rep["metrics"]["regularity"]["small_pct"] < 1.0, rep["metrics"]["regularity"]
    X = _inp_nodes(Path(rep["output"]))
    bot = X[np.abs(X[:, 2]) < 1e-3]
    for a, b, r, _ in PANEL_LOOPS:
        assert _on_loop(bot, a, b, r).sum() >= 40, (a, b, r)


def _inp_nodes(path: Path) -> np.ndarray:
    X, on = [], False
    for line in path.read_text().splitlines():
        if line.startswith("*"):
            on = line.upper().startswith("*NODE") and "OUTPUT" not in line.upper()
            continue
        if on and line.strip():
            v = line.split(",")
            X.append([float(v[1]), float(v[2]), float(v[3])])
    return np.array(X)


# ----------------------------------------------------------------------------- interface VTK

def test_pick_app_offscreen(plate, tmp_path):
    """Clics simulés dans la fenêtre (rendu hors écran, sous-processus : un VTK sans affichage
    peut planter le processus)."""
    pytest.importorskip("vtkmodules")
    script = textwrap.dedent(f"""
        import json, numpy as np
        from stepmesher.pick.scene import build_scene
        from stepmesher.pick.app import PickApp
        sc = build_scene({str(plate)!r})
        app = PickApp({str(plate)!r}, sc, out_path={str(tmp_path / 'sel.keep.json')!r}, offscreen=True, size=(800, 600))
        app.set_view(direction=(0.2, -0.3, 1.0), up=(0, 1, 0))
        app.win.Render()
        line = [c for c, X in sc.curves.items() if np.allclose(X[:, 0], 97.3) and np.allclose(X[:, 2], 2.0)]
        c0 = line[0]
        X = sc.curves[c0]
        x, y = app._to_display(X.mean(0)[None])[0]
        got = app.click(x, y)
        r1 = sorted(app.state)
        got2 = app.click(x, y, shift=True)            # ligne entière
        r2 = sorted(app.state)
        app.mode = "remove"
        app.toggle([c0])
        r3 = {{int(k): v[0] for k, v in app.state.items()}}
        app.undo_last()
        p = app.save()
        app2 = PickApp({str(plate)!r}, sc, out_path=p, offscreen=True, size=(800, 600))
        app.snapshot({str(tmp_path / 'snap.png')!r})
        print(json.dumps(dict(c0=c0, line=sorted(line), got=got, r1=r1, r2=r2, r3=r3,
                              reload=sorted(app2.state), file=str(p))))
    """)
    env = dict(os.environ)
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=300)
    if r.returncode != 0:
        if any(k in r.stderr for k in ("X server", "DISPLAY", "EGL", "OSMesa")) or r.returncode < 0:
            pytest.skip(f"rendu VTK indisponible ici ({r.returncode})")
        raise AssertionError(r.stderr[-2000:])
    d = json.loads(r.stdout.strip().splitlines()[-1])
    assert d["got"] == [d["c0"]] and d["r1"] == [d["c0"]]
    assert d["r2"] == d["line"]                      # Maj+clic : les 2 arêtes de la ligne
    assert d["r3"][str(d["c0"])] == "remove"          # clés JSON : chaînes
    assert d["reload"] == d["line"]                  # relu depuis le fichier (correspondance géométrique)
    sel = EdgeSelection.load(d["file"])
    assert len(sel.by_action("keep")) == 2 and sel.records[0].chain >= 0
    assert (tmp_path / "snap.png").stat().st_size > 1000


# ----------------------------------------------------------------------------- bandes entre lignes

def _ring(outer, inner):
    """Face plane à un trou (OCP) ; outer, inner = ("cercle", cx, cy, r) ou ("rect", x0, y0, x1, y1)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, \
        BRepBuilderAPI_MakeWire
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt

    def wire(d):
        if d[0] == "cercle":
            _, cx, cy, r = d
            e = BRepBuilderAPI_MakeEdge(gp_Circ(gp_Ax2(gp_Pnt(cx, cy, 0), gp_Dir(0, 0, 1)), r)).Edge()
            return BRepBuilderAPI_MakeWire(e).Wire()
        _, x0, y0, x1, y1 = d
        return BRepBuilderAPI_MakePolygon(gp_Pnt(x0, y0, 0), gp_Pnt(x1, y0, 0), gp_Pnt(x1, y1, 0),
                                          gp_Pnt(x0, y1, 0), True).Wire()

    mf = BRepBuilderAPI_MakeFace(wire(outer))
    w_ = getattr(TopoDS, "Wire_s", None) or TopoDS.Wire
    mf.Add(w_(wire(inner).Reversed()))
    return mf.Face()


def _ring_poly(d):
    if d[0] == "cercle":
        _, cx, cy, r = d
        t = np.linspace(0, 2 * np.pi, 721)
        return np.c_[cx + r * np.cos(t), cy + r * np.sin(t), np.zeros_like(t)]
    _, x0, y0, x1, y1 = d
    return np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0], [x0, y0, 0]], float)


def test_band_cuts_rounded_band_cut_in_two():
    """Bande fermée entre deux lignes arrondies (anneau de 15 mm) : coupée en deux, chaque coupe
    au plus court d'une ligne à l'autre (radiale)."""
    pytest.importorskip("OCP")
    from stepmesher.occ.imprint import _band_cuts
    out, inn = ("cercle", 0, 0, 50.0), ("cercle", 0, 0, 35.0)
    cuts, n, msgs = _band_cuts(_ring(out, inn), [_ring_poly(out), _ring_poly(inn)], tol=0.05)
    assert n == 1 and len(cuts) == 2, msgs
    for _, P, _ in cuts:
        a, b = P[0], P[-1]
        assert abs(np.linalg.norm(a[:2]) - 50.0) < 1e-3 and abs(np.linalg.norm(b[:2]) - 35.0) < 1e-3
        assert abs(np.linalg.norm(b - a) - 15.0) < 1e-3
    # une seule des deux lignes choisie : la face n'est pas une bande entre lignes
    cuts, n, _ = _band_cuts(_ring(out, inn), [_ring_poly(out)], tol=0.05)
    assert n == 0 and not cuts


def test_band_cuts_sharp_cornered_band_left_free():
    """Cadre à coins vifs entre deux lignes : laissé au maillage libre (rangées et onglets déjà
    réguliers ; coupé, il devient irrégulier)."""
    pytest.importorskip("OCP")
    from stepmesher.occ.imprint import _band_cuts
    out, inn = ("rect", 0, 0, 100, 60), ("rect", 20, 15, 80, 45)
    cuts, n, msgs = _band_cuts(_ring(out, inn), [_ring_poly(out), _ring_poly(inn)], tol=0.05)
    assert n == 0 and not cuts
    assert any("coins vifs" in m for m in msgs), msgs


def test_band_cuts_variable_width_band_left_free():
    """Anneau de largeur 5 à 35 mm (trou décentré) : pas de rangées régulières possibles, laissé
    en maillage libre avec un message."""
    pytest.importorskip("OCP")
    from stepmesher.occ.imprint import _band_cuts
    out, inn = ("cercle", 0, 0, 50.0), ("cercle", 15, 0, 30.0)
    cuts, n, msgs = _band_cuts(_ring(out, inn), [_ring_poly(out), _ring_poly(inn)], tol=0.05)
    assert n == 0 and not cuts
    assert any("largeur trop variable" in m for m in msgs), msgs


# ----------------------------------------------------------------------------- ligne de commande

def test_pick_without_file_asks_for_the_step(tmp_path, monkeypatch, capsys):
    """`stepmesher pick` sans fichier ne s'arrête plus sur une erreur d'argument : la pièce est
    choisie (ici dans la liste du terminal, sans fenêtre)."""
    from stepmesher import cli
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "piece_1.stp").write_text("x")
    (tmp_path / "piece_2.STEP").write_text("x")
    (tmp_path / "notes.txt").write_text("x")
    monkeypatch.setattr("builtins.input", lambda *_: "2")
    got = cli._choose_step(tmp_path, gui=False)
    out = capsys.readouterr().out
    assert "piece_1.stp" in out and "piece_2.STEP" in out and "notes" not in out
    assert got == tmp_path / "piece_2.STEP"
    monkeypatch.setattr("builtins.input", lambda *_: "")
    assert cli._choose_step(tmp_path, gui=False) is None          # Entrée : annuler
    # sans fichier : plus d'erreur d'argument, la pièce choisie est ouverte (ici : annulé)
    monkeypatch.setattr(cli, "_choose_step", lambda start=None, gui=True: None)
    assert cli.main(["pick"]) == 1
    assert "aucune pièce choisie" in capsys.readouterr().err


# ----------------------------------------------------------------------------- interface à boutons (Qt)

def test_pick_gui_buttons_and_mesh(plate, tmp_path):
    """Fenêtre Qt : boutons Garder / Supprimer / Ligne entière / Annuler / Tout effacer, clic réel
    à la souris, puis « Mailler » et affichage du maillage. Sous-processus (rendu VTK)."""
    pytest.importorskip("vtkmodules")
    pytest.importorskip("PySide6")
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        pytest.skip("pas d'affichage (lancer sous xvfb-run)")
    import shutil
    step = tmp_path / plate.name
    shutil.copy(plate, step)
    script = textwrap.dedent(f"""
        import json, sys, time
        from pathlib import Path
        import numpy as np
        from PySide6.QtWidgets import QApplication, QPushButton
        from PySide6.QtCore import Qt, QPoint
        from PySide6.QtTest import QTest
        from stepmesher.pick.scene import build_scene
        from stepmesher.pick.gui import build_window

        if __name__ == "__main__":
            step = Path({str(step)!r})
            app = QApplication(sys.argv)
            sc = build_scene(step)
            w = build_window(step, sc)
            w.resize(1200, 800)
            w.show()
            def pump(t):
                t0 = time.time()
                while time.time() - t0 < t:
                    app.processEvents(); time.sleep(0.02)
            pump(0.5)
            w.activateWindow(); QTest.qWaitForWindowActive(w)
            w.render(); pump(0.3)
            p = w.pick
            btn = {{b.text(): b for b in w.findChildren(QPushButton)}}
            line = sorted(c for c, X in sc.curves.items() if np.allclose(X[:, 0], 97.3) and np.allclose(X[:, 2], 2.0))
            out = {{}}
            def click_curve(c):
                X = sc.curves[c]
                d = p._to_display(X[len(X) // 2][None])[0]
                r = w.vtkw.devicePixelRatioF()
                pos = QPoint(int(d[0] / r), int((p.win.GetSize()[1] - d[1]) / r))
                QTest.mouseMove(w.vtkw, pos); pump(0.1)
                QTest.mouseClick(w.vtkw, Qt.LeftButton, Qt.NoModifier, pos); pump(0.2)
            click_curve(line[0])
            out["keep"] = {{int(k): v[0] for k, v in p.state.items()}}
            QTest.mouseClick(btn["Supprimer"], Qt.LeftButton); pump(0.1)
            out["mode"] = p.mode
            QTest.mouseClick(btn["Tout effacer"], Qt.LeftButton); pump(0.1)
            out["cleared"] = len(p.state)
            QTest.mouseClick(btn["Annuler"], Qt.LeftButton); pump(0.1)
            out["undo"] = len(p.state)
            QTest.mouseClick(btn["Garder"], Qt.LeftButton); pump(0.1)
            QTest.mouseClick(btn["Ligne entière"], Qt.LeftButton); pump(0.1)
            QTest.mouseClick(btn["Tout effacer"], Qt.LeftButton); pump(0.1)
            click_curve(line[0])
            out["chain"] = sorted(int(k) for k, v in p.state.items() if v[0] == "keep")
            out["line"] = line
            w.start_mesh()
            t0 = time.time()
            while w.proc is not None and time.time() - t0 < 600:
                pump(0.2)
            out["result"] = w.l_mesh.text()
            out["display"] = p.display
            out["mesh_enabled"] = btn["Maillage"].isEnabled()
            out["cells"] = int(p.mesh_actor.GetMapper().GetInput().GetNumberOfCells()) if p.mesh_actor else 0
            QTest.mouseClick(btn["Géométrie"], Qt.LeftButton); pump(0.1)
            out["display2"] = p.display
            w.close(); pump(0.2)
            print(json.dumps(out))
    """)
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=900, cwd=tmp_path)
    if r.returncode != 0:
        if "could not connect to display" in r.stderr or "xcb" in r.stderr and "plugin" in r.stderr:
            pytest.skip("Qt ne peut pas ouvrir de fenêtre ici")
        raise AssertionError(f"code {r.returncode}\n{r.stderr[-2000:]}")      # plantage = échec
    d = json.loads(r.stdout.strip().splitlines()[-1])
    assert list(d["keep"].values()) == ["keep"]
    assert d["mode"] == "remove" and d["cleared"] == 0 and d["undo"] == 1
    assert d["chain"] == d["line"]                                   # Ligne entière : les 2 arêtes
    assert d["result"].startswith("Statut : OK"), d["result"]
    assert d["display"] == "mesh" and d["mesh_enabled"] and d["cells"] > 50
    assert d["display2"] == "geometry"
    assert sidecar_path(step).exists()                               # sélection enregistrée avant maillage
    assert (tmp_path / f"{step.stem}_maillage" / f"{step.stem}.inp").exists()
