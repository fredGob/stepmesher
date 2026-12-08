"""Application `stepmesher pick` dans le navigateur (serveur Flask local) : API (sélection
enregistrée et relue, ligne entière, maillage lancé et suivi, résultat affiché) ; page pilotée
par un vrai navigateur si Playwright (Node) est disponible.
"""
from __future__ import annotations

import base64
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from stepmesher.edgesel import EdgeSelection, sidecar_path

pytest.importorskip("flask")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                       # test_regular_faces._write_plate
TRAPEZE = [(0, 0), (300, 0), (300, 200), (0, 120)]


@pytest.fixture()
def step(tmp_path):
    from test_regular_faces import _write_plate
    return _write_plate(tmp_path / "trapeze.step", TRAPEZE)


def _decode(b64, dtype):
    return np.frombuffer(base64.b64decode(b64), dtype=dtype)


def _session(step):
    from stepmesher.web.server import Session
    s = Session(step)
    t0 = time.time()
    while s.loading and time.time() - t0 < 120:
        time.sleep(0.1)
    assert s.payload is not None, s.error
    return s


def _top_face(g):
    P = _decode(g["pts"], np.float32).reshape(-1, 3)
    T = _decode(g["tri"], np.uint32).reshape(-1, 3)
    F = _decode(g["triFace"], np.int32)
    for f in np.unique(F):
        if np.allclose(P[T[F == f]][..., 2], 2.0, atol=1e-4):
            return int(f)
    raise AssertionError("face du dessus introuvable")


def test_web_api_selection_mesh_result(step):
    from stepmesher.web.server import create_app
    s = _session(step)
    c = create_app(s, None).test_client()
    assert c.get("/").status_code == 200 and b"stepmesher" in c.get("/").data
    assert c.get("/static/app.js").status_code == 200
    st = c.get("/api/state").get_json()
    assert st["ready"] and st["step"] == step.name
    g = c.get("/api/scene").get_json()
    tags = _decode(g["curveTags"], np.int32)
    off = _decode(g["curveOff"], np.uint32)
    assert len(off) == len(tags) + 1 and g["n_tri"] > 0 and len(g["curveFaces"]) == len(tags)
    f_top = _top_face(g)
    cur = int(tags[0])
    # ligne entière : contient au moins la courbe de départ
    assert cur in c.get(f"/api/chain?c={cur}").get_json()["curves"]

    r = c.post("/api/selection", json=dict(edges=[dict(c=cur, action="keep", chain=-1)], faces=[f_top],
                                           source=f_top)).get_json()
    assert r["n_keep"] == 1 and r["n_faces"] == 1 and r["source"] == f_top
    sel = EdgeSelection.load(sidecar_path(step))
    assert len(sel.records) == 1 and len(sel.faces_by_action("regular")) == 1
    assert len(sel.faces_by_action("source")) == 1
    # page rechargée : sélection courante ; autre session (relance) : relue par la géométrie
    g2 = c.get("/api/scene").get_json()
    assert g2["selection"]["faces"] == [f_top] and g2["selection"]["edges"][0]["c"] == cur
    assert g2["selection"]["source"] == f_top
    s2 = _session(step)
    assert s2.payload["selection"]["faces"] == [f_top] and s2.payload["selection"]["source"] == f_top
    assert [e["c"] for e in s2.payload["selection"]["edges"]] == [cur]

    # sélection vidée : fichier supprimé ; puis faces seules et maillage
    assert c.post("/api/selection", json=dict(edges=[], faces=[])).get_json()["removed"]
    assert not sidecar_path(step).exists()
    c.post("/api/selection", json=dict(edges=[], faces=[f_top]))
    st = c.post("/api/mesh", json=dict(elements="sc8r")).get_json()
    assert st["running"]
    t0 = time.time()
    lines = []
    while time.time() - t0 < 600:
        st = c.get(f"/api/mesh/status?since={len(lines)}").get_json()
        lines += st["lines"]
        if not st["running"]:
            break
        time.sleep(0.5)
    assert not st["running"] and st["code"] == 0, "\n".join(lines[-30:])
    assert any("face(s) régulière(s)" in ln for ln in lines)
    res = c.get("/api/result").get_json()
    assert res["status"] in ("OK", "OK_APPROX"), res["reasons"]
    assert res["user_regular"]["asked"] == 1 and res["user_regular"]["structured"] == 1
    m = res["mesh"]
    assert m["n_cells"] == res["n_elements"] and m["n_tri"] > 0
    assert len(_decode(m["edges"], np.uint32)) % 2 == 0
    assert any(f["name"].endswith(".inp") for f in res["files"])
    assert res["reference"]                                          # côté source affiché


def test_web_stop_mesh(step):
    """« Arrêter » tue le maillage et ses sous-processus."""
    from stepmesher.web.server import create_app
    s = _session(step)
    c = create_app(s, None).test_client()
    c.post("/api/mesh", json=dict(elements="sc8r"))
    time.sleep(2.0)
    c.post("/api/mesh/stop")
    t0 = time.time()
    while s.job.running and time.time() - t0 < 30:
        time.sleep(0.2)
    st = c.get("/api/mesh/status?since=0").get_json()
    assert not st["running"] and st["stopped"]
    assert any("arrêt demandé" in ln for ln in st["lines"])


def _node_playwright() -> bool:
    if shutil.which("node") is None:
        return False
    r = subprocess.run(["node", "-e", "require('playwright')"], capture_output=True)
    return r.returncode == 0


def test_web_page_in_browser(step, tmp_path):
    """Vraie page (Chromium piloté) : clic sur une arête, clic sur une face, « Mailler »,
    maillage affiché, aucune erreur JavaScript."""
    if not _node_playwright():
        pytest.skip("Playwright (Node) indisponible")
    from stepmesher.web.server import create_app, find_vtkjs
    vtkjs = find_vtkjs()
    if vtkjs is None:
        pytest.skip("vtk.js absent (stepmesher pick le télécharge au premier lancement)")
    from werkzeug.serving import make_server
    s = _session(step)
    srv = make_server("127.0.0.1", 0, create_app(s, vtkjs), threaded=True)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{srv.server_port}/"
        r = subprocess.run(["node", str(HERE / "web_drive.js"), url, str(tmp_path / "page")],
                           capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        d = json.loads(r.stdout.strip().splitlines()[-1])
    finally:
        srv.shutdown()
    assert d["errors"] == [], d["errors"]
    assert d["source"] is not None and d["edges"]["keep"] == 1 and d["faces"] == 1
    assert "utilisateur" in d["result"]["reference"]
    assert d["result"]["status"] in ("OK", "OK_APPROX")
    assert d["result"]["structured"] == 1 and d["result"]["mesh_tri"] > 0
    assert d["display"] == "mesh"
    sel = EdgeSelection.load(sidecar_path(step))
    assert len(sel.faces_by_action("regular")) == 1 and len(sel.faces_by_action("source")) == 1
    assert len(sel.records) == 1


# ----------------------------------------------------------------------------- vtk.js hors ligne

def test_vtkjs_is_shipped():
    """vtk.js est livré avec stepmesher : `pick` marche sans réseau (poste d'entreprise)."""
    from stepmesher.web import server
    assert (server.VENDOR / "vtk.js").stat().st_size > 1_000_000
    assert server.find_vtkjs() is not None


def test_ensure_vtkjs_survives_blocked_network(tmp_path, monkeypatch, capsys):
    """Copie absente et téléchargement bloqué (proxy) : pas d'exception, message clair, None."""
    import urllib.error
    from stepmesher.web import server

    def blocked(*a, **k):
        raise urllib.error.URLError("proxy refusé")
    monkeypatch.setattr(server, "find_vtkjs", lambda: None)
    monkeypatch.setattr(server, "VENDOR", tmp_path / "vendor")
    monkeypatch.setattr(server.urllib.request, "urlopen", blocked)
    assert server.ensure_vtkjs() is None
    out = capsys.readouterr().out
    assert "téléchargement impossible" in out and "navigateur" in out


def test_vendor_route_redirects_to_cdn_without_local_copy():
    """Sans copie locale, /vendor/vtk.js renvoie le navigateur vers le CDN (proxy du poste)."""
    from stepmesher.web.server import VTKJS_URL, Session, create_app
    c = create_app(Session(None), None).test_client()
    r = c.get("/vendor/vtk.js")
    assert r.status_code == 302 and r.headers["Location"] == VTKJS_URL


def test_web_mesh_with_relative_path(step, monkeypatch):
    """Pièce ouverte par un chemin RELATIF (`stepmesher pick cas_test\\piece.stp`) : le maillage
    (lancé depuis le dossier de la pièce) trouve le STEP (avant : « aucun fichier STEP »)."""
    from stepmesher.web.server import create_app
    monkeypatch.chdir(step.parent.parent)
    rel = Path(step.parent.name) / step.name
    s = _session(rel)
    assert s.step.is_absolute() and s.step == step.resolve()
    c = create_app(s, None).test_client()
    assert c.post("/api/mesh", json=dict(elements="sc8r")).status_code == 200
    assert Path(s.job.args[4]).is_absolute() and Path(s.job.args[6]).is_absolute()
    t0 = time.time()
    while s.job.running and time.time() - t0 < 600:
        time.sleep(0.5)
    log = "\n".join(s.job.lines)
    assert "aucun fichier STEP" not in log and "introuvable" not in log, log[-2000:]
    assert s.job.code == 0, log[-2000:]
    assert c.get("/api/result").get_json()["status"] in ("OK", "OK_APPROX")
