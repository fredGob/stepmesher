"""Interface web locale de `stepmesher pick` : serveur Flask sur 127.0.0.1, page dans le
navigateur (vtk.js), même présentation que les applications de fe_solver.

    stepmesher pick piece.stp          # ouvre le navigateur sur http://127.0.0.1:8770/

Déroulé : Pièce -> Arêtes (à garder / à supprimer) -> Faces régulières -> Maillage -> Résultat.
La sélection est enregistrée à chaque changement dans <pièce>.keep.json (à côté du STEP), lue
ensuite par `stepmesher mesh`. « Mailler » lance `python -m stepmesher.cli mesh` dans un
processus séparé (journal en direct, arrêt possible) ; le maillage obtenu (.vtu) est affiché.

Rien ne sort de la machine : le serveur n'écoute que 127.0.0.1. vtk.js (bibliothèque
d'affichage) est pris dans fe_solver s'il est à côté, sinon téléchargé une fois.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

from ..edgesel import (EdgeRecord, EdgeSelection, FaceRecord, face_samples, file_sha1, match_curves,
                       match_faces, sidecar_path)

log = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
VENDOR = HERE / "vendor"
VTKJS_URL = "https://cdn.jsdelivr.net/npm/vtk.js@37.3.0/vtk.js"     # même version que fe_solver
DEFAULT_PORT = 8770
STEP_EXT = {".stp", ".step", ".STP", ".STEP"}

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# bavardage du traducteur STEP d'OpenCASCADE (bannières en étoiles) : pas dans le journal
NOISE = re.compile(r"^\s*(\*+|\*\*.*\*\*|.*Statistics on Transfer.*|.*Transfer Mode.*|.*Transferring Shape.*|"
                   r".*WorkSession.*|.*Step File Name.*)\s*$")


# --------------------------------------------------------------------------- outils
def b64(a, dtype) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode("ascii")


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def free_port(start: int = DEFAULT_PORT, tries: int = 20) -> int:
    """Premier port libre à partir de `start` (une ancienne fenêtre peut tourner encore : sous
    Windows, un second serveur s'attacherait au même port sans erreur)."""
    for p in range(start, start + tries):
        if not port_in_use(p):
            return p
    raise RuntimeError(f"aucun port libre entre {start} et {start + tries - 1}")


def mesh_output_dir(step: Path) -> Path:
    """Dossier du maillage lancé depuis l'interface : à côté du STEP."""
    return step.parent / f"{step.stem}_maillage"


def kill_tree(pid: int) -> None:
    """Arrête un processus et tous ses descendants (les essais de maillage tournent dans des
    sous-processus : tuer le seul parent les laisserait finir)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
        return
    children: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(d.name))
    order, todo = [], [pid]
    while todo:
        p = todo.pop()
        order.append(p)
        todo += children.get(p, [])
    for p in reversed(order):
        try:
            os.kill(p, signal.SIGKILL)
        except OSError:
            pass


def find_vtkjs() -> Path | None:
    """vtk.js déjà présent : variable STEPMESHER_VTKJS, copie livrée avec stepmesher
    (web/vendor/vtk.js), sinon un fe_solver voisin (dossier fe_solver* à côté du dépôt, du
    dossier courant ou du venv, ou dans le dossier personnel)."""
    cands = []
    if os.environ.get("STEPMESHER_VTKJS"):
        cands.append(Path(os.environ["STEPMESHER_VTKJS"]))
    cands.append(VENDOR / "vtk.js")
    roots = []
    repo = HERE.parents[2] if len(HERE.parents) > 2 else None
    for r in (repo.parent if repo else None, Path.cwd(), *list(Path.cwd().parents)[:3],
              Path(sys.prefix).parent, Path.home(), Path.home() / "WORK"):
        if r is not None and r not in roots:
            roots.append(r)
    for r in roots:
        try:
            for d in sorted(r.glob("fe_solver*")):
                cands.append(d / "viewer" / "vendor" / "vtk.js")
                cands.append(d / "topopt" / "gui" / "static" / "vendor" / "vtk.js")
        except OSError:
            continue
    for c in cands:
        try:
            if c.is_file() and c.stat().st_size > 1_000_000:
                return c
        except OSError:
            continue
    return None


def ensure_vtkjs() -> Path | None:
    """Copie locale de vtk.js ; à défaut, un téléchargement est tenté. En échec (réseau
    d'entreprise : Python ne passe pas le proxy), None : la page le demande alors directement
    au navigateur, qui, lui, connaît le proxy (`/vendor/vtk.js` redirige vers le CDN)."""
    p = find_vtkjs()
    if p is not None:
        return p
    dst = VENDOR / "vtk.js"
    print("vtk.js absent : téléchargement (2,5 Mo, une seule fois) ...", flush=True)
    try:
        VENDOR.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(VTKJS_URL, timeout=30) as r:
            data = r.read()
        if len(data) < 1_000_000:
            raise OSError(f"fichier reçu trop petit ({len(data)} octets)")
        tmp = dst.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(dst)
        return dst
    except Exception as e:                       # URLError, SSL, proxy, droits d'écriture...
        print(f"  téléchargement impossible ({type(e).__name__}: {e})\n"
              f"  -> la page chargera vtk.js par le navigateur ({VTKJS_URL}).\n"
              f"  Pour travailler hors ligne : enregistrer ce fichier sous {dst}\n"
              f"  (ou indiquer son chemin dans la variable STEPMESHER_VTKJS).", flush=True)
        return None


_BROWSE = r"""
import sys, tkinter as tk
from tkinter import filedialog
root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
p = filedialog.askopenfilename(title="stepmesher : pièce STEP à ouvrir", initialdir=sys.argv[1],
                               filetypes=[("STEP", "*.stp *.step *.STP *.STEP"), ("Tous les fichiers", "*")])
root.destroy(); print(p or "")
"""


def browse_step(start: Path) -> str | None:
    """Fenêtre de choix de fichier de la machine (le serveur tourne sur le poste de
    l'utilisateur) ; dans un processus à part : tkinter n'aime pas les fils d'exécution."""
    try:
        r = subprocess.run([sys.executable, "-c", _BROWSE, str(start)], capture_output=True, text=True,
                           timeout=600)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    return r.stdout.strip()


# --------------------------------------------------------------------------- pièce et sélection
def principal_axes(P: np.ndarray) -> np.ndarray:
    """Axes principaux (plus grande -> plus petite dimension) ; le dernier (normale d'une
    plaque) orienté vers +Z ou l'axe global dominant."""
    P = np.asarray(P, float)
    if len(P) < 3:
        return np.eye(3)
    _, _, vt = np.linalg.svd(P - P.mean(0), full_matrices=False)
    n = vt[2]
    k = 2 if abs(n[2]) > 0.3 else int(np.argmax(np.abs(n)))
    if n[k] < 0:
        vt = vt.copy()
        vt[2] = -n
    return vt


class Session:
    """Pièce ouverte, sélection, maillage en cours. Un seul utilisateur (serveur local)."""

    def __init__(self, step: Path | None, keep_path: Path | None = None, config: str | None = None,
                 size: float | None = None):
        self.config = str(Path(config).resolve()) if config else None
        self.size = size
        self.keep_override = Path(keep_path).resolve() if keep_path else None
        self.lock = threading.RLock()
        self.step: Path | None = None
        self.scene = None
        self.payload: dict | None = None
        self.selection: dict = dict(edges=[], faces=[], source=None, message="")   # sélection courante (numéros de la scène)
        self.version = 0
        self.loading = False
        self.error: str | None = None
        self.job: MeshJob | None = None
        if step is not None:
            self.open(step)

    # ---- ouverture
    @property
    def keep_path(self) -> Path | None:
        if self.step is None:
            return None
        return self.keep_override if self.keep_override else sidecar_path(self.step)

    def open(self, step: Path, wait: bool = False):
        # chemin ABSOLU : le maillage est lancé depuis le dossier de la pièce (cwd), un chemin
        # relatif (`stepmesher pick cas_test\\piece.stp`) y serait cherché deux fois
        step = Path(str(step).strip().strip('"')).expanduser().resolve()
        with self.lock:
            if self.loading:
                raise RuntimeError("une pièce est déjà en cours de lecture")
            if self.job is not None and self.job.running:
                raise RuntimeError("un maillage est en cours : l'arrêter d'abord")
            if self.step is not None and step.resolve() != self.step.resolve():
                self.keep_override = None
            self.step, self.scene, self.payload, self.error = step, None, None, None
            self.loading = True
            self.job = None
        th = threading.Thread(target=self._load, args=(step,), daemon=True)
        th.start()
        if wait:
            th.join()

    def _load(self, step: Path):
        try:
            from ..config import load_config
            from ..pick.scene import build_scene
            cfg = load_config(self.config)
            t0 = time.time()
            print(f"lecture de {step.name} ...", flush=True)
            scene = build_scene(step, size=self.size, target_unit=cfg["general"]["occ_target_unit"])
            payload = self._payload(step, scene)
            print(f"{scene.n_faces} faces, {len(scene.curves)} arêtes ({time.time() - t0:.1f} s)", flush=True)
            with self.lock:
                if self.step == step:
                    self.scene, self.payload = scene, payload
                    self.selection = payload["selection"]
                    self.version += 1
        except Exception as e:  # noqa: BLE001 - affiché dans la page
            log.exception("lecture de %s", step)
            with self.lock:
                self.error = f"lecture impossible : {type(e).__name__}: {e}"
        finally:
            with self.lock:
                self.loading = False

    def _payload(self, step: Path, sc) -> dict:
        tags = sorted(sc.curves)
        off = np.zeros(len(tags) + 1, np.int64)
        for i, c in enumerate(tags):
            off[i + 1] = off[i] + len(sc.curves[c])
        pts = np.vstack([sc.curves[c] for c in tags]) if tags else np.zeros((0, 3))
        sel = self._read_selection(step, sc)
        out_dir = mesh_output_dir(step)
        return dict(
            step=step.name, path=str(step), folder=str(step.parent), keep_file=str(self.keep_path),
            out_dir=str(out_dir), n_faces=int(sc.n_faces), n_curves=len(tags), diag=float(sc.diag),
            seconds=round(float(sc.seconds), 1), failed_faces=[int(f) for f in sc.failed_faces],
            n_tri=int(len(sc.T)),
            pts=b64(sc.P, np.float32), tri=b64(sc.T, np.uint32), triFace=b64(sc.tri_face, np.int32),
            curveTags=b64(tags, np.int32), curveOff=b64(off, np.uint32), curvePts=b64(pts, np.float32),
            curveLen=[round(float(sc.curve_len[c]), 3) for c in tags],
            curveFaces=[[int(f) for f in sc.curve_faces.get(c, [])] for c in tags],
            axes=principal_axes(sc.P).round(6).tolist(),
            selection=sel, has_result=(out_dir / f"{step.stem}.json").exists())

    def _read_selection(self, step: Path, sc) -> dict:
        """Sélection existante relue par la géométrie (le STEP a pu être renuméroté)."""
        p = self.keep_override if self.keep_override else sidecar_path(step)
        out = dict(edges=[], faces=[], source=None, message="")
        if not p.exists():
            return out
        try:
            sel = EdgeSelection.load(p)
        except Exception as e:  # noqa: BLE001
            out["message"] = f"sélection illisible ({type(e).__name__}) : ignorée"
            return out
        tol = max(0.02, 1e-6 * sc.diag)
        found = lost = 0
        for r in sel.records:
            m = match_curves(r.array(), sc.curves, tol)
            if not m["tags"]:
                lost += 1
                continue
            found += 1
            for c in m["tags"]:
                out["edges"].append(dict(c=int(c), action=r.action, chain=int(r.chain)))
        f_found = f_lost = 0
        ftol = max(0.05, 2e-5 * sc.diag)
        for r in sel.faces:
            m = match_faces(r.array(), sc.P, sc.T, sc.tri_face, ftol)
            if not m["faces"]:
                f_lost += 1
                continue
            if r.action == "source":
                out["source"] = int(max(m["faces"], key=m["faces"].get))
                continue
            f_found += 1
            out["faces"] += [int(f) for f in m["faces"]]
        out["faces"] = sorted(set(out["faces"]))
        msg = f"sélection relue : {found} arête(s), {f_found} face(s)"
        if out["source"] is not None:
            msg += ", face source"
        if lost or f_lost:
            msg += f" ; introuvables : {lost} arête(s), {f_lost} face(s)"
        out["message"] = msg
        return out

    # ---- sélection
    def save_selection(self, edges: list, faces: list, source: int | None = None) -> dict:
        with self.lock:
            sc, step = self.scene, self.step
        if sc is None:
            raise RuntimeError("aucune pièce chargée")
        recs = []
        for e in edges:
            c = int(e["c"])
            if c not in sc.curves:
                continue
            act = "remove" if e.get("action") == "remove" else "keep"
            recs.append(EdgeRecord(action=act, points=np.round(sc.curves[c], 5).tolist(),
                                   length=round(float(sc.curve_len[c]), 5), chain=int(e.get("chain", -1)), tag=c))
        frecs = []
        todo = [("regular", f) for f in sorted({int(f) for f in faces})]
        if source is not None:
            todo.append(("source", int(source)))
        Pf = np.asarray(sc.P, float)
        for act, f in todo:
            T = sc.T[sc.tri_face == f]
            if not len(T):
                continue
            a = np.cross(Pf[T[:, 1]] - Pf[T[:, 0]], Pf[T[:, 2]] - Pf[T[:, 0]])
            frecs.append(FaceRecord(action=act, points=np.round(face_samples(sc.P, T), 5).tolist(),
                                    area=round(float(0.5 * np.linalg.norm(a, axis=1).sum()), 3), tag=f))
        src = [r.tag for r in frecs if r.action == "source"]
        sha = ""
        try:
            sha = file_sha1(step)
        except OSError:
            pass
        sel = EdgeSelection(step=step.name, step_sha1=sha, records=recs, faces=frecs)
        with self.lock:
            self.selection = dict(edges=[dict(c=r.tag, action=r.action, chain=r.chain) for r in recs],
                                  faces=[r.tag for r in frecs if r.action == "regular"],
                                  source=src[0] if src else None, message="")
        p = self.keep_path
        if not recs and not frecs:
            if p.exists():
                p.unlink()
            return dict(saved=str(p), removed=True, n_keep=0, n_remove=0, n_faces=0, source=None)
        sel.save(p)
        return dict(saved=str(p), removed=False, n_keep=len(sel.by_action("keep")),
                    n_remove=len(sel.by_action("remove")), n_faces=len(sel.faces_by_action("regular")),
                    source=src[0] if src else None)

    def chain(self, c: int) -> list[int]:
        from ..pick.scene import tangent_chain
        with self.lock:
            sc = self.scene
        if sc is None or c not in sc.curves:
            return []
        return [int(x) for x in tangent_chain(sc, c)]

    # ---- maillage
    def start_mesh(self, elements: str) -> dict:
        with self.lock:
            if self.step is None or self.scene is None:
                raise RuntimeError("aucune pièce chargée")
            if self.job is not None and self.job.running:
                raise RuntimeError("un maillage est déjà en cours")
            if self.keep_override and self.keep_override != sidecar_path(self.step):
                log.warning("le maillage ne lit que %s (à côté du STEP)", sidecar_path(self.step).name)
            self.job = MeshJob(self.step, mesh_output_dir(self.step), elements, self.config)
            return self.job.status(0)

    def state(self) -> dict:
        with self.lock:
            return dict(step=self.step.name if self.step else None, path=str(self.step) if self.step else None,
                        loading=self.loading, error=self.error, ready=self.payload is not None,
                        version=self.version, mesh=self.job.status(None) if self.job else None)


class MeshJob:
    """`stepmesher mesh` dans un processus séparé, sortie lue au fil de l'eau."""

    def __init__(self, step: Path, out_dir: Path, elements: str, config: str | None):
        step, out_dir = Path(step).resolve(), Path(out_dir).resolve()   # lancé avec cwd = dossier de la pièce
        config = str(Path(config).resolve()) if config else None
        self.step, self.out_dir = step, out_dir
        self.elements = elements if elements in ("auto", "sc8r", "tet") else "sc8r"
        self.lines: list[str] = []
        self.t0 = time.time()
        self.t_end: float | None = None
        self.code: int | None = None
        self.stopped = False
        args = [sys.executable, "-m", "stepmesher.cli", "mesh", str(step), "-o", str(out_dir), "-v",
                "--elements", self.elements]
        if config:
            args += ["--config", str(config)]
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        # ancien résultat : retiré pour ne pas l'afficher comme le nouveau
        for suf in (".json", ".vtu", ".FAILED.vtu", ".tet.FAILED.vtu"):
            q = out_dir / f"{step.stem}{suf}"
            try:
                q.unlink()
            except OSError:
                pass
        self.args = args
        self.lines.append(f"--- maillage de {step.name} ({self.elements.upper()}) -> {out_dir}")
        self.proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                     cwd=str(step.parent))
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        f = self.proc.stdout
        buf = b""
        while True:
            chunk = f.read1(65536) if hasattr(f, "read1") else f.read(4096)
            if not chunk:
                break
            buf += chunk
            *done, buf = buf.replace(b"\r\n", b"\n").split(b"\n")
            for ln in done:
                self._add(ln)
        if buf.strip():
            self._add(buf)
        self.code = self.proc.wait()
        self.t_end = time.time()
        dt = self.t_end - self.t0
        self.lines.append(f"--- {'arrêté' if self.stopped else 'terminé'} en {dt:.0f} s")

    def _add(self, raw: bytes):
        ln = ANSI.sub("", raw.decode("utf-8", "replace")).rstrip()
        if ln and not NOISE.match(ln):
            self.lines.append(ln)

    @property
    def running(self) -> bool:
        return self.t_end is None

    def stop(self):
        if self.running:
            self.stopped = True
            self.lines.append("--- arrêt demandé")
            kill_tree(self.proc.pid)

    def status(self, since: int | None) -> dict:
        n = len(self.lines)
        d = dict(running=self.running, code=self.code, stopped=self.stopped, elements=self.elements,
                 elapsed=round((self.t_end or time.time()) - self.t0, 1), n_lines=n, out_dir=str(self.out_dir))
        if since is not None:
            d["lines"] = self.lines[max(0, int(since)):n]
            d["since"] = max(0, int(since))
        return d


# --------------------------------------------------------------------------- résultat
def mesh_surface(vtu: Path) -> dict:
    """Peau du maillage (.vtu) pour l'affichage : triangles (quads coupés en deux), arêtes des
    éléments, éléments hors cibles (quality_warn > 0) marqués."""
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
    rd = vtkXMLUnstructuredGridReader()
    rd.SetFileName(str(vtu))
    rd.Update()
    ug = rd.GetOutput()
    n_cells = int(ug.GetNumberOfCells())
    sf = vtkDataSetSurfaceFilter()
    sf.SetNonlinearSubdivisionLevel(0)            # C3D10 : faces linéaires (coins)
    sf.PassThroughCellIdsOn()
    sf.SetInputData(ug)
    sf.Update()
    s = sf.GetOutput()
    P = vtk_to_numpy(s.GetPoints().GetData()).astype(np.float32) if s.GetNumberOfPoints() else np.zeros((0, 3))
    polys = s.GetPolys()
    conn = vtk_to_numpy(polys.GetConnectivityArray()).astype(np.int64)
    offs = vtk_to_numpy(polys.GetOffsetsArray()).astype(np.int64)
    orig = s.GetCellData().GetArray("vtkOriginalCellIds")
    orig = vtk_to_numpy(orig).astype(np.int64) if orig is not None else np.arange(len(offs) - 1)
    wa = ug.GetCellData().GetArray("quality_warn")
    warn_cell = (vtk_to_numpy(wa) > 0) if wa is not None else np.zeros(n_cells, bool)
    tris, tri_warn, edges = [], [], []
    for k in range(3, 9):
        sel = np.nonzero(np.diff(offs) == k)[0]
        if not len(sel):
            continue
        V = conn[offs[sel][:, None] + np.arange(k)[None, :]]
        if k > 4:                                   # faces quadratiques éventuelles : coins seulement
            V = V[:, : (3 if k == 6 else 4)]
        n = V.shape[1]
        for j in range(1, n - 1):
            tris.append(V[:, [0, j, j + 1]])
            tri_warn.append(warn_cell[orig[sel]])
        for j in range(n):
            edges.append(V[:, [j, (j + 1) % n]])
    T = np.vstack(tris) if tris else np.zeros((0, 3), np.int64)
    W = np.concatenate(tri_warn) if tri_warn else np.zeros(0, bool)
    E = np.unique(np.sort(np.vstack(edges), axis=1), axis=0) if edges else np.zeros((0, 2), np.int64)
    return dict(n_cells=n_cells, n_warn=int(warn_cell.sum()), pts=b64(P, np.float32), tri=b64(T, np.uint32),
                triWarn=b64(W, np.uint8), edges=b64(E, np.uint32), n_tri=int(len(T)))


def read_result(step: Path, with_mesh: bool = True) -> dict | None:
    out_dir = mesh_output_dir(step)
    rp = out_dir / f"{step.stem}.json"
    if not rp.exists():
        return None
    try:
        rep = json.loads(rp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    m = rep.get("metrics") or {}
    out = Path(rep["output"]) if rep.get("output") else None
    vtu = out.with_suffix(".vtu") if out is not None else None
    ur = rep.get("user_regular") or {}
    res = dict(
        status=rep.get("status"), reasons=rep.get("reasons") or [], recipe=rep.get("recipe_label"),
        element_type=m.get("element_type") or ("SC8R" if m else None), n_elements=m.get("n_elements"),
        sj_min=(m.get("scaled_jacobian") or {}).get("min"),
        tet_q_min=(m.get("shape_quality") or {}).get("min"),
        soft_pct=(m.get("soft_violations") or {}).get("pct"),
        small_pct=(m.get("regularity") or {}).get("small_pct"),
        irregular_faces=(m.get("topology") or {}).get("n_faces"),
        family=(rep.get("analysis") or {}).get("family"), kind=(rep.get("analysis") or {}).get("kind"),
        reference=(rep.get("analysis") or {}).get("reference_reason"),
        time_s=round(float((rep.get("timings") or {}).get("total", 0.0)), 1),
        user_regular=dict(asked=len(ur.get("asked", [])), structured=len(ur.get("structured", [])),
                          refused=ur.get("refused") or {}),
        edges=rep.get("edges") or {}, tet_direct_failed=bool(rep.get("tet_direct_failed")),
        out_dir=str(out_dir), files=[])
    for q in sorted(out_dir.glob(f"{step.stem}*")):
        if q.is_file() and q.suffix in (".inp", ".vtu", ".json", ".log", ".csv"):
            res["files"].append(dict(name=q.name, size=q.stat().st_size, path=str(q)))
    if with_mesh and vtu is not None and vtu.exists():
        try:
            res["mesh"] = mesh_surface(vtu)
        except Exception as e:  # noqa: BLE001
            res["mesh_error"] = f"{type(e).__name__}: {e}"
    return res


# --------------------------------------------------------------------------- application
def create_app(session: Session, vtkjs: Path | None):
    from flask import Flask, jsonify, redirect, request, send_file, send_from_directory

    app = Flask(__name__, static_folder=None)

    def err(msg, code=400):
        return jsonify(error=str(msg)), code

    @app.get("/")
    def index():
        return send_from_directory(STATIC, "index.html", max_age=0)

    @app.get("/static/<path:name>")
    def static_files(name):
        return send_from_directory(STATIC, name, max_age=0)

    @app.get("/vendor/vtk.js")
    def vendor():
        if vtkjs is None or not Path(vtkjs).exists():
            return redirect(VTKJS_URL, 302)          # le navigateur passe par le proxy du poste
        return send_file(vtkjs, mimetype="text/javascript", max_age=3600)

    @app.get("/api/state")
    def state():
        return jsonify(session.state())

    @app.get("/api/scene")
    def scene():
        with session.lock:
            p = session.payload
            sel = session.selection
        if p is None:
            return err("pièce pas encore lue", 409)
        # sélection courante (la page a pu être rechargée après des changements)
        return jsonify(dict(p, selection=dict(sel, message=sel.get("message") or p["selection"].get("message", ""))))

    @app.get("/api/chain")
    def chain():
        try:
            c = int(request.args.get("c", ""))
        except ValueError:
            return err("courbe ?")
        return jsonify(curves=session.chain(c))

    @app.post("/api/selection")
    def selection():
        d = request.get_json(force=True, silent=True) or {}
        try:
            return jsonify(session.save_selection(d.get("edges", []), d.get("faces", []), d.get("source")))
        except Exception as e:  # noqa: BLE001
            return err(e)

    @app.post("/api/open")
    def open_step():
        d = request.get_json(force=True, silent=True) or {}
        path = str(d.get("path") or "").strip().strip('"')
        if d.get("browse"):
            start = session.step.parent if session.step else Path.cwd()
            path = browse_step(start)
            if path is None:
                return err("fenêtre de choix indisponible : collez le chemin du fichier")
            if not path:
                return jsonify(cancelled=True)
        if not path:
            return err("chemin vide")
        p = Path(path).expanduser()
        if not p.is_file():
            return err(f"fichier introuvable : {p}")
        if p.suffix not in STEP_EXT:
            return err("ce n'est pas un fichier STEP (.stp / .step)")
        try:
            session.open(p)
        except RuntimeError as e:
            return err(e, 409)
        return jsonify(session.state())

    @app.post("/api/mesh")
    def mesh():
        d = request.get_json(force=True, silent=True) or {}
        try:
            return jsonify(session.start_mesh(str(d.get("elements", "sc8r")).lower()))
        except RuntimeError as e:
            return err(e, 409)

    @app.get("/api/mesh/status")
    def mesh_status():
        job = session.job
        if job is None:
            return jsonify(none=True)
        return jsonify(job.status(int(request.args.get("since", 0) or 0)))

    @app.post("/api/mesh/stop")
    def mesh_stop():
        if session.job is not None:
            session.job.stop()
        return jsonify(ok=True)

    @app.get("/api/result")
    def result():
        if session.step is None:
            return err("aucune pièce", 404)
        r = read_result(session.step, with_mesh=request.args.get("mesh", "1") != "0")
        if r is None:
            return jsonify(none=True)
        return jsonify(r)

    @app.post("/api/reveal")
    def reveal():
        """Ouvre le dossier du maillage dans l'explorateur de fichiers."""
        if session.step is None:
            return err("aucune pièce", 404)
        d = mesh_output_dir(session.step)
        if not d.exists():
            return err("pas encore de dossier de maillage", 404)
        try:
            if os.name == "nt":
                os.startfile(str(d))  # noqa: S606 - dossier local de l'utilisateur
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(d)])
            else:
                subprocess.Popen(["xdg-open", str(d)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:
            return err(e)
        return jsonify(ok=True, path=str(d))

    return app


def serve(step: Path | None, keep_path: Path | None = None, config: str | None = None, port: int | None = None,
          open_browser: bool = True, size: float | None = None) -> int:
    """Lance le serveur (bloquant, Ctrl+C pour arrêter)."""
    vtkjs = ensure_vtkjs()
    port = free_port(port or DEFAULT_PORT)
    session = Session(step, keep_path=keep_path, config=config, size=size)
    app = create_app(session, vtkjs)
    url = f"http://127.0.0.1:{port}/"
    print(f"stepmesher pick : {url}  (Ctrl+C pour arrêter)", flush=True)
    if open_browser:
        import webbrowser
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    try:
        app.run(host="127.0.0.1", port=port, threaded=True, debug=False, use_reloader=False)
    finally:
        if session.job is not None:
            session.job.stop()
    return 0
