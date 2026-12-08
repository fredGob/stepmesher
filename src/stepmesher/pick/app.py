"""Fenêtre VTK de sélection d'arêtes : `stepmesher pick piece.stp`.

Clic gauche (sans glisser) : arête sous le curseur ; Maj + clic : ligne entière (arêtes tangentes
enchaînées). Mode GARDER (g) ou SUPPRIMER (x). Ctrl+Z annule, Ctrl+S enregistre `piece.keep.json`
à côté du STEP ; q / Échap quitte (enregistre si la sélection a changé). Glisser = tourner la vue
(molette : zoom, clic milieu ou Maj + glisser : déplacer).
Le rendu hors écran (`snapshot`) sert aux tests et aux captures.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..edgesel import EdgeRecord, EdgeSelection, file_sha1, match_curves, sidecar_path
from .scene import Scene, tangent_chain

log = logging.getLogger(__name__)

COLORS = dict(edge=(0.12, 0.12, 0.14), keep=(0.05, 0.70, 0.20), remove=(0.90, 0.12, 0.12),
              hover=(1.0, 0.75, 0.0), face=(0.80, 0.82, 0.86), background=(0.97, 0.97, 0.98))
ACTION_LABEL = dict(keep="GARDER", remove="SUPPRIMER")
HELP = ("Clic : arête   |   Maj+clic : ligne entière   |   g : mode GARDER   |   x : mode SUPPRIMER\n"
        "Ctrl+Z : annuler   |   Ctrl+S : enregistrer   |   t : faces transparentes   |   "
        "r : recentrer   |   h : aide   |   q : quitter")


def _vtk():
    """Import paresseux de VTK (module `vtkmodules` : paquet `vtk` ou VTK fourni avec cadquery-ocp)."""
    import vtkmodules.vtkInteractionStyle  # noqa: F401
    import vtkmodules.vtkRenderingFreeType  # noqa: F401
    import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
    from vtkmodules import vtkCommonCore, vtkCommonDataModel, vtkFiltersCore, vtkIOImage, vtkRenderingCore
    from vtkmodules.util import numpy_support
    return vtkCommonCore, vtkCommonDataModel, vtkFiltersCore, vtkIOImage, vtkRenderingCore, numpy_support


class PickApp:
    def __init__(self, step: str | Path, scene: Scene, out_path: str | Path | None = None,
                 offscreen: bool = False, size=(1400, 900), win=None):
        """win : fenêtre de rendu VTK fournie par l'appelant (interface Qt) ; sinon créée ici."""
        self._ext_win = win
        self.step = Path(step)
        self.scene = scene
        self.out_path = Path(out_path) if out_path else sidecar_path(self.step)
        self.offscreen = offscreen
        self.size = size
        self.mode = "keep"
        self.state: dict[int, tuple[str, int]] = {}     # courbe -> (action, n° de ligne)
        self.undo: list[dict] = []
        self.next_chain = 0
        self.dirty = False
        self.hover: int | None = None
        self.show_help = True
        self.faces_transparent = False
        self.chain_mode = False                 # interrupteur « ligne entière » (équivaut à Maj+clic)
        self.display = "geometry"               # "geometry" (sélection) ou "mesh" (maillage calculé)
        self.mesh_actor = None
        self.on_change = None                   # rappel après un changement de sélection (interface Qt)
        self.messages: list[str] = []
        self._curve_ids = np.array(sorted(scene.curves), dtype=np.int64)
        self._build()
        if self.out_path.exists():
            self.load(self.out_path)

    # ------------------------------------------------------------------ construction VTK
    def _polylines(self, tags) -> object:
        cc, dm, _, _, _, ns = self._mods
        pts, conn, offs, ids = [], [], [0], []
        n = 0
        for c in tags:
            X = self.scene.curves[c]
            pts.append(X)
            conn.append(np.arange(n, n + len(X)))
            n += len(X)
            offs.append(n)
            ids.append(c)
        pd = dm.vtkPolyData()
        P = np.vstack(pts) if pts else np.zeros((0, 3))
        vp = cc.vtkPoints()
        vp.SetData(ns.numpy_to_vtk(np.ascontiguousarray(P), deep=True))
        pd.SetPoints(vp)
        ca = dm.vtkCellArray()
        if ids:
            ca.SetData(ns.numpy_to_vtkIdTypeArray(np.asarray(offs, np.int64), deep=True),
                       ns.numpy_to_vtkIdTypeArray(np.concatenate(conn).astype(np.int64), deep=True))
        pd.SetLines(ca)
        arr = ns.numpy_to_vtk(np.asarray(ids, np.int64), deep=True)
        arr.SetName("curve")
        pd.GetCellData().AddArray(arr)
        return pd

    def _build(self):
        self._mods = _vtk()
        cc, dm, fc, io, rc, ns = self._mods
        sc = self.scene
        # faces
        pd = dm.vtkPolyData()
        vp = cc.vtkPoints()
        vp.SetData(ns.numpy_to_vtk(np.ascontiguousarray(sc.P, float), deep=True))
        pd.SetPoints(vp)
        tris = dm.vtkCellArray()
        if len(sc.T):
            tris.SetData(ns.numpy_to_vtkIdTypeArray(np.arange(0, 3 * len(sc.T) + 1, 3, dtype=np.int64), deep=True),
                         ns.numpy_to_vtkIdTypeArray(np.ascontiguousarray(sc.T.ravel(), np.int64), deep=True))
        pd.SetPolys(tris)
        fa = ns.numpy_to_vtk(np.asarray(sc.tri_face, np.int64), deep=True)
        fa.SetName("face")
        pd.GetCellData().AddArray(fa)
        nf = fc.vtkPolyDataNormals()
        nf.SetInputData(pd)
        nf.SetFeatureAngle(30.0)
        nf.SplittingOff()
        nf.ConsistencyOn()
        nf.Update()
        self.faces_pd = pd
        fm = rc.vtkPolyDataMapper()
        fm.SetInputConnection(nf.GetOutputPort())
        fm.ScalarVisibilityOff()
        fm.SetResolveCoincidentTopologyToPolygonOffset()
        fm.SetRelativeCoincidentTopologyPolygonOffsetParameters(1.5, 1.5)
        self.faces_actor = rc.vtkActor()
        self.faces_actor.SetMapper(fm)
        prop = self.faces_actor.GetProperty()
        prop.SetColor(*COLORS["face"])
        prop.SetSpecular(0.15)
        prop.SetAmbient(0.15)
        # arêtes : un seul polydata, couleur par cellule
        self.edges_pd = self._polylines(self._curve_ids)
        self._cell_of = {int(c): i for i, c in enumerate(self._curve_ids)}
        self.edge_colors = cc.vtkUnsignedCharArray()
        self.edge_colors.SetNumberOfComponents(3)
        self.edge_colors.SetName("rgb")
        base = (np.array(COLORS["edge"]) * 255).astype(np.uint8)
        for _ in range(len(self._curve_ids)):
            self.edge_colors.InsertNextTuple3(*base)
        self.edges_pd.GetCellData().SetScalars(self.edge_colors)
        em = rc.vtkPolyDataMapper()
        em.SetInputData(self.edges_pd)
        em.SetScalarModeToUseCellData()
        self.edges_actor = rc.vtkActor()
        self.edges_actor.SetMapper(em)
        self.edges_actor.GetProperty().SetLineWidth(1.5)
        self.edges_actor.GetProperty().SetLighting(False)
        # arêtes sélectionnées (épaisses) et survol
        self.sel_mapper = rc.vtkPolyDataMapper()
        self.sel_mapper.SetScalarModeToUseCellData()
        self.sel_actor = rc.vtkActor()
        self.sel_actor.SetMapper(self.sel_mapper)
        self.sel_actor.GetProperty().SetLineWidth(5.0)
        self.sel_actor.GetProperty().SetLighting(False)
        self.sel_actor.PickableOff()
        self.hover_mapper = rc.vtkPolyDataMapper()
        self.hover_actor = rc.vtkActor()
        self.hover_actor.SetMapper(self.hover_mapper)
        self.hover_actor.GetProperty().SetColor(*COLORS["hover"])
        self.hover_actor.GetProperty().SetLineWidth(6.0)
        self.hover_actor.GetProperty().SetLighting(False)
        self.hover_actor.PickableOff()
        self.hover_actor.VisibilityOff()
        # textes
        self.status = rc.vtkTextActor()
        self.status.GetTextProperty().SetFontSize(15)
        self.status.GetTextProperty().SetColor(0.1, 0.1, 0.1)
        self.status.SetDisplayPosition(12, 10)
        self.info = rc.vtkTextActor()
        self.info.GetTextProperty().SetFontSize(15)
        self.info.GetTextProperty().SetColor(0.1, 0.1, 0.1)
        self.info.GetTextProperty().SetVerticalJustificationToTop()
        self.info.SetDisplayPosition(12, self.size[1] - 12)
        self.ren = rc.vtkRenderer()
        self.ren.SetBackground(*COLORS["background"])
        for a in (self.faces_actor, self.edges_actor, self.sel_actor, self.hover_actor):
            self.ren.AddActor(a)
        self.ren.AddActor2D(self.status)
        self.ren.AddActor2D(self.info)
        if self._ext_win is not None:
            self.win = self._ext_win
            self.win.AddRenderer(self.ren)
        else:
            self.win = rc.vtkRenderWindow()
            self.win.SetSize(*self.size)
            self.win.AddRenderer(self.ren)
            self.win.SetWindowName(f"stepmesher pick - {self.step.name}")
            if self.offscreen:
                self.win.SetOffScreenRendering(1)
        self.picker = rc.vtkCellPicker()
        self.picker.SetTolerance(0.004)
        self.picker.PickFromListOn()
        self.picker.AddPickList(self.faces_actor)
        self.picker.AddPickList(self.edges_actor)
        self.ren.ResetCamera()
        self._refresh()

    # ------------------------------------------------------------------ sélection
    def _refresh(self):
        cc, dm, fc, io, rc, ns = self._mods
        base = (np.array(COLORS["edge"]) * 255).astype(np.uint8)
        col = {a: (np.array(COLORS[a]) * 255).astype(np.uint8) for a in ("keep", "remove")}
        for c, i in self._cell_of.items():
            st = self.state.get(c)
            self.edge_colors.SetTuple3(i, *(col[st[0]] if st else base))
        self.edge_colors.Modified()
        sel = [c for c in self._curve_ids if int(c) in self.state]
        spd = self._polylines(sel)
        sc = cc.vtkUnsignedCharArray()
        sc.SetNumberOfComponents(3)
        for c in sel:
            sc.InsertNextTuple3(*col[self.state[int(c)][0]])
        spd.GetCellData().SetScalars(sc)
        self.sel_mapper.SetInputData(spd)
        if self.hover is not None and self.hover in self.scene.curves:
            self.hover_mapper.SetInputData(self._polylines([self.hover]))
            self.hover_actor.VisibilityOn()
        else:
            self.hover_actor.VisibilityOff()
        self._update_text()

    def counts(self) -> dict:
        out = {}
        for a in ("keep", "remove"):
            cs = [c for c, (act, _) in self.state.items() if act == a]
            out[a] = dict(edges=len(cs), lines=len({self.state[c][1] for c in cs if self.state[c][1] >= 0}),
                          length=float(sum(self.scene.curve_len.get(c, 0.0) for c in cs)))
        return out

    def _update_text(self):
        n = self.counts()
        mode = ACTION_LABEL[self.mode]
        s = (f"Mode : {mode}      Gardées : {n['keep']['edges']} arête(s) ({n['keep']['length']:.0f} mm)"
             f"      Supprimées : {n['remove']['edges']} arête(s)" + ("      * non enregistré" if self.dirty else ""))
        if self.show_help:
            s = HELP + "\n" + s
        self.status.SetInput(s)
        info = f"{self.step.name}   ({self.scene.n_faces} faces, {len(self.scene.curves)} arêtes)"
        if self.hover is not None and self.hover in self.scene.curves:
            c = self.hover
            st = self.state.get(c)
            info += (f"\narête {c} : L = {self.scene.curve_len[c]:.2f} mm, faces {self.scene.curve_faces.get(c, [])}"
                     + (f"  [{ACTION_LABEL[st[0]]}]" if st else ""))
        if self.messages:
            info += "\n" + self.messages[-1]
        self.info.SetInput(info)
        if self.on_change is not None:
            self.on_change()

    def _push_undo(self):
        self.undo.append(dict(self.state))
        if len(self.undo) > 200:
            self.undo.pop(0)

    def toggle(self, curves: list[int], action: str | None = None, chain: bool = False) -> None:
        """Bascule des courbes dans le mode courant : si TOUTES ont déjà cette action, elles sont
        désélectionnées ; sinon elles la prennent (une ligne entière reçoit un n° de ligne)."""
        action = action or self.mode
        curves = [int(c) for c in curves if int(c) in self.scene.curves]
        if not curves:
            return
        self._push_undo()
        if all(self.state.get(c, ("", -1))[0] == action for c in curves):
            for c in curves:
                self.state.pop(c, None)
        else:
            cid = -1
            if chain and len(curves) > 1:
                cid = self.next_chain
                self.next_chain += 1
            for c in curves:
                self.state[c] = (action, cid)
        self.dirty = True
        self._refresh()

    def undo_last(self):
        if self.undo:
            self.state = self.undo.pop()
            self.dirty = True
            self._refresh()

    def clear_all(self):
        """Toute la sélection effacée (annulable)."""
        if self.state:
            self._push_undo()
            self.state = {}
            self.dirty = True
            self._refresh()

    def selection(self) -> EdgeSelection:
        recs = []
        for c in sorted(self.state):
            act, cid = self.state[c]
            X = np.round(self.scene.curves[c], 5)
            recs.append(EdgeRecord(action=act, points=X.tolist(), length=round(self.scene.curve_len[c], 5),
                                   chain=cid, tag=int(c)))
        sha = ""
        try:
            sha = file_sha1(self.step)
        except OSError:
            pass
        return EdgeSelection(step=self.step.name, step_sha1=sha, records=recs)

    def save(self, path: str | Path | None = None) -> Path:
        p = self.selection().save(path or self.out_path)
        self.dirty = False
        self.messages.append(f"enregistré : {p.name}")
        log.info("sélection enregistrée : %s (%d arête(s))", p, len(self.state))
        self._refresh()
        return p

    def load(self, path: str | Path) -> dict:
        """Recharge une sélection : correspondance géométrique (le STEP a pu changer de numérotation)."""
        sel = EdgeSelection.load(path)
        tol = max(0.02, 1e-6 * self.scene.diag)
        found = lost = 0
        chains: dict[int, int] = {}
        for r in sel.records:
            m = match_curves(r.array(), self.scene.curves, tol)
            if not m["tags"]:
                lost += 1
                continue
            found += 1
            cid = -1
            if r.chain >= 0:
                if r.chain not in chains:
                    chains[r.chain] = self.next_chain
                    self.next_chain += 1
                cid = chains[r.chain]
            for c in m["tags"]:
                self.state[int(c)] = (r.action, cid)
        msg = f"sélection relue : {found} arête(s)" + (f", {lost} introuvable(s)" if lost else "")
        self.messages.append(msg)
        log.info("%s (%s)", msg, path)
        self.dirty = False
        self._refresh()
        return dict(found=found, lost=lost)

    # ------------------------------------------------------------------ picking
    def _to_display(self, X: np.ndarray) -> np.ndarray:
        cam = self.ren.GetActiveCamera()
        M = cam.GetCompositeProjectionTransformMatrix(self.ren.GetTiledAspectRatio(), -1, 1)
        A = np.array([[M.GetElement(i, j) for j in range(4)] for i in range(4)])
        H = np.c_[X, np.ones(len(X))] @ A.T
        ndc = H[:, :3] / H[:, 3:4]
        w, h = self.win.GetSize()
        vx0, vy0, vx1, vy1 = self.ren.GetViewport()
        return np.c_[(vx0 + (ndc[:, 0] + 1) / 2 * (vx1 - vx0)) * w, (vy0 + (ndc[:, 1] + 1) / 2 * (vy1 - vy0)) * h]

    def _screen_nearest(self, x: float, y: float, cands, max_px: float = 14.0) -> int | None:
        best, bd = None, max_px
        q = np.array([x, y])
        for c in cands:
            X = self.scene.curves.get(c)
            if X is None:
                continue
            D = self._to_display(X)
            if len(D) == 1:
                d = float(np.linalg.norm(D[0] - q))
            else:
                A, B = D[:-1], D[1:]
                AB = B - A
                u = np.clip(((q - A) * AB).sum(1) / np.maximum((AB * AB).sum(1), 1e-12), 0, 1)
                d = float(np.linalg.norm(A + u[:, None] * AB - q, axis=1).min())
            if d < bd:
                best, bd = int(c), d
        return best

    def pick(self, x: float, y: float) -> int | None:
        """Arête sous le point écran (x, y) : arête touchée directement, sinon la plus proche à
        l'écran parmi les arêtes de la face touchée (cliquer à côté d'un trait fin suffit)."""
        if not self.picker.Pick(x, y, 0, self.ren):
            return None
        actor = self.picker.GetActor()
        cid = self.picker.GetCellId()
        if actor is self.edges_actor and cid >= 0:
            return int(self._curve_ids[cid])
        if actor is self.faces_actor and cid >= 0:
            f = int(self.scene.tri_face[cid])
            cands = set(self.scene.face_curves.get(f, []))
            # faces voisines : l'arête visée peut border une autre face que celle sous le curseur
            for c in list(cands):
                for g in self.scene.curve_faces.get(c, []):
                    cands.update(self.scene.face_curves.get(g, []))
            return self._screen_nearest(x, y, cands)
        return None

    def hover_at(self, x: float, y: float) -> bool:
        """Arête survolée en (x, y) (None : aucune) ; True si elle a changé (rendu à refaire)."""
        c = self.pick(x, y) if self.display == "geometry" else None
        if c == self.hover:
            return False
        self.hover = c
        self._refresh()
        return True

    def click(self, x: float, y: float, shift: bool = False) -> list[int]:
        c = self.pick(x, y)
        if c is None:
            return []
        curves = tangent_chain(self.scene, c) if shift else [c]
        self.toggle(curves, chain=shift)
        return curves

    # ------------------------------------------------------------------ rendu
    def set_view(self, direction=(1, -1, 0.8), up=(0, 0, 1), zoom: float = 1.0, focus=None, radius=None):
        cam = self.ren.GetActiveCamera()
        self.ren.ResetCamera()
        if focus is not None:
            fp = np.asarray(focus, float)
            r = float(radius or self.scene.diag / 10)
        else:
            fp = np.asarray(cam.GetFocalPoint())
            r = self.scene.diag / 2
        d = np.asarray(direction, float)
        d /= np.linalg.norm(d)
        cam.SetFocalPoint(*fp)
        cam.SetPosition(*(fp + d * r * 4))
        cam.SetViewUp(*up)
        cam.SetViewAngle(30)
        self.ren.ResetCameraClippingRange()
        if focus is not None:
            cam.SetParallelProjection(False)
            # rayon r visible : distance = r / tan(15°)
            cam.SetPosition(*(fp + d * r / np.tan(np.radians(15))))
            self.ren.ResetCameraClippingRange()
        cam.Zoom(zoom)

    def snapshot(self, path: str | Path, scale: int = 1) -> Path:
        cc, dm, fc, io, rc, ns = self._mods
        self.win.Render()
        w2i = rc.vtkWindowToImageFilter()
        w2i.SetInput(self.win)
        w2i.SetScale(scale)
        w2i.ReadFrontBufferOff()
        w2i.Update()
        wr = io.vtkPNGWriter()
        wr.SetFileName(str(path))
        wr.SetInputConnection(w2i.GetOutputPort())
        wr.Write()
        return Path(path)

    def set_faces_transparent(self, on: bool):
        self.faces_transparent = on
        self.faces_actor.GetProperty().SetOpacity(0.35 if on else 1.0)
        if self.mesh_actor is not None:
            self.mesh_actor.GetProperty().SetOpacity(0.35 if on else 1.0)

    def principal_axes(self) -> np.ndarray:
        """Axes principaux de la pièce (lignes : plus grande -> plus petite dimension). Pour une
        plaque, le dernier est sa normale, orientée vers +Z (ou l'axe global dominant)."""
        P = np.asarray(self.scene.P, float)
        if len(P) < 3:
            return np.eye(3)
        _, _, vt = np.linalg.svd(P - P.mean(0), full_matrices=False)
        n = vt[2]
        k = 2 if abs(n[2]) > 0.3 else int(np.argmax(np.abs(n)))
        if n[k] < 0:
            vt = vt.copy()
            vt[2] = -n
        return vt

    def view(self, name: str):
        """Vues prédéfinies : « dessus » / « dessous » (selon la plus petite dimension de la pièce :
        normale d'une plaque), « iso », « recentrer » (même direction, pièce entière)."""
        cam = self.ren.GetActiveCamera()
        if name == "recentrer":
            self.ren.ResetCamera()
            return
        A = self.principal_axes()
        if name == "dessus":
            self.set_view(direction=A[2], up=A[1])
        elif name == "dessous":
            self.set_view(direction=-A[2], up=A[1])
        else:
            self.set_view(direction=A[2] + 0.8 * A[0] - 0.8 * A[1], up=A[2])
        self.ren.ResetCamera()
        cam.Zoom(1.1)

    def show_mesh(self, vtu: str | Path) -> dict:
        """Maillage calculé (.vtu de `stepmesher mesh`) ajouté à la vue : surface avec arêtes,
        éléments hors cibles (quality_warn > 0) en rouge. Renvoie le nombre d'éléments."""
        cc, dm, fc, io, rc, ns = self._mods
        from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter
        from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
        rd = vtkXMLUnstructuredGridReader()
        rd.SetFileName(str(vtu))
        rd.Update()
        ug = rd.GetOutput()
        n_cells = int(ug.GetNumberOfCells())
        sf = vtkDataSetSurfaceFilter()
        sf.SetInputData(ug)
        sf.Update()
        surf = sf.GetOutput()
        warn = surf.GetCellData().GetArray("quality_warn")
        n_warn = 0
        w = ns.vtk_to_numpy(warn) if warn is not None else np.zeros(surf.GetNumberOfCells())
        if warn is not None:
            wc = ug.GetCellData().GetArray("quality_warn")
            n_warn = int((ns.vtk_to_numpy(wc) > 0).sum()) if wc is not None else 0
        cols = np.where((w > 0)[:, None], np.array([[230, 40, 40]], np.uint8), np.array([[165, 200, 235]], np.uint8))
        arr = ns.numpy_to_vtk(np.ascontiguousarray(cols.astype(np.uint8)), deep=True,
                              array_type=cc.VTK_UNSIGNED_CHAR)
        arr.SetName("rgb")
        surf.GetCellData().SetScalars(arr)
        m = rc.vtkPolyDataMapper()
        m.SetInputData(surf)
        m.SetScalarModeToUseCellData()
        m.SetColorModeToDirectScalars()
        m.SetResolveCoincidentTopologyToPolygonOffset()
        m.SetRelativeCoincidentTopologyPolygonOffsetParameters(1.5, 1.5)
        if self.mesh_actor is not None:
            self.ren.RemoveActor(self.mesh_actor)
        self.mesh_actor = rc.vtkActor()
        self.mesh_actor.SetMapper(m)
        pr = self.mesh_actor.GetProperty()
        pr.EdgeVisibilityOn()
        pr.SetEdgeColor(0.15, 0.15, 0.2)
        pr.SetAmbient(0.3)
        pr.SetDiffuse(0.75)
        pr.SetLineWidth(1.0)
        pr.SetOpacity(0.35 if self.faces_transparent else 1.0)
        self.mesh_actor.PickableOff()
        self.ren.AddActor(self.mesh_actor)
        self.set_display("mesh")
        return dict(n_cells=n_cells, n_warn=n_warn)

    def set_display(self, mode: str):
        """« geometry » : faces et arêtes de la CAO (sélection possible) ; « mesh » : maillage
        calculé, lignes choisies superposées (sélection inactive)."""
        if mode == "mesh" and self.mesh_actor is None:
            mode = "geometry"
        self.display = mode
        geo = mode == "geometry"
        self.faces_actor.SetVisibility(geo)
        self.edges_actor.SetVisibility(geo)
        if self.mesh_actor is not None:
            self.mesh_actor.SetVisibility(not geo)
        if not geo:
            self.hover = None
        self._refresh()

    # ------------------------------------------------------------------ interaction
    def attach(self, iren, keys: bool = True):
        """Fenêtre VTK simple : clic (sans glisser) = arête ; Maj+clic = ligne ; survol en jaune ;
        glisser = tourner. keys : raccourcis clavier VTK. L'interface Qt (gui.py) n'utilise PAS
        ces rappels Python dans VTK (plantages avec Python 3.13 + VTK 9.3 sous Qt) : elle gère la
        souris côté Qt."""
        from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
        style = vtkInteractorStyleTrackballCamera()
        iren.SetInteractorStyle(style)
        app = self
        press = {}

        def on_press(obj, ev):
            press["pos"] = iren.GetEventPosition()
            press["shift"] = bool(iren.GetShiftKey())
            if press["shift"]:
                # Maj réservée à la ligne entière : pas de déplacement de vue au clic
                return
            style.OnLeftButtonDown()

        def on_release(obj, ev):
            pos = iren.GetEventPosition()
            p0 = press.get("pos", pos)
            if not press.get("shift"):
                style.OnLeftButtonUp()
            if abs(pos[0] - p0[0]) + abs(pos[1] - p0[1]) <= 3 and app.display == "geometry":
                app.click(pos[0], pos[1], shift=press.get("shift", False) or app.chain_mode)
                app.win.Render()

        def on_move(obj, ev):
            style.OnMouseMove()
            if style.GetState() != 0 or app.display != "geometry":   # rotation en cours / maillage
                return
            x, y = iren.GetEventPosition()
            if app.hover_at(x, y):
                app.win.Render()

        def on_char(obj, ev):
            key = iren.GetKeySym() or ""
            ctrl = bool(iren.GetControlKey())
            k = key.lower()
            if ctrl and k == "s":
                app.save()
            elif ctrl and k == "z":
                app.undo_last()
            elif k == "g":
                app.mode = "keep"
                app._update_text()
            elif k == "x":
                app.mode = "remove"
                app._update_text()
            elif k == "t":
                app.set_faces_transparent(not app.faces_transparent)
            elif k == "r":
                app.ren.ResetCamera()
            elif k == "h":
                app.show_help = not app.show_help
                app._update_text()
            elif k in ("q", "escape"):
                if app.dirty:
                    app.save()
                iren.GetRenderWindow().Finalize()
                iren.TerminateApp()
                return
            app.win.Render()

        def on_resize(obj, ev):
            app.info.SetDisplayPosition(12, app.win.GetSize()[1] - 12)

        # observateurs prioritaires : les touches par défaut de VTK (w, s, e, q, 3, p, f...) sont neutralisées
        style.AddObserver("LeftButtonPressEvent", on_press, 1.0)
        style.AddObserver("LeftButtonReleaseEvent", on_release, 1.0)
        style.AddObserver("MouseMoveEvent", on_move, 1.0)
        style.AddObserver("CharEvent", on_char if keys else (lambda o, e: None), 1.0)
        self.win.AddObserver("WindowResizeEvent", on_resize)
        return style

    def run(self):
        cc, dm, fc, io, rc, ns = self._mods
        iren = rc.vtkRenderWindowInteractor()
        iren.SetRenderWindow(self.win)
        self.attach(iren)
        iren.Initialize()
        self.win.Render()
        iren.Start()
        if self.dirty:
            self.save()
        return self.selection()
