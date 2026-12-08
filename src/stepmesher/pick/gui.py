"""Interface Qt de `stepmesher pick` : boutons de sélection, vues, maillage et affichage du résultat.

Fenêtre en trois parties : à gauche les boutons (Garder / Supprimer, Ligne entière, Annuler, Tout
effacer, Enregistrer ; vues ; Mailler / Arrêter, bascule Géométrie / Maillage), au centre la vue 3D
(la même que la fenêtre simple : `PickApp`, survol en jaune, clic = arête), en bas le journal du
maillage. « Mailler » enregistre la sélection puis lance `stepmesher mesh` dans un processus séparé
(la fenêtre reste utilisable, journal en direct, bouton Arrêter) ; à la fin, le maillage (.vtu)
s'affiche dans la même vue, éléments hors cibles en rouge, lignes choisies superposées.

Dépendance : PySide6 (`pip install PySide6-Essentials`) ; VTK = celui de cadquery-ocp ou `vtk`.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from ..edgesel import sidecar_path

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# bavardage du traducteur STEP d'OpenCASCADE (bannières en étoiles) : pas dans le journal
NOISE = re.compile(r"^\s*(\*+|\*\*.*\*\*|.*Statistics on Transfer.*|.*Transfer Mode.*|.*Transferring Shape.*|"
                   r".*WorkSession.*|.*Step File Name.*)\s*$")


def available() -> str | None:
    """None si l'interface Qt peut s'ouvrir, sinon la raison (PySide6 absent...)."""
    try:
        import PySide6  # noqa: F401
        import vtkmodules.qt
        vtkmodules.qt.PyQtImpl = "PySide6"
        from vtkmodules.qt import QVTKRenderWindowInteractor  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"
    return None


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


def build_window(step, scene, out_path=None, config: str | None = None):
    """Fenêtre principale (QMainWindow) prête à afficher ; l'application Qt doit exister."""
    import vtkmodules.qt
    vtkmodules.qt.PyQtImpl = "PySide6"
    from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QTimer
    from PySide6.QtGui import QFont, QKeySequence, QShortcut
    from PySide6.QtWidgets import (QButtonGroup, QGridLayout, QGroupBox, QLabel, QMainWindow, QMessageBox,
                                   QPlainTextEdit, QPushButton, QSplitter, QVBoxLayout, QWidget)
    from .app import PickApp, _vtk
    # modules de rendu VTK (OpenGL2, FreeType) chargés AVANT la création de la vue Qt : sinon sa
    # fenêtre de rendu est une vtkRenderWindow générique et le premier rendu plante
    _vtk()
    from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
    from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera

    step = Path(step)

    class View(QVTKRenderWindowInteractor):
        """Vue 3D. Souris gérée côté Qt : aucun rappel Python appelé depuis VTK (un observateur
        MouseMoveEvent plantait le processus sous Qt avec Python 3.13 + VTK 9.3). Glisser = tourner
        (style trackball de VTK), clic sans glisser = arête, Maj+clic = ligne entière, survol en
        jaune. Le clavier n'est jamais transmis à VTK (touches w, s, e, q, 3... de VTK) : il remonte
        à la fenêtre (raccourcis Qt)."""

        def __init__(self, parent):
            super().__init__(parent)
            self.pick = None
            self._press = None
            self._style = vtkInteractorStyleTrackballCamera()
            self.GetRenderWindow().GetInteractor().SetInteractorStyle(self._style)
            self.setMouseTracking(True)

        def vtk_xy(self, pos):
            """Position Qt (pixels logiques) -> pixels VTK (origine en bas), comme QVTK."""
            r = self.devicePixelRatioF()
            return int(round(pos.x() * r)), int(round((self.height() - pos.y() - 1) * r))

        def _draw(self):
            self.GetRenderWindow().Render()

        def mousePressEvent(self, ev):
            if ev.button() == Qt.LeftButton:
                shift = bool(ev.modifiers() & Qt.ShiftModifier)
                self._press = (ev.position(), shift)
                if shift:                       # Maj = ligne entière : pas de déplacement de vue
                    return
            super().mousePressEvent(ev)

        def mouseReleaseEvent(self, ev):
            if ev.button() != Qt.LeftButton or self._press is None:
                super().mouseReleaseEvent(ev)
                return
            (p0, shift), self._press = self._press, None
            if not shift:
                super().mouseReleaseEvent(ev)
            d = ev.position() - p0
            if abs(d.x()) + abs(d.y()) <= 3 and self.pick is not None and self.pick.display == "geometry":
                x, y = self.vtk_xy(ev.position())
                self.pick.click(x, y, shift=shift or self.pick.chain_mode)
                self._draw()

        def mouseMoveEvent(self, ev):
            if self._press is not None and self._press[1]:
                return
            super().mouseMoveEvent(ev)
            if ev.buttons() == Qt.NoButton and self.pick is not None:
                x, y = self.vtk_xy(ev.position())
                if self.pick.hover_at(x, y):
                    self._draw()

        def resizeEvent(self, ev):
            super().resizeEvent(ev)
            if self.pick is not None:               # texte d'information collé en haut à gauche
                self.pick.info.SetDisplayPosition(12, int(self.height() * self.devicePixelRatioF()) - 12)

        def leaveEvent(self, ev):
            super().leaveEvent(ev)
            if self.pick is not None and self.pick.hover is not None:
                self.pick.hover = None
                self.pick._refresh()
                self._draw()

        def keyPressEvent(self, ev):
            ev.ignore()

        def keyReleaseEvent(self, ev):
            ev.ignore()

    class PickWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle(f"stepmesher pick - {step.name}")
            self.resize(1500, 950)
            self.proc: QProcess | None = None
            self.t_start = 0.0
            self.out_dir = mesh_output_dir(step)
            self.config = config
            self.last_result: dict | None = None
            self._buf = ""

            # --- vue 3D
            self.vtkw = View(self)
            self.pick = PickApp(step, scene, out_path=out_path, win=self.vtkw.GetRenderWindow())
            self.vtkw.pick = self.pick
            self.pick.show_help = False
            self.pick.status.SetVisibility(False)
            self.pick.on_change = self._update_labels

            # --- journal
            self.log = QPlainTextEdit()
            self.log.setReadOnly(True)
            self.log.setMaximumBlockCount(5000)
            self.log.setFont(QFont("Consolas" if os.name == "nt" else "Monospace", 9))
            self.log.setPlaceholderText("Journal du maillage (bouton « Mailler »)")

            split = QSplitter(Qt.Vertical)
            split.addWidget(self.vtkw)
            split.addWidget(self.log)
            split.setStretchFactor(0, 5)
            split.setStretchFactor(1, 1)
            split.setSizes([760, 170])

            # --- panneau de boutons
            panel = QWidget()
            panel.setFixedWidth(270)
            lay = QVBoxLayout(panel)

            g1 = QGroupBox("Sélection des arêtes")
            l1 = QGridLayout(g1)
            self.b_keep = self._button("Garder", "Arêtes cliquées = lignes à respecter (vert). Touche G",
                                       checkable=True, color="#1a9e3a")
            self.b_remove = self._button("Supprimer", "Arêtes cliquées = arêtes à ignorer (rouge). Touche X",
                                         checkable=True, color="#d0302a")
            grp = QButtonGroup(self)
            grp.setExclusive(True)
            grp.addButton(self.b_keep)
            grp.addButton(self.b_remove)
            self.b_keep.setChecked(True)
            self.b_keep.clicked.connect(lambda: self.set_mode("keep"))
            self.b_remove.clicked.connect(lambda: self.set_mode("remove"))
            self.b_chain = self._button("Ligne entière", "Un clic prend toute la ligne (arêtes qui se prolongent "
                                        "sans virage), comme Maj+clic. Touche L", checkable=True, color="#2a6fd0")
            self.b_chain.toggled.connect(self.set_chain)
            b_undo = self._button("Annuler", "Annuler le dernier clic. Ctrl+Z")
            b_undo.clicked.connect(self.undo)
            b_clear = self._button("Tout effacer", "Effacer toute la sélection (annulable)")
            b_clear.clicked.connect(self.clear_all)
            b_save = self._button("Enregistrer", f"Écrire {self.pick.out_path.name}. Ctrl+S")
            b_save.clicked.connect(self.save)
            l1.addWidget(self.b_keep, 0, 0)
            l1.addWidget(self.b_remove, 0, 1)
            l1.addWidget(self.b_chain, 1, 0, 1, 2)
            l1.addWidget(b_undo, 2, 0)
            l1.addWidget(b_clear, 2, 1)
            l1.addWidget(b_save, 3, 0, 1, 2)
            self.l_counts = QLabel()
            self.l_counts.setWordWrap(True)
            l1.addWidget(self.l_counts, 4, 0, 1, 2)
            lay.addWidget(g1)

            g2 = QGroupBox("Vue")
            l2 = QGridLayout(g2)
            for k, (lab, name, tip) in enumerate((("Dessus", "dessus", "Vue de dessus (normale de la pièce)"),
                                                  ("Dessous", "dessous", "Vue de dessous (face moule)"),
                                                  ("Iso", "iso", "Vue isométrique"),
                                                  ("Recentrer", "recentrer", "Toute la pièce dans la vue"))):
                b = self._button(lab, tip)
                b.clicked.connect(lambda _=False, n=name: self.view(n))
                l2.addWidget(b, k // 2, k % 2)
            self.b_transp = self._button("Faces transparentes", "Voir les arêtes cachées. Touche T", checkable=True)
            self.b_transp.toggled.connect(self.set_transparent)
            l2.addWidget(self.b_transp, 2, 0, 1, 2)
            lay.addWidget(g2)

            g3 = QGroupBox("Maillage")
            l3 = QGridLayout(g3)
            self.b_mesh = self._button("Mailler", "Enregistrer la sélection et mailler la pièce "
                                       f"(résultat dans {self.out_dir.name}/)", color="#2a6fd0", big=True)
            self.b_mesh.clicked.connect(self.start_mesh)
            self.b_stop = self._button("Arrêter", "Arrêter le maillage en cours")
            self.b_stop.clicked.connect(self.stop_mesh)
            self.b_stop.setEnabled(False)
            self.b_geo = self._button("Géométrie", "Afficher la CAO (sélection des arêtes)", checkable=True)
            self.b_msh = self._button("Maillage", "Afficher le maillage calculé (sélection inactive)", checkable=True)
            grp2 = QButtonGroup(self)
            grp2.setExclusive(True)
            grp2.addButton(self.b_geo)
            grp2.addButton(self.b_msh)
            self.b_geo.setChecked(True)
            self.b_msh.setEnabled(False)
            self.b_geo.clicked.connect(lambda: self.set_display("geometry"))
            self.b_msh.clicked.connect(lambda: self.set_display("mesh"))
            l3.addWidget(self.b_mesh, 0, 0, 1, 2)
            l3.addWidget(self.b_stop, 1, 0, 1, 2)
            l3.addWidget(QLabel("Afficher :"), 2, 0, 1, 2)
            l3.addWidget(self.b_geo, 3, 0)
            l3.addWidget(self.b_msh, 3, 1)
            self.l_mesh = QLabel("Pas encore maillé.")
            self.l_mesh.setWordWrap(True)
            self.l_mesh.setTextInteractionFlags(Qt.TextSelectableByMouse)
            l3.addWidget(self.l_mesh, 4, 0, 1, 2)
            lay.addWidget(g3)

            lay.addStretch(1)
            hint = QLabel("Souris : clic = arête, Maj+clic = ligne entière,\nglisser = tourner, molette = zoom,\n"
                          "clic milieu = déplacer")
            hint.setStyleSheet("color: #555;")
            lay.addWidget(hint)

            root = QSplitter(Qt.Horizontal)
            root.addWidget(panel)
            root.addWidget(split)
            root.setStretchFactor(1, 1)
            self.setCentralWidget(root)

            for seq, fn in (("Ctrl+Z", self.undo), ("Ctrl+S", self.save), ("G", lambda: self.set_mode("keep")),
                            ("X", lambda: self.set_mode("remove")), ("L", self.b_chain.toggle),
                            ("T", self.b_transp.toggle)):
                QShortcut(QKeySequence(seq), self, activated=fn)

            self.timer = QTimer(self)
            self.timer.setInterval(1000)
            self.timer.timeout.connect(self._tick)

            self.vtkw.Initialize()
            self.pick.view("iso")
            self._update_labels()
            if self.pick.messages:
                self.append_log(self.pick.messages[-1])

        # ---------------------------------------------------------------- outils
        def _button(self, text, tip, checkable=False, color=None, big=False):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.setCheckable(checkable)
            b.setMinimumHeight(40 if big else 30)
            css = []
            if big:
                css.append("QPushButton { font-weight: bold; font-size: 14px; }")
            if color and checkable:
                css.append(f"QPushButton:checked {{ background-color: {color}; color: white; font-weight: bold; }}")
            elif color:
                css.append(f"QPushButton {{ background-color: {color}; color: white; }}"
                           "QPushButton:disabled { background-color: #9db6dc; }")
            if css:
                b.setStyleSheet(" ".join(css))
            return b

        def render(self):
            self.vtkw.GetRenderWindow().Render()

        def append_log(self, text: str):
            self.log.appendPlainText(text)

        def _update_labels(self):
            n = self.pick.counts()
            s = (f"Gardées : {n['keep']['edges']} arête(s), {n['keep']['length']:.0f} mm\n"
                 f"Supprimées : {n['remove']['edges']} arête(s)")
            if self.pick.dirty:
                s += "\n(non enregistré)"
            self.l_counts.setText(s)

        # ---------------------------------------------------------------- sélection
        def set_mode(self, mode):
            self.pick.mode = mode
            (self.b_keep if mode == "keep" else self.b_remove).setChecked(True)
            self.pick._update_text()
            self.render()

        def set_chain(self, on):
            self.pick.chain_mode = bool(on)

        def undo(self):
            self.pick.undo_last()
            self.render()

        def clear_all(self):
            self.pick.clear_all()
            self.render()

        def save(self):
            p = self.pick.save()
            self.append_log(f"sélection enregistrée : {p}")
            self.render()
            return p

        # ---------------------------------------------------------------- vue
        def view(self, name):
            self.pick.view(name)
            self.render()

        def set_transparent(self, on):
            self.pick.set_faces_transparent(bool(on))
            self.render()

        def set_display(self, mode):
            self.pick.set_display(mode)
            (self.b_geo if self.pick.display == "geometry" else self.b_msh).setChecked(True)
            self.render()

        # ---------------------------------------------------------------- maillage
        def start_mesh(self):
            if self.proc is not None:
                return
            if self.pick.dirty or not self.pick.out_path.exists():
                self.save()
            if self.pick.out_path != sidecar_path(step):
                self.append_log(f"ATTENTION : le maillage ne lit que {sidecar_path(step).name} (à côté du STEP), "
                                f"pas {self.pick.out_path.name}")
            args = ["-m", "stepmesher.cli", "mesh", str(step), "-o", str(self.out_dir), "-v"]
            if self.config:
                args += ["--config", str(self.config)]
            self.append_log(f"--- maillage de {step.name} -> {self.out_dir}")
            p = QProcess(self)
            p.setProcessChannelMode(QProcess.MergedChannels)
            env = QProcessEnvironment.systemEnvironment()
            for k, v in (("PYTHONUNBUFFERED", "1"), ("PYTHONIOENCODING", "utf-8"), ("PYTHONUTF8", "1")):
                env.insert(k, v)
            p.setProcessEnvironment(env)
            p.readyReadStandardOutput.connect(self._read_output)
            p.finished.connect(self._mesh_finished)
            self.proc = p
            self._buf = ""
            self.t_start = time.time()
            self.b_mesh.setEnabled(False)
            self.b_stop.setEnabled(True)
            self.l_mesh.setText("Maillage en cours... 0 s")
            self.timer.start()
            p.start(sys.executable, args)

        def _tick(self):
            if self.proc is not None:
                self.l_mesh.setText(f"Maillage en cours... {time.time() - self.t_start:.0f} s")

        def _read_output(self):
            if self.proc is None:
                return
            self._buf += bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
            *lines, self._buf = self._buf.replace("\r\n", "\n").split("\n")
            for ln in lines:
                ln = ANSI.sub("", ln).rstrip()
                if ln and not NOISE.match(ln):
                    self.append_log(ln)

        def stop_mesh(self):
            if self.proc is None:
                return
            self.append_log("--- arrêt demandé")
            kill_tree(int(self.proc.processId()))

        def _mesh_finished(self, code=0, status=None):
            self._read_output()
            if self._buf.strip():
                self.append_log(ANSI.sub("", self._buf).rstrip())
            self._buf = ""
            self.timer.stop()
            dt = time.time() - self.t_start
            self.proc = None
            self.b_mesh.setEnabled(True)
            self.b_stop.setEnabled(False)
            self.show_result(dt)

        def show_result(self, dt: float | None = None):
            rep_path = self.out_dir / f"{step.stem}.json"
            vtu = self.out_dir / f"{step.stem}.vtu"
            if not rep_path.exists():
                self.l_mesh.setText("Maillage interrompu ou en échec : voir le journal.")
                self.last_result = None
                return
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            m = rep.get("metrics") or {}
            status = rep.get("status")
            n_el = m.get("n_elements")
            etype = m.get("element_type") or ("SC8R" if m else "")
            sj = (m.get("scaled_jacobian") or {}).get("min")
            res = dict(status=status, n_elements=n_el, element_type=etype, sj_min=sj)
            txt = [f"Statut : {status}"]
            if n_el:
                txt.append(f"{n_el:,} {etype}".replace(",", " "))
            if sj is not None:
                txt.append(f"jacobien min {sj:.2f}")
            if vtu.exists():
                info = self.pick.show_mesh(vtu)
                res.update(info)
                if info["n_warn"]:
                    txt.append(f"{info['n_warn']} élément(s) hors cibles (rouge)")
                self.b_msh.setEnabled(True)
                self.set_display("mesh")
            if dt is not None:
                txt.append(f"{dt:.0f} s")
            reasons = rep.get("reasons") or []
            if status not in ("OK", "OK_APPROX", "OK_TET") and reasons:
                txt.append("raison : " + "; ".join(reasons[:2]))
            txt.append(f"dossier : {self.out_dir}")
            self.l_mesh.setText("\n".join(txt))
            self.append_log("--- " + " | ".join(txt[:-1]))
            self.last_result = res
            self.render()

        # ---------------------------------------------------------------- fermeture
        def closeEvent(self, ev):
            if self.proc is not None:
                r = QMessageBox.question(self, "stepmesher pick", "Un maillage est en cours. L'arrêter et quitter ?")
                if r != QMessageBox.Yes:
                    ev.ignore()
                    return
                self.proc.finished.disconnect()
                kill_tree(int(self.proc.processId()))
                self.proc.waitForFinished(5000)
                self.proc = None
            if self.pick.dirty:
                self.pick.save()
            self.vtkw.Finalize()
            ev.accept()

    return PickWindow()


def run_gui(step, scene, out_path=None, config: str | None = None):
    """Ouvre l'interface et attend sa fermeture ; renvoie la sélection finale."""
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    w = build_window(step, scene, out_path=out_path, config=config)
    w.show()
    w.render()
    app.exec()
    return w.pick.selection()
