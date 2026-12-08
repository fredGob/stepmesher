"""Interface en ligne de commande de stepmesher."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import __version__
from .config import DEFAULT_PATH, load_config

STEP_EXT = {".stp", ".step", ".STP", ".STEP"}


def _collect(inputs: list[str], recursive: bool) -> list[Path]:
    out = []
    for s in inputs:
        p = Path(s)
        if p.is_dir():
            it = p.rglob("*") if recursive else p.glob("*")
            out += sorted(q for q in it if q.suffix in STEP_EXT and ".work" not in q.parts)
        elif p.exists():
            out.append(p)
        else:
            print(f"introuvable : {p}", file=sys.stderr)
    return out


def _overrides(a) -> dict:
    ov: dict = {}
    if getattr(a, "allow_wedge", None) is not None:
        ov.setdefault("quality", {})["allow_wedge_pct"] = a.allow_wedge
    if getattr(a, "no_fill_holes", False):
        ov.setdefault("holes", {})["fill"] = False
    if getattr(a, "fill_holes", None) is not None:
        ov.setdefault("holes", {}).update(fill=True, max_diameter_mm=a.fill_holes, max_diameter_frac=0.0)
    if getattr(a, "strategies", None):
        ov.setdefault("mesh", {})["strategies"] = a.strategies.split(",")
    if getattr(a, "threads", None):
        ov.setdefault("general", {})["threads"] = a.threads
    if getattr(a, "tet_order", None):
        ov.setdefault("tet", {})["order"] = a.tet_order
    if getattr(a, "no_tet", False):
        ov.setdefault("tet", {})["enabled"] = False
    if getattr(a, "elements", None):
        ov.setdefault("general", {})["elements"] = a.elements
    return ov


def cmd_mesh(a):
    from .process import process_part, summary_row, write_summary
    cfg = load_config(a.config, _overrides(a))
    files = _collect(a.inputs, a.recursive)
    if not files:
        print("aucun fichier STEP", file=sys.stderr)
        return 2
    out = Path(a.output)
    rows = []
    for f in files:
        rep = process_part(f, out, cfg, a.reference_skin, keep_work=a.keep_work)
        row = summary_row(rep)
        rows.append(row)
        print(f"{row['part']:40s} {row['status']:15s} {row['kind'] or '':9s} {row['family'] or '':9s} "
              f"el={row['n_elements'] or 0:>7}  SJmin={row['sj_min'] if row['sj_min'] is None else round(row['sj_min'], 3)}"
              f"  {row['time_s']} s  {row['message'][:80]}")
    write_summary(rows, out / "summary.csv")
    print(f"\nsynthèse : {out / 'summary.csv'}")
    return 0 if all(r["status"] in ("OK", "OK_APPROX", "OK_TET") for r in rows) else 1


def cmd_inspect(a):
    from .analyze.pipeline import PartAnalysis
    from .strategy.runner import run_isolated
    cfg = load_config(a.config, _overrides(a))
    work = Path(a.output) / ".work" / Path(a.file).stem
    work.mkdir(parents=True, exist_ok=True)
    r = run_isolated("stepmesher.strategy.jobs:prepare_job",
                     dict(step=a.file, workdir=str(work), cfg_data=cfg.to_dict(), reference_skin=a.reference_skin,
                          out_json=str(work / "prepare.json")), work / "prepare.json",
                     timeout=cfg["general"]["part_time_budget_s"])
    if r.get("status") != "ok":
        print("analyse en échec :", r.get("reasons"), file=sys.stderr)
        return 1
    pa = PartAnalysis.load(r["analysis"])
    c = pa.classification
    print(f"pièce          : {Path(a.file).name}")
    print(f"import         : {pa.import_info['final']['n_faces']} faces, nettoyage {pa.import_info['healing']}")
    print(f"dimensions OBB : {' x '.join(f'{d:.1f}' for d in pa.obb_dims)} mm (diagonale {pa.diag:.1f})")
    print(f"nature         : {pa.kind}  (dispersion d'épaisseur {c['dispersion']:.3f})")
    print(f"épaisseur      : médiane {c['t_median']:.3f} mm  [p10 {c['t_p10']:.3f} ; p90 {c['t_p90']:.3f}]")
    print(f"paliers        : {[round(z, 3) for z in pa.thickness_zones]}")
    print(f"peaux          : réf. {len(pa.ref_faces)} faces / opp. {len(pa.opp_faces)} faces / "
          f"chants {len(pa.flank_faces)} ; {pa.reference_reason}")
    print(f"plis           : {len(pa.bends)} " + ", ".join(f"R{b['radius']:.2f}/{b['angle_deg']:.0f}°" for b in pa.bends[:8]))
    print(f"arêtes vives   : {len(pa.sharp_edges)}")
    print(f"trous          : {len(pa.holes_kept)} conservés, {len(pa.holes_filled)} bouchés, "
          f"{len(pa.holes_fill_failed)} bouchage en échec")
    print(f"hash exact     : {pa.exact_hash}")
    print(f"temps          : " + ", ".join(f"{k} {v:.1f}s" for k, v in pa.timings.items()))
    for m in pa.messages:
        print("note           :", m)
    if a.json:
        print(json.dumps(pa.to_json(), indent=1, default=str)[:20000])
    return 0


def _choose_step(start: Path | None = None, gui: bool = True) -> Path | None:
    """Pièce STEP choisie quand `stepmesher pick` est lancé sans fichier (ou avec un dossier) :
    fenêtre de choix (tkinter, sinon zenity), sinon liste numérotée dans le terminal.
    None si l'utilisateur annule ou s'il n'y a aucun STEP."""
    import os
    start = Path(start) if start else Path.cwd()
    pattern = " ".join(f"*{e}" for e in sorted(STEP_EXT))
    if gui:
        try:                                            # Windows, Linux avec python3-tkinter
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            got = filedialog.askopenfilename(title="stepmesher pick : pièce STEP à ouvrir", initialdir=str(start),
                                             filetypes=[("STEP", pattern), ("Tous les fichiers", "*")])
            root.destroy()
            return Path(got) if got else None
        except Exception:  # noqa: BLE001  (tkinter absent ou pas d'affichage)
            pass
        if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
            import subprocess
            try:                                        # Linux GNOME (Fedora)
                r = subprocess.run(["zenity", "--file-selection", "--title=stepmesher pick : pièce STEP à ouvrir",
                                    f"--filename={start}/", f"--file-filter=STEP | {pattern}"],
                                   capture_output=True, text=True)
                return Path(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip() else None
            except FileNotFoundError:
                pass
    # terminal : STEP du dossier et de ses sous-dossiers
    found = sorted(q for q in start.rglob("*") if q.suffix in STEP_EXT and ".work" not in q.parts)[:200]
    if not found:
        print(f"aucun fichier STEP dans {start}", file=sys.stderr)
        return None
    for k, q in enumerate(found, 1):
        print(f"{k:4d}  {q.relative_to(start)}")
    try:
        rep = input("numéro de la pièce à ouvrir (Entrée = annuler) : ").strip()
    except EOFError:
        return None
    if not rep.isdigit() or not 1 <= int(rep) <= len(found):
        return None
    return found[int(rep) - 1]


def cmd_pick(a):
    """Choix des arêtes à garder / supprimer et des faces régulières -> <pièce>.keep.json.
    Par défaut : application dans le navigateur (serveur local, style fe_solver) ; `--simple` :
    ancienne fenêtre VTK au clavier."""
    from .edgesel import EdgeSelection, sidecar_path
    step = Path(a.file) if a.file and not Path(a.file).is_dir() else None
    if step is not None and not step.exists():
        print(f"introuvable : {step}", file=sys.stderr)
        return 2
    out = Path(a.out) if a.out else (sidecar_path(step) if step else None)
    if a.show:
        if out is None or not out.exists():
            print(f"aucune sélection : {out}")
            return 1
        sel = EdgeSelection.load(out)
        for act, lab in (("keep", "à garder"), ("remove", "à supprimer")):
            rs = sel.by_action(act)
            print(f"{len(rs):4d} arête(s) {lab} ({sum(r.length for r in rs):.1f} mm), "
                  f"{len({r.chain for r in rs if r.chain >= 0})} ligne(s) entière(s)")
        print(f"{len(sel.faces):4d} face(s) régulière(s)")
        print(f"STEP d'origine : {sel.step}  ({sel.created})")
        return 0
    if not a.screenshot and not a.simple:
        try:
            import flask  # noqa: F401
        except ImportError:
            print("Flask introuvable : pip install flask  (interface dans le navigateur)\n"
                  "-> fenêtre simple (touches : g / x / Maj+clic / Ctrl+Z / Ctrl+S / q)", file=sys.stderr)
        else:
            from .web.server import serve
            return serve(step, keep_path=Path(a.out) if a.out else None, config=a.config, port=a.port,
                         open_browser=not a.no_browser, size=a.size)
    # fenêtre VTK simple (ou capture hors écran)
    if step is None:
        step = _choose_step(Path(a.file) if a.file else None)
        if step is None:
            print("aucune pièce choisie", file=sys.stderr)
            return 1
        print(f"pièce : {step}")
        out = Path(a.out) if a.out else sidecar_path(step)
    try:
        from .pick.app import PickApp
    except ImportError as e:
        print(f"VTK introuvable ({e}) : pip install vtk (ou cadquery-ocp, qui l'embarque)", file=sys.stderr)
        return 2
    from .pick.scene import build_scene
    cfg = load_config(a.config)
    print(f"lecture de {step.name} ...", flush=True)
    scene = build_scene(step, size=a.size, target_unit=cfg["general"]["occ_target_unit"])
    print(f"{scene.n_faces} faces, {len(scene.curves)} arêtes ({scene.seconds:.1f} s)")
    app = PickApp(step, scene, out_path=out, offscreen=bool(a.screenshot))
    if a.screenshot:
        app.set_view()
        app.snapshot(a.screenshot)
        print(f"capture : {a.screenshot}")
        return 0
    sel = app.run()
    n = {act: len(sel.by_action(act)) for act in ("keep", "remove")}
    print(f"sélection : {n['keep']} arête(s) à garder, {n['remove']} à supprimer -> {out}")
    return 0


def cmd_gen(a):
    from .testdata.synth import generate_all
    for name, p in generate_all(a.directory).items():
        print(p)
    return 0


def cmd_validate(a):
    from .io.inp_validator import validate_inp
    v = validate_inp(Path(a.file))
    print(json.dumps(v, indent=1, ensure_ascii=False))
    return 0 if v["ok"] else 1


def main(argv=None):
    p = argparse.ArgumentParser(prog="stepmesher", description="Mailleur STEP -> Abaqus (SC8R pour les pièces minces, repli C3D10/C3D4)")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--config", help="fichier TOML surchargeant la configuration par défaut")
        sp.add_argument("-o", "--output", default="out", help="dossier de sortie (défaut : out)")
        sp.add_argument("--reference-skin", choices=["inner", "outer"], default=None)
        sp.add_argument("--no-fill-holes", action="store_true", help="ne boucher aucun trou")
        sp.add_argument("--fill-holes", type=float, metavar="MM", help="boucher les trous de diamètre <= MM")
        sp.add_argument("--threads", type=int)
        sp.add_argument("-v", "--verbose", action="store_true")

    sm = sub.add_parser("mesh", help="mailler un ou plusieurs STEP (fichiers ou dossiers)")
    sm.add_argument("inputs", nargs="+")
    common(sm)
    sm.add_argument("-r", "--recursive", action="store_true")
    sm.add_argument("--allow-wedge", type=float, metavar="PCT", help="%% de triangles tolérés (SC6R)")
    sm.add_argument("--strategies", help="liste ordonnée, ex. conform,subdiv")
    sm.add_argument("--keep-work", action="store_true", help="conserver les fichiers intermédiaires")
    sm.add_argument("--tet-order", type=int, choices=[1, 2],
                    help="repli tétra : 2 = C3D10 (défaut), 1 = C3D4")
    sm.add_argument("--no-tet", action="store_true", help="désactiver le repli tétraédrique")
    sm.add_argument("--elements", choices=["auto", "sc8r", "tet"],
                    help="auto (défaut : selon la famille de pièce), sc8r (essais SC8R même pour une famille "
                         "tétra direct), tet (tétra direct)")
    sm.set_defaults(fn=cmd_mesh)

    si = sub.add_parser("inspect", help="analyse seule : peaux, épaisseurs, plis, trous, temps")
    si.add_argument("file")
    common(si)
    si.add_argument("--json", action="store_true")
    si.set_defaults(fn=cmd_inspect)

    sp = sub.add_parser("pick", help="application (navigateur) : arêtes à garder / supprimer, faces régulières, "
                                     "maillage (piece.keep.json)")
    sp.add_argument("file", nargs="?", help="pièce STEP (absente : choix du fichier dans l'application)")
    sp.add_argument("--config", help="fichier TOML surchargeant la configuration par défaut")
    sp.add_argument("--out", help="fichier de sélection (défaut : <pièce>.keep.json à côté du STEP)")
    sp.add_argument("--size", type=float, metavar="MM", help="taille des triangles d'affichage")
    sp.add_argument("--show", action="store_true", help="résumer la sélection existante, sans fenêtre")
    sp.add_argument("--screenshot", metavar="PNG", help="capture hors écran, sans interaction")
    sp.add_argument("--simple", action="store_true", help="fenêtre VTK simple (raccourcis clavier, sans boutons)")
    sp.add_argument("--port", type=int, help="port du serveur local (défaut 8770, ou le suivant libre)")
    sp.add_argument("--no-browser", action="store_true", help="ne pas ouvrir le navigateur")
    sp.add_argument("-v", "--verbose", action="store_true")
    sp.set_defaults(fn=cmd_pick)

    sg = sub.add_parser("gen-testdata", help="générer les pièces synthétiques de test")
    sg.add_argument("directory")
    sg.set_defaults(fn=cmd_gen)

    sv = sub.add_parser("validate", help="contrôler un .inp")
    sv.add_argument("file")
    sv.set_defaults(fn=cmd_validate)

    sd = sub.add_parser("dump-config", help="afficher la configuration par défaut (TOML)")
    sd.set_defaults(fn=lambda a: print(DEFAULT_PATH.read_text()) or 0)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if getattr(a, "verbose", False) else logging.WARNING,
                        format="%(levelname)s %(message)s")
    logging.getLogger("stepmesher").setLevel(logging.INFO)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
