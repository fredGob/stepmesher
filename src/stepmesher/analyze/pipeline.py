"""Étape 0/1 : import, analyse, bouchage des petits trous, géométrie préparée.

Produit un `PartAnalysis` sérialisable (JSON + npz) et un fichier `prepared.brep`.
Les essais de maillage réimportent ce .brep : la numérotation des faces y est
déterministe, les tags de l'analyse restent donc valables dans chaque essai.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import gmsh
import numpy as np

from ..occ.loader import aabb_diag, geom_state, import_step
from ..occ.topology import SurfTri, build_analysis_mesh, obb
from . import classify as C
from .features import detect_bends, detect_holes, detect_sliver_seams, free_edge_length
from ..occ.holes import fill_holes
from .fingerprint import exact_hash, exact_invariants, feature_vector
from .skins import SkinAnalysis, analyze_skins

log = logging.getLogger(__name__)


@dataclass
class PartAnalysis:
    source: str
    brep: str
    tri_file: str
    import_info: dict
    invariants: dict
    exact_hash: str
    features: list[float]
    diag: float
    obb_dims: list[float]
    obb_axes: list[list[float]]
    kind: str
    classification: dict
    reference_side: int
    reference_reason: str
    ref_faces: list[int]
    opp_faces: list[int]
    flank_faces: list[int]
    failed_faces: list[int]
    face_thickness: dict
    face_cad_sign: dict                  # normale sortante = signe * getNormal
    face_curves: dict                    # face -> courbes du bord
    face_adjacency: list                 # [fa, fb, angle dièdre (deg)]
    thickness_zones: list[float]
    bends: list[dict]
    sharp_edges: list[dict]
    holes_kept: list[dict]
    holes_filled: list[dict]
    holes_fill_failed: list[dict]
    free_edge_length: float
    timings: dict = field(default_factory=dict)
    messages: list[str] = field(default_factory=list)
    # topologie virtuelle de la peau (occ/virtual.py) : modèle de maillage à contours simplifiés
    skin_brep: str = ""
    skin_face_map: dict = field(default_factory=dict)      # face du modèle de peau -> face de brep
    skin_curve_map: dict = field(default_factory=dict)     # courbe de brep -> courbe du modèle de peau
    skin_face_groups: dict = field(default_factory=dict)   # face de brep représentante -> faces fusionnées (tranches)
    skin_info: dict = field(default_factory=dict)
    # faces-lanières retirées de la peau (features.detect_sliver_seams) et coutures à faire au
    # maillage : dict(face, faces, a=[courbes], b=[courbes], width, length), numéros de brep
    seams: list = field(default_factory=list)
    sliver_faces: list = field(default_factory=list)
    # arêtes choisies par l'utilisateur (stepmesher pick) : courbes de brep à garder (lignes de
    # lâcher, projections comprises) / à supprimer du maillage ; info = comptes et messages
    kept_curves: list = field(default_factory=list)
    removed_curves: list = field(default_factory=list)
    user_edges: dict = field(default_factory=dict)
    # faces de la peau de référence à mailler en rangées régulières (choix de l'utilisateur),
    # numéros de brep
    regular_faces: list = field(default_factory=list)

    def to_json(self) -> dict:
        d = asdict(self)
        for k in ("face_thickness", "face_cad_sign", "face_curves", "skin_face_map", "skin_curve_map",
                  "skin_face_groups"):
            d[k] = {str(a): v for a, v in getattr(self, k).items()}
        return d

    @classmethod
    def from_json(cls, d: dict) -> "PartAnalysis":
        d = dict(d)
        d["face_thickness"] = {int(k): v for k, v in d["face_thickness"].items()}
        d["face_cad_sign"] = {int(k): v for k, v in d["face_cad_sign"].items()}
        d["face_curves"] = {int(k): v for k, v in d["face_curves"].items()}
        for k in ("skin_face_map", "skin_curve_map"):
            d[k] = {int(a): int(v) for a, v in (d.get(k) or {}).items()}
        d["skin_face_groups"] = {int(a): [int(t) for t in v] for a, v in (d.get("skin_face_groups") or {}).items()}
        return cls(**d)

    def save(self, path: Path):
        path.write_text(json.dumps(self.to_json(), indent=1, default=_json_default))

    @classmethod
    def load(cls, path: Path) -> "PartAnalysis":
        return cls.from_json(json.loads(Path(path).read_text()))


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    raise TypeError(type(o))


def cad_normal_signs(st: SurfTri, n_per_face: int = 3) -> dict[int, int]:
    """Signe liant la normale CAD gmsh (getNormal) à la normale sortante, par face."""
    signs = {}
    order = np.argsort(st.face, kind="stable")
    fs = st.face[order]
    starts = np.r_[0, np.nonzero(fs[1:] != fs[:-1])[0] + 1]
    ends = np.r_[starts[1:], len(fs)]
    for s, e in zip(starts, ends):
        f = int(fs[s])
        idx = order[s:e]
        idx = idx[np.argsort(-st.area[idx])[:n_per_face]]
        try:
            _, uv = gmsh.model.getClosestPoint(2, f, st.centroid[idx].ravel())
            n = np.array(gmsh.model.getNormal(f, uv)).reshape(-1, 3)
            v = float(np.sum(np.einsum("ij,ij->i", n, st.normal[idx])))
            signs[f] = 1 if v >= 0 else -1
        except Exception:  # noqa: BLE001
            signs[f] = 1
    return signs


def exact_dihedrals(adjacency: dict, face_curves: dict, signs: dict, max_mesh_angle: float = 45.0) -> dict:
    """Angle dièdre exact (normales CAD) le long de l'arête commune la plus longue.

    La triangulation d'analyse surestime l'angle aux raccords tangents (normales
    prises au centre de triangles grossiers) ; on corrige par la CAD pour les
    paires candidates (angle maillage < max_mesh_angle).
    """
    out = {}
    for (a, b), v in adjacency.items():
        if v["angle_deg"] >= max_mesh_angle:
            continue
        common = set(face_curves.get(a, ())) & set(face_curves.get(b, ()))
        if not common:
            continue
        try:
            c = max(common, key=lambda c: gmsh.model.occ.getMass(1, c))
            lo, hi = gmsh.model.getParametrizationBounds(1, c)
            us = lo[0] + (hi[0] - lo[0]) * np.array([0.2, 0.5, 0.8])
            pts = np.array(gmsh.model.getValue(1, c, us))
            ns = []
            for f in (a, b):
                _, uv = gmsh.model.getClosestPoint(2, f, pts)
                ns.append(np.array(gmsh.model.getNormal(f, uv)).reshape(-1, 3) * signs.get(f, 1))
            cosang = np.clip(np.einsum("ij,ij->i", ns[0], ns[1]), -1, 1)
            out[(a, b)] = float(np.degrees(np.arccos(cosang)).max())
        except Exception:  # noqa: BLE001 - on garde l'angle maillage
            pass
    return out


def refine_bends_cad(bends: list[dict], st: SurfTri) -> None:
    """Rayon exact (courbure principale CAD) et angle = aire / (longueur * rayon)."""
    for b in bends:
        radii, area = [], 0.0
        for f in b["faces"]:
            m = st.face == f
            if not m.any():
                continue
            area += float(st.area[m].sum())
            idx = np.nonzero(m)[0]
            idx = idx[np.argsort(-st.area[idx])[:3]]
            try:
                _, uv = gmsh.model.getClosestPoint(2, f, st.centroid[idx].ravel())
                k1, k2, _, _ = gmsh.model.getPrincipalCurvatures(f, uv)
                k = np.maximum(np.abs(np.asarray(k1)), np.abs(np.asarray(k2)))
                radii += [1.0 / x for x in k if x > 1e-9]
            except Exception:  # noqa: BLE001
                pass
        if radii and b["length"] > 0:
            R = float(np.median(radii))
            b["radius_mesh_estimate"] = b["radius"]
            b["radius"] = R
            b["angle_deg"] = float(min(np.degrees(area / (b["length"] * R)), 180.0))


def _face_areas_seq() -> list[float]:
    return [gmsh.model.occ.getMass(2, t) for _, t in gmsh.model.getEntities(2)]


def _analyze_current(cfg, diag_hint: float | None = None):
    a = cfg["analysis"]
    gs = geom_state()
    diag = diag_hint or aabb_diag()
    t0 = time.time()
    # taille plafonnée : 1 % de la diagonale = 110 mm sur une coque de 11 m (upper part_011) ->
    # rayons imprécis sur surface courbe (points ramenés de 1,4 mm sur la CAD, erreur de reprojection)
    size = diag * a["sample_size_frac"]
    if a.get("sample_size_max_mm", 0) > 0:
        size = min(size, float(a["sample_size_max_mm"]))
    st = build_analysis_mesh(size, a["sample_curvature"])
    t1 = time.time()
    t_est = 2 * gs.volume / max(gs.area, 1e-30)
    t_max = float(min(a["max_thickness_mm"], max(4 * t_est, 1e-3 * diag)))
    sk = analyze_skins(st, cfg, t_max)
    t2 = time.time()
    return st, sk, dict(triangulation=t1 - t0, rays=t2 - t1), t_max


def curve_polylines(eps: float = 0.01, curves=None) -> dict:
    """Polylignes (flèche < eps) des courbes du modèle gmsh courant."""
    from ..edgesel import adaptive_sample
    out = {}
    for c in (curves if curves is not None else [t for _, t in gmsh.model.getEntities(1)]):
        try:
            lo, hi = gmsh.model.getParametrizationBounds(1, c)
            _, X = adaptive_sample(
                lambda t, c=c: np.asarray(gmsh.model.getValue(1, c, np.asarray(t, float).tolist())).reshape(-1, 3),
                float(lo[0]), float(hi[0]), eps=eps)
            out[int(c)] = X
        except Exception:  # noqa: BLE001 - courbe dégénérée
            continue
    return out


def user_edges(cfg, msgs: list) -> dict:
    """Lignes choisies par l'utilisateur (`[edges] lines_file`, écrit par process._user_edges) ->
    courbes du modèle courant. Une courbe appartient à une ligne si tous ses points (hors 0,25 mm
    à chaque bout : sommets déplacés par le nettoyage) en sont à moins de match_tol_mm."""
    e = cfg.data.get("edges", {})
    lf = e.get("lines_file", "")
    if not lf or not Path(lf).exists():
        return {}
    from ..edgesel import match_curves
    d = json.loads(Path(lf).read_text())
    tol = float(e.get("match_tol_mm", 0.05))
    poly = curve_polylines()
    out = dict(kept_curves=set(), removed_curves=set())
    lost = dict(keep=0, remove=0)
    for action, key in (("keep", "kept_curves"), ("remove", "removed_curves")):
        for P in d.get(action, []):
            m = match_curves(np.asarray(P, float), poly, tol, end_skip=0.25)
            if not m["tags"]:
                lost[action] += 1
            out[key].update(m["tags"])
    both = out["kept_curves"] & out["removed_curves"]
    out["removed_curves"] -= both                 # garder l'emporte
    info = dict(kept=len(out["kept_curves"]), removed=len(out["removed_curves"]), lost=lost,
                conflicts=len(both))
    msgs.append(f"arêtes de l'utilisateur : {info['kept']} courbe(s) gardée(s), {info['removed']} à supprimer"
                + (f" ; introuvables : {lost['keep']} gardée(s), {lost['remove']} à supprimer"
                   if lost["keep"] or lost["remove"] else ""))
    return dict(kept_curves=sorted(out["kept_curves"]), removed_curves=sorted(out["removed_curves"]), user_edges=info)


def user_faces(cfg, st, ref_faces, opp_faces, t_max: float, diag: float, msgs: list) -> dict:
    """Faces « à mailler en rangées régulières » choisies par l'utilisateur (`regular_faces` du
    fichier des lignes : points pris sur chaque face) -> faces de la peau de RÉFÉRENCE (numéros de
    brep). Face cliquée sur l'autre peau : faces de référence d'en face (points rapprochés de la
    peau de référence à moins de 2 épaisseurs). Chant : ignoré (signalé)."""
    lf = cfg.data.get("edges", {}).get("lines_file", "")
    if not lf or not Path(lf).exists():
        return {}
    recs = json.loads(Path(lf).read_text()).get("regular_faces", [])
    if not recs:
        return {}
    from ..edgesel import match_faces
    ref, opp = set(int(f) for f in ref_faces), set(int(f) for f in opp_faces)
    tol = max(0.3, 2e-4 * diag)            # triangulation d'affichage vs triangulation d'analyse
    on_ref = np.isin(st.face, sorted(ref))
    out: set[int] = set()
    lost = chant = 0
    for P in recs:
        P = np.asarray(P, float).reshape(-1, 3)
        fs = set(match_faces(P, st.P, st.T, st.face, tol)["faces"])
        if fs & ref:
            out |= fs & ref
            continue
        if fs and not fs & opp:
            chant += 1
            continue
        m2 = match_faces(P, st.P, st.T[on_ref], st.face[on_ref], 2.0 * max(t_max, 0.1))
        if m2["faces"]:
            out |= set(m2["faces"])
        else:
            lost += 1
    msgs.append(f"faces régulières de l'utilisateur : {len(recs)} choisie(s) -> {len(out)} face(s) de peau"
                + (f" ; {chant} chant(s) ignoré(s)" if chant else "")
                + (f" ; {lost} introuvable(s)" if lost else ""))
    return dict(regular_faces=sorted(out))


def user_source_side(cfg, st, sk, diag: float, msgs: list) -> tuple[int, str] | None:
    """Côté source choisi par l'utilisateur (`source_faces` du fichier des lignes : points pris
    sur une face) : la peau qui porte cette face devient la peau de RÉFÉRENCE (maillée en quads,
    puis décalée selon la normale jusqu'à l'autre peau). None : choix automatique (rien de
    choisi, face introuvable ou sur un chant : signalé)."""
    lf = cfg.data.get("edges", {}).get("lines_file", "")
    if not lf or not Path(lf).exists():
        return None
    recs = json.loads(Path(lf).read_text()).get("source_faces", [])
    if not recs:
        return None
    from ..edgesel import match_faces
    tol = max(0.3, 2e-4 * diag)
    votes = {0: 0.0, 1: 0.0}
    chant = lost = 0
    for P in recs:
        m = match_faces(np.asarray(P, float).reshape(-1, 3), st.P, st.T, st.face, tol)
        if not m["faces"]:
            lost += 1
            continue
        on_skin = False
        for f, frac in m["faces"].items():
            sd = sk.side_of_face.get(int(f))
            if sd is not None:
                votes[int(sd)] += float(frac)
                on_skin = True
        if not on_skin:
            chant += 1
    if votes[0] == 0 and votes[1] == 0:
        msgs.append("face source de l'utilisateur " + ("sur un chant" if chant else "introuvable")
                    + " : choix automatique de la peau de référence")
        return None
    side = 0 if votes[0] >= votes[1] else 1
    if votes[0] and votes[1]:
        msgs.append("faces source de l'utilisateur sur les deux peaux : peau la plus désignée retenue")
    return side, "peau choisie par l'utilisateur (face source)"


def _mid_points(curves) -> list:
    pts = []
    for c in curves:
        try:
            lo, hi = gmsh.model.getParametrizationBounds(1, c)
            pts.append(list(gmsh.model.getValue(1, c, [0.5 * (lo[0] + hi[0])])))
        except Exception:  # noqa: BLE001
            continue
    return pts


def _virtual_skin(brep, workdir, cfg, ref_faces, flank_faces, face_curves, diag, msgs, h0: float = 0.0,
                  kept_curves=(), removed_curves=()) -> dict:
    """Topologie virtuelle de la peau (occ.virtual) : sommets parasites du contour supprimés
    dans un modèle de maillage à part. Renvoie les champs skin_* de PartAnalysis (vides si
    désactivé, sans effet ou si une courbe de peau n'a pas de correspondance)."""
    m = cfg["mesh"]
    if not m.get("virtual_topology", False) or not ref_faces:
        if removed_curves:
            msgs.append("arêtes à supprimer ignorées : topologie virtuelle désactivée ([mesh] virtual_topology)")
        return {}
    t0 = time.time()
    try:
        from ..occ.virtual import build_virtual_skin, skin_maps
        rf = [dict(tag=int(f), centre=list(gmsh.model.occ.getCenterOfMass(2, f)), area=gmsh.model.occ.getMass(2, f))
              for f in ref_faces]
        out = Path(workdir) / "skin_virtual.brep"
        max_slice = float(m.get("virtual_slices_max_frac", 0.4)) * h0 if m.get("virtual_slices", False) else 0.0
        r = build_virtual_skin(str(brep), rf, str(out), float(m.get("virtual_topology_max_edge_mm", 3.0)),
                               float(m.get("virtual_topology_max_turn_deg", 15.0)), max_slice,
                               float(m.get("virtual_slices_max_dev_mm", 0.05)),
                               protected_pts=_mid_points(kept_curves), removed_pts=_mid_points(removed_curves))
        groups = {int(k): [int(t) for t in v] for k, v in (r.get("groups") or {}).items()}
        user_groups = {int(k): [int(t) for t in v] for k, v in (r.get("user_groups") or {}).items()}
        info = dict(status=r["status"], merged={str(k): v for k, v in r["faces"].items()},
                    slice_groups={str(k): v for k, v in groups.items()},
                    user_groups={str(k): v for k, v in user_groups.items()}, messages=r["messages"][:10])
        # messages des arêtes de l'utilisateur : toujours au journal (faces réunies ou refus)
        for mm in r["messages"]:
            if mm.startswith(("faces ", "arête à supprimer", "arêtes à supprimer")) or "malgré l'arête" in mm:
                msgs.append("arêtes à supprimer : " + mm if not mm.startswith("arêtes à supprimer") else mm)
        if r["status"] != "done":
            if removed_curves:
                msgs.append(f"arêtes à supprimer sans effet : topologie virtuelle {r['status']}")
            return dict(skin_info=info)
        ref_curves = {c for f in ref_faces for c in face_curves.get(f, [])}
        # courbes entre deux tranches fusionnées (ou entre deux faces réunies par l'utilisateur) :
        # intérieures à la face virtuelle, sans correspondance
        inner = {c for g in groups.values() for c in ref_curves
                 if sum(c in face_curves.get(f, []) for f in g) >= 2}
        old = {}
        for c in ref_curves | {c for f in flank_faces for c in face_curves.get(f, [])}:
            lo, hi = gmsh.model.getParametrizationBounds(1, c)
            old[c] = np.array(gmsh.model.getValue(1, c, np.linspace(lo[0], hi[0], 7)[1:-1].tolist())).reshape(-1, 3).tolist()
        maps = skin_maps(str(out), rf, old, tol=0.05 + 1e-5 * diag, groups=groups)
        missing = sorted(ref_curves - inner - set(maps["curve_map"]))
        if missing:
            info.update(status="rejected", reason=f"courbes de peau sans correspondance : {missing[:10]}")
            if removed_curves:
                msgs.append("arêtes à supprimer sans effet : topologie virtuelle rejetée (" + info["reason"] + ")")
            return dict(skin_info=info)
        info["seconds"] = round(time.time() - t0, 2)
        n = sum(len(v) for v in r["faces"].values())
        msgs.append(f"topologie virtuelle : {n} courbe(s) fusionnée(s) sur {len(r['faces'])} face(s) de peau"
                    + (f", {sum(len(g) for g in groups.values())} faces fusionnées en {len(groups)}"
                       + (f" (dont {len(user_groups)} réunie(s) à travers des arêtes supprimées)" if user_groups else "")
                       if groups else ""))
        return dict(skin_brep=str(out), skin_face_map=maps["face_map"], skin_curve_map=maps["curve_map"],
                    skin_face_groups=groups, skin_info=info)
    except Exception as e:  # noqa: BLE001
        return dict(skin_info=dict(status="error", reason=f"{type(e).__name__}: {e}"[:300]))


def prepare_part(step_path: str | Path, workdir: str | Path, cfg, reference_skin: str | None = None) -> PartAnalysis:
    step_path, workdir = Path(step_path), Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    msgs: list[str] = []
    timings = {}
    T0 = time.time()
    ir = import_step(str(step_path), cfg)
    msgs += ir.messages
    timings["import"] = time.time() - T0
    inv = exact_invariants()
    ehash = exact_hash(inv)

    st, sk, tt, t_max = _analyze_current(cfg)
    timings.update({f"{k}_1": v for k, v in tt.items()})
    P_obb_w = st.area
    obb_center, axes, dims = obb(st.centroid, P_obb_w)
    diag = float(np.linalg.norm(dims))

    # --- trous : bouchage des petits trous ---
    t_med = sk.t_median if np.isfinite(sk.t_median) else 1.0
    holes = detect_holes(st, sk, t_med)
    thr = cfg.hole_threshold(diag)
    to_fill = [h for h in holes if h["is_hole"] and h["diameter"] <= thr]
    t0 = time.time()

    def reimport():
        gmsh.model.occ.remove(gmsh.model.occ.getEntities(), recursive=True)
        gmsh.model.occ.synchronize()
        import_step(str(step_path), cfg)   # même import + nettoyage qu'au départ

    filled, fill_failed, method = fill_holes(to_fill, reimport)
    if to_fill:
        msgs.append(f"{len(filled)} trou(s) bouché(s) par {method}" +
                    (f", {len(fill_failed)} en échec" if fill_failed else ""))
    timings["hole_filling"] = time.time() - t0
    holes_kept = [h for h in holes if h["is_hole"] and h not in to_fill]

    # --- géométrie préparée : écriture puis relecture (tags déterministes) ---
    brep = workdir / "prepared.brep"
    seq_before = _face_areas_seq()
    gmsh.write(str(brep))
    gmsh.model.occ.remove(gmsh.model.occ.getEntities(), recursive=True)
    gmsh.model.occ.synchronize()
    gmsh.model.occ.importShapes(str(brep))
    gmsh.model.occ.synchronize()
    seq_after = _face_areas_seq()
    same = (not filled) and len(seq_before) == len(seq_after) and np.allclose(seq_before, seq_after, rtol=1e-9)
    if not same:
        st, sk, tt, t_max = _analyze_current(cfg, diag_hint=None)
        timings.update({f"{k}_2": v for k, v in tt.items()})
        t_med = sk.t_median if np.isfinite(sk.t_median) else 1.0
        holes_now = detect_holes(st, sk, t_med)
        holes_kept = [h for h in holes_now if h["is_hole"]]
    # sinon : mêmes faces, mêmes tags -> l'analyse n°1 reste valable telle quelle

    cls = C.classify(sk, cfg, st=st, obb_center=obb_center, obb_axes=axes, obb_dims=dims)
    kind = cls["kind"]
    mode = reference_skin or cfg["mesh"]["reference_skin"]
    # choix de la peau : basé sur la classification d'épaisseur (constant/variable/massive),
    # pas sur le type "profile" (balayage) qui ne change pas ce choix pour l'instant
    us = None
    try:
        us = user_source_side(cfg, st, sk, diag, msgs)
    except Exception as e:  # noqa: BLE001 - la sélection ne doit jamais bloquer l'analyse
        msgs.append(f"face source de l'utilisateur : ignorée ({type(e).__name__}: {e})"[:200])
    if us is not None:
        ref, why = us
    else:
        ref, why = C.choose_reference_side(st, sk, cls.get("thickness_kind", kind), mode)
    ref_faces = sorted(f for f, s in sk.side_of_face.items() if s == ref)
    opp_faces = sorted(f for f, s in sk.side_of_face.items() if s != ref)
    ref_tri = np.isin(st.face, ref_faces) & sk.tri_anti & np.isfinite(sk.tri_t)
    zones = C.thickness_zones_weighted(sk.tri_t[ref_tri], st.area[ref_tri],
                                       cfg["analysis"]["constant_thickness_rel_tol"])
    face_curves = {f: sorted(abs(t) for _, t in gmsh.model.getBoundary([(2, f)], oriented=False))
                   for _, f in gmsh.model.getEntities(2)}
    signs = cad_normal_signs(st)
    t0 = time.time()
    for k, ang in exact_dihedrals(st.adjacency, face_curves, signs).items():
        st.adjacency[k] = dict(st.adjacency[k], angle_deg=ang, angle_mesh_deg=st.adjacency[k]["angle_deg"])
    timings["dihedrals"] = time.time() - t0
    bends, sharp = detect_bends(st, sk, ref, cfg)
    refine_bends_cad(bends, st)

    # faces-lanières (0,1 mm de large) de la peau de référence : retirées de la peau, leurs deux
    # grands bords seront cousus au maillage (upper part_002 / 004)
    seams, slivers = [], []
    try:
        seams, slivers = detect_sliver_seams(face_curves, ref_faces,
                                             float(cfg["mesh"].get("sliver_seam_max_width_mm", 0.0)))
    except Exception as e:  # noqa: BLE001
        msgs.append(f"faces-lanières : détection en échec ({type(e).__name__}: {e})"[:200])
    flank_faces = sorted(sk.flank_faces)
    if slivers:
        gone = set(slivers)
        ref_faces = [f for f in ref_faces if f not in gone]
        flank_faces = [f for f in flank_faces if f not in gone]
        for b in bends:
            b["faces"] = [f for f in b["faces"] if f not in gone]
        bends = [b for b in bends if b["faces"]]
        msgs.append(f"{len(slivers)} face(s)-lanière(s) de moins de "
                    f"{float(cfg['mesh']['sliver_seam_max_width_mm']):g} mm de large retirée(s) de la peau : "
                    f"{len(seams)} couture(s) au maillage")

    tri_file = workdir / "analysis_tri.npz"
    np.savez_compressed(tri_file, P=st.P, T=st.T, face=st.face, normal=st.normal, size=st.size,
                        area=st.area, centroid=st.centroid)

    min_bend_r = min((b["radius"] for b in bends), default=float("inf"))
    min_hole_d = min((h["diameter"] for h in holes_kept), default=float("inf"))
    fv = feature_vector(kind, cls, diag, dims, len(bends), len(holes_kept), min_bend_r, min_hole_d, len(zones))
    t_ref = cls.get("t_median") or t_med
    ue = {}
    try:
        ue = user_edges(cfg, msgs)
    except Exception as e:  # noqa: BLE001
        msgs.append(f"arêtes de l'utilisateur : correspondance en échec ({type(e).__name__}: {e})"[:200])
    try:
        ue.update(user_faces(cfg, st, ref_faces, opp_faces, float(cls.get("t_p90") or t_ref or 1.0), diag, msgs))
    except Exception as e:  # noqa: BLE001
        msgs.append(f"faces régulières de l'utilisateur : correspondance en échec ({type(e).__name__}: {e})"[:200])
    skin = _virtual_skin(brep, workdir, cfg, ref_faces, flank_faces, face_curves, diag, msgs,
                         cfg.target_size(diag, t_ref if t_ref and t_ref > 0 else 1.0),
                         ue.get("kept_curves", []), ue.get("removed_curves", []))
    timings["total"] = time.time() - T0
    return PartAnalysis(**skin, **ue, seams=seams, sliver_faces=slivers,
        source=str(step_path), brep=str(brep), tri_file=str(tri_file), import_info=dict(
            healing=ir.healing, raw=ir.raw.as_dict(), final=ir.final.as_dict()),
        invariants=inv, exact_hash=ehash, features=fv, diag=diag, obb_dims=[float(x) for x in dims],
        obb_axes=axes.tolist(), kind=kind, classification=cls, reference_side=ref, reference_reason=why,
        ref_faces=ref_faces, opp_faces=opp_faces, flank_faces=flank_faces,
        failed_faces=st.failed_faces, face_thickness={int(k): float(v) for k, v in sk.face_thickness.items()},
        face_cad_sign=signs, face_curves=face_curves,
        face_adjacency=[[int(a_), int(b_), float(v["angle_deg"])] for (a_, b_), v in st.adjacency.items()],
        thickness_zones=zones, bends=bends,
        sharp_edges=sharp, holes_kept=holes_kept, holes_filled=filled, holes_fill_failed=fill_failed,
        free_edge_length=free_edge_length(st, sk, ref), timings=timings, messages=msgs)
