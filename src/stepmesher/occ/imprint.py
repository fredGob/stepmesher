"""Arêtes gardées par l'utilisateur (`stepmesher pick`) : projection sur la peau d'en face et
découpe des faces, avant toute la suite du traitement (kernel OCP).

Cas type (lâchers de plis d'une pièce composite) : la face moule est lisse, les lâchers sont des
lignes de rampe sur l'AUTRE peau. Le maillage SC8R est construit sur une seule peau (celle de
référence, la moins découpée) puis décalé : sans découpe, les rangées d'éléments ignorent les
lâchers. Ici chaque arête gardée posée entre deux faces de peau est projetée (projection normale,
`BRepAlgo_NormalProjection`) sur les faces de la peau d'en face, trouvées par lancer de rayons à
travers l'épaisseur, puis imprimée (`BRepAlgoAPI_Splitter` : faces coupées, solide inchangé).
Quelle que soit la peau de référence retenue ensuite, la ligne existe sur les deux peaux.

Acceptée seulement si : nombre de solides inchangé, forme valide (si elle l'était), aire inchangée
(dA/A < 1e-5, intégration adaptative : une découpe ne change pas la surface). Sinon le STEP
d'entrée est gardé tel quel (message). Les segments projetés sont d'abord reliés en lignes
continues (sommets partagés) : coupés un à un, deux segments qui se touchent sur l'arête commune
de deux faces donnent un solide invalide.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..edgesel import EdgeSelection, adaptive_sample, match_curves, point_polyline_distance


@dataclass
class ImprintResult:
    status: str                           # "imprinted" | "unchanged" | "rejected" | "unavailable" | "error"
    path: str                             # STEP à utiliser ensuite
    messages: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    lines: list = field(default_factory=list)      # polylignes des lignes imprimées (projections)


def _s(obj, name):
    return getattr(obj, name + "_s") if hasattr(obj, name + "_s") else getattr(obj, name)


def _key(s) -> int:
    """Clé de hachage d'une forme compatible avec IsSame (TShape + Location, sans orientation)."""
    try:
        return int(s.HashCode(2147483647))
    except Exception:  # noqa: BLE001 - OCP récent : __hash__
        return hash(s)


class ShapeIndex:
    """Index de formes (IsSame) en O(1) : TopTools_IndexedMapOfShape a disparu de certaines
    versions d'OCP."""

    def __init__(self, shapes):
        self.shapes = list(shapes)
        self.buckets: dict[int, list[int]] = {}
        for i, s in enumerate(self.shapes):
            self.buckets.setdefault(_key(s), []).append(i)

    def find(self, s) -> int | None:
        for i in self.buckets.get(_key(s), ()):
            if self.shapes[i].IsSame(s):
                return i
        return None

    @staticmethod
    def unique(shapes) -> list:
        out, idx = [], {}
        for s in shapes:
            k = _key(s)
            if not any(out[i].IsSame(s) for i in idx.get(k, ())):
                idx.setdefault(k, []).append(len(out))
                out.append(s)
        return out


def imprint_kept_edges(src, out_path, selection: EdgeSelection, tol: float = 0.05, coincident_tol: float = 0.3,
                       max_area_change: float = 1e-5, band_cuts: bool = True,
                       band_max_width_ratio: float = 2.5) -> ImprintResult:
    src = str(src)
    keep = selection.by_action("keep")
    if not keep:
        return ImprintResult("unchanged", src, ["aucune arête à garder"])
    try:
        from OCP.BRep import BRep_Tool
        from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
        from OCP.BRepAlgo import BRepAlgo_NormalProjection
        from OCP.BRepBndLib import BRepBndLib
        from OCP.BRepCheck import BRepCheck_Analyzer
        from OCP.BRepGProp import BRepGProp
        from OCP.BRepLProp import BRepLProp_SLProps
        from OCP.Bnd import Bnd_Box
        from OCP.BRep import BRep_Builder
        from OCP.GeomAbs import GeomAbs_C2
        from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
        from OCP.GProp import GProp_GProps
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
        from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS, TopoDS_Compound
        from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
    except Exception as e:  # noqa: BLE001
        return ImprintResult("unavailable", src, [f"OCP indisponible ({type(e).__name__}: {e})"])

    msgs: list[str] = []
    face_of, edge_of = _s(TopoDS, "Face"), _s(TopoDS, "Edge")

    def explore(sh, kind):
        out, ex = [], TopExp_Explorer(sh, kind)
        while ex.More():
            out.append(ex.Current())
            ex.Next()
        return out

    unique = ShapeIndex.unique

    def props(sh, kind):
        g = GProp_GProps()
        _s(BRepGProp, {"v": "VolumeProperties", "s": "SurfaceProperties", "l": "LinearProperties"}[kind])(sh, g)
        return g.Mass()

    def area_exact(sh):
        # intégration ADAPTATIVE : l'intégration par défaut se trompe de 0,2 à 10 % sur les longues
        # faces BSpline (upper part_002 : volume 1,31e6 au lieu de 1,18e6 mm3), et l'erreur change
        # quand une face est coupée en deux
        g = GProp_GProps()
        _s(BRepGProp, "SurfaceProperties")(sh, g, 1e-3)   # 1e-3 : mêmes valeurs qu'à 1e-7, 3 fois plus rapide
        return g.Mass()

    def xyz(p):
        return np.array([p.X(), p.Y(), p.Z()])

    rd = STEPControl_Reader()
    if rd.ReadFile(src) != IFSelect_RetDone:
        return ImprintResult("error", src, ["lecture STEP impossible"])
    rd.TransferRoots()
    shape = rd.OneShape()
    solids = explore(shape, TopAbs_SOLID)
    n_solids0 = len(solids)
    if n_solids0 == 0:
        return ImprintResult("error", src, ["aucun solide dans le STEP"])
    t_est = 2 * props(shape, "v") / max(props(shape, "s"), 1e-30)   # épaisseur moyenne (ordre de grandeur)
    faces = unique([face_of(f) for f in explore(shape, TopAbs_FACE)])
    edges = unique([edge_of(e) for e in explore(shape, TopAbs_EDGE)])
    fidx, eidx = ShapeIndex(faces), ShapeIndex(edges)
    # arête -> faces adjacentes
    e2f: list[list[int]] = [[] for _ in edges]
    for fi, f in enumerate(faces):
        for e in explore(f, TopAbs_EDGE):
            ei = eidx.find(e)
            if ei is not None and fi not in e2f[ei]:
                e2f[ei].append(fi)

    # --- arêtes du STEP portées par chaque arête gardée (correspondance géométrique)
    rec_box = []
    for r in keep:
        R = r.array()
        rec_box.append((R.min(0) - 2 * tol, R.max(0) + 2 * tol))
    lo_all = np.min([b[0] for b in rec_box], 0)
    hi_all = np.max([b[1] for b in rec_box], 0)
    poly: dict[int, np.ndarray] = {}
    for ei, e in enumerate(edges):
        if _s(BRep_Tool, "Degenerated")(e):
            continue
        bb = Bnd_Box()
        _s(BRepBndLib, "Add")(e, bb)
        x0, y0, z0, x1, y1, z1 = bb.Get()
        if (np.array([x1, y1, z1]) < lo_all).any() or (np.array([x0, y0, z0]) > hi_all).any():
            continue
        c = BRepAdaptor_Curve(e)

        def ev(ts, c=c):
            return np.array([xyz(c.Value(float(t))) for t in ts])

        _, X = adaptive_sample(ev, c.FirstParameter(), c.LastParameter(), eps=0.01)
        poly[ei] = X
    sel_edges: list[int] = []
    not_found = 0
    for r in keep:
        m = match_curves(r.array(), poly, tol)
        if not m["tags"]:
            not_found += 1
        sel_edges += [t for t in m["tags"] if t not in sel_edges]
    stats = dict(records=len(keep), matched_edges=len(sel_edges), not_found=not_found)
    if not_found:
        msgs.append(f"{not_found} arête(s) gardée(s) introuvable(s) dans le STEP")

    # --- normales sortantes et faces d'en face (lancer de rayons à travers l'épaisseur)
    inter = IntCurvesFace_ShapeIntersector()
    inter.Load(shape, 1e-6)

    def outward_normal(f, p):
        surf = _s(BRep_Tool, "Surface")(f)
        pr = GeomAPI_ProjectPointOnSurf(p, surf)
        if pr.NbPoints() == 0:
            return None
        u, v = pr.LowerDistanceParameters()
        sl = BRepLProp_SLProps(BRepAdaptor_Surface(f), u, v, 1, 1e-7)
        if not sl.IsNormalDefined():
            return None
        n = sl.Normal()
        if f.Orientation() == TopAbs_REVERSED:
            n.Reverse()
        return np.array([n.X(), n.Y(), n.Z()])

    max_depth = max(4.0 * t_est, 3.0)
    projected, skipped_flank, skipped_present, failed = [], 0, 0, 0
    present: list[np.ndarray] = []          # projections déjà présentes sur la peau d'en face
    for ei in sel_edges:
        e = edges[ei]
        X = poly[ei]
        adj = e2f[ei]
        if len(adj) != 2:
            skipped_flank += 1
            continue
        # points d'échantillonnage le long de l'arête (bouts exclus : coins, chants)
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
        L = s[-1]
        n_s = int(min(400, max(8, L / max(0.5, 0.5 * t_est))))
        q = np.linspace(0.02 * L, 0.98 * L, n_s)
        Q = np.c_[np.interp(q, s, X[:, 0]), np.interp(q, s, X[:, 1]), np.interp(q, s, X[:, 2])]
        hits: dict[int, int] = {}
        cos_bad = 0
        for p in Q:
            ns = [outward_normal(faces[fi], gp_Pnt(*p)) for fi in adj]
            ns = [n for n in ns if n is not None]
            if not ns:
                continue
            n = np.mean(ns, axis=0)
            if np.linalg.norm(n) < 1e-6:
                continue
            n /= np.linalg.norm(n)
            # deux faces de peau voisines : quasi tangentes ; un chant fait un angle vif
            if len(ns) == 2 and float(np.dot(ns[0], ns[1])) < math.cos(math.radians(30)):
                cos_bad += 1
                continue
            inter.Perform(gp_Lin(gp_Pnt(*p), gp_Dir(*(-n))), 1e-4, max_depth)
            # premier impact hors des faces de départ (le rayon part de l'arête, posée sur elles)
            cand = sorted((inter.WParameter(i), i) for i in range(1, inter.NbPnt() + 1))
            fi_hit, w_hit = None, 0.0
            for w, i in cand:
                k = fidx.find(face_of(inter.Face(i)))
                if k is not None and k not in adj:
                    fi_hit, w_hit = k, w
                    break
            if fi_hit is None:
                continue
            nh = outward_normal(faces[fi_hit], gp_Pnt(*(p - w_hit * n)))
            if nh is None or float(np.dot(nh, n)) > -0.5:       # chant, pas la peau d'en face
                continue
            hits[fi_hit] = hits.get(fi_hit, 0) + 1
        if cos_bad > n_s // 2 or not hits:
            skipped_flank += 1
            continue
        target = [faces[fi] for fi in hits]
        # la ligne existe-t-elle déjà sur la peau d'en face (lâcher visible sur les deux peaux) ?
        exist = []
        for f in target:
            for g in explore(f, TopAbs_EDGE):
                gi = eidx.find(g)
                if gi is None:
                    continue
                if gi not in poly:
                    c = BRepAdaptor_Curve(edges[gi])

                    def ev(ts, c=c):
                        return np.array([xyz(c.Value(float(t))) for t in ts])

                    poly[gi] = adaptive_sample(ev, c.FirstParameter(), c.LastParameter(), eps=0.01)[1]
                exist.append(poly[gi])
        comp = TopoDS_Compound()
        bld = BRep_Builder()
        bld.MakeCompound(comp)
        for f in target:
            bld.Add(comp, f)
        proj = BRepAlgo_NormalProjection(comp)
        proj.Add(e)
        proj.SetParams(1e-5, 1e-3, GeomAbs_C2, 14, 16)
        proj.SetLimit(True)
        try:
            proj.Build()
        except Exception:  # noqa: BLE001
            failed += 1
            continue
        if not proj.IsDone():
            failed += 1
            continue
        pe = [edge_of(x) for x in explore(proj.Projection(), TopAbs_EDGE)]
        for x in pe:
            c = BRepAdaptor_Curve(x)

            def ev(ts, c=c):
                return np.array([xyz(c.Value(float(t))) for t in ts])

            P = adaptive_sample(ev, c.FirstParameter(), c.LastParameter(), eps=0.01)[1]
            if exist and min(point_polyline_distance(P, E).max() for E in exist) < coincident_tol:
                skipped_present += 1
                present.append(P)
                continue
            try:
                fc = face_of(proj.Couple(x))      # face portant la projection
            except Exception:  # noqa: BLE001
                fc = None
            projected.append((x, P, fc))
    stats.update(projected_edges=len(projected), skipped_not_skin=skipped_flank, already_present=skipped_present,
                 projection_failed=failed)
    if skipped_flank:
        msgs.append(f"{skipped_flank} arête(s) gardée(s) hors peau (chant, angle vif) : gardées telles quelles")
    if skipped_present:
        msgs.append(f"{skipped_present} projection(s) déjà présente(s) sur la peau d'en face")
    if failed:
        msgs.append(f"{failed} projection(s) en échec")
    valid0 = BRepCheck_Analyzer(shape).IsValid()
    stats["valid_before"] = bool(valid0)
    res, nf1 = shape, len(faces)
    if projected:
        # --- découpe : BRepFeat_SplitShape (arête posée sur SA face, de bord à bord) ; repli sur le
        # Splitter général (BOP) si une face n'a pas pu être coupée
        r1, info = _checked_split(shape, projected, ("feat", "splitter"), valid0, n_solids0, max_area_change)
        stats["tries"] = info["tries"]
        if r1 is None:
            return ImprintResult("rejected", src, msgs + ["découpe rejetée (" + " ; ".join(info["tries"]) + ")"],
                                 stats)
        res, nf1 = r1, info["n_faces"]
        stats.update(method=info["method"], n_faces_before=len(faces), n_faces_after=nf1, da_rel=info["da"],
                     valid=info["valid"])
        msgs.append(f"{len(projected)} ligne(s) projetée(s) et imprimée(s) sur la peau d'en face "
                    f"({len(faces)} -> {nf1} faces)")
    # --- bandes FERMÉES entre deux lignes (anneau à deux contours) : coupées en deux de part en part
    # pour être maillées en rangées régulières (une bande ouverte, bordée par le contour, est déjà
    # une lanière)
    n_bands = 0
    if band_cuts:
        lines = [r.array() for r in keep] + [P for _, P, _ in projected] + present
        try:
            cuts, n_bands, bmsg = _band_cuts(res, lines, tol, band_max_width_ratio)
        except Exception as e:  # noqa: BLE001
            cuts, bmsg = [], [f"bandes : {type(e).__name__}: {e}"[:200]]
        msgs += bmsg
        if cuts:
            r2, info = _checked_split(res, cuts, ("splitter", "feat"), BRepCheck_Analyzer(res).IsValid(),
                                      n_solids0, max_area_change)
            stats["band_tries"] = info["tries"]
            if r2 is None:
                msgs.append("coupe des bandes rejetée (" + " ; ".join(info["tries"]) + ") : bandes en maillage libre")
                n_bands = 0
            else:
                msgs.append(f"{n_bands} bande(s) fermée(s) entre lignes arrondies coupée(s) en deux ({nf1} -> "
                            f"{info['n_faces']} faces) : rangées régulières")
                res, nf1 = r2, info["n_faces"]
        stats["bands_cut"] = n_bands
    if not projected and not n_bands:
        return ImprintResult("unchanged", src, msgs + ["aucune ligne à imprimer"], stats)
    wr = STEPControl_Writer()
    wr.Transfer(res, STEPControl_AsIs)
    if wr.Write(str(out_path)) != IFSelect_RetDone:
        return ImprintResult("error", src, msgs + ["écriture STEP impossible"], stats)
    return ImprintResult("imprinted", str(out_path), msgs, stats,
                         lines=[np.round(P, 5).tolist() for _, P, _ in projected])


def _checked_split(shape, items, methods, valid0: bool, n_solids0: int, max_area_change: float):
    """Découpe de `shape` par items [(arête, polyligne, face)], acceptée si : nombre de solides
    inchangé, forme valide (si elle l'était), aire des faces coupées conservée (intégration
    adaptative), faces en plus. Renvoie (forme ou None, info)."""
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    face_of = _s(TopoDS, "Face")

    def explore(sh, kind):
        out, ex = [], TopExp_Explorer(sh, kind)
        while ex.More():
            out.append(ex.Current())
            ex.Next()
        return out

    def area_exact(sh):
        g = GProp_GProps()
        _s(BRepGProp, "SurfaceProperties")(sh, g, 1e-3)   # 1e-3 : mêmes valeurs qu'à 1e-7, 3 fois plus rapide
        return g.Mass()

    unique = ShapeIndex.unique
    nf0 = len(unique(explore(shape, TopAbs_FACE)))
    # contrôle d'aire limité aux faces coupées (intégration adaptative de toute la pièce : 40 s)
    targets = unique([f for _, _, f in items if f is not None])
    A0 = sum(area_exact(f) for f in targets)
    tries = []
    for method in methods:
        try:
            res, bld = _split(shape, items, method)
        except Exception as e:  # noqa: BLE001
            tries.append(f"{method} : {type(e).__name__}")
            continue
        if res is None:
            tries.append(f"{method} : échec")
            continue
        n_solids = len(explore(res, TopAbs_SOLID))
        valid = BRepCheck_Analyzer(res).IsValid()
        nf1 = len(unique(explore(res, TopAbs_FACE)))
        da = float("nan")
        if valid or not valid0:
            imgs = []
            for f in targets:
                mod = _shapes(bld.Modified(f))
                imgs += mod if mod else [f]
            da = abs(sum(area_exact(face_of(g)) for g in unique(imgs)) - A0) / max(A0, 1e-30)
        ok = n_solids == n_solids0 and (valid or not valid0) and da <= max_area_change and nf1 > nf0
        tries.append(f"{method} : solides {n_solids0}->{n_solids}, valide {valid0}->{valid}, dA/A {da:.1e}, "
                     f"faces {nf0}->{nf1}")
        if ok:
            return res, dict(tries=tries, method=method, n_faces=nf1, da=da, valid=bool(valid))
    return None, dict(tries=tries)


def _band_cuts(shape, lines, tol: float, max_width_ratio: float = 2.5):
    """Bandes fermées entre deux lignes de lâcher : faces à DEUX contours faits des seules lignes
    (gardées, projetées ou déjà présentes), de largeur à peu près constante (écart max / min de
    l'un à l'autre <= max_width_ratio). Deux coupes par bande, chaque coupe du point d'une ligne au
    point le plus proche de la suivante ; bandes emboîtées traitées de l'extérieur vers
    l'intérieur, la coupe d'une bande repartant du bout de celle de la bande qui l'entoure
    (colonnes alignées d'une ligne à l'autre). Première bande d'un emboîtement : coupes aux deux
    bouts de son grand axe. Lignes ARRONDIES seulement : une bande à coin vif (virage >= 30°, cadre
    rectangulaire) est déjà maillée en rangées par le maillage libre (onglets aux coins), et coupée
    elle devient irrégulière (essai sur un panneau à cadres : 0 -> 1,4 % de petits éléments).
    Renvoie ([(arête, polyligne, face)], nombre de bandes, messages)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepAlgo import BRepAlgo_NormalProjection
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.Bnd import Bnd_Box
    from OCP.GeomAbs import GeomAbs_C2, GeomAbs_Plane
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX, TopAbs_WIRE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Pnt
    face_of, edge_of, wire_of = _s(TopoDS, "Face"), _s(TopoDS, "Edge"), _s(TopoDS, "Wire")
    unique = ShapeIndex.unique

    def explore(sh, kind):
        out, ex = [], TopExp_Explorer(sh, kind)
        while ex.More():
            out.append(ex.Current())
            ex.Next()
        return out

    def xyz(p):
        return np.array([p.X(), p.Y(), p.Z()])

    lines = [np.asarray(L, float) for L in lines if len(L) >= 2]
    if not lines:
        return [], 0, []
    boxes = [(L.min(0) - 2 * tol, L.max(0) + 2 * tol) for L in lines]
    samp: dict[int, np.ndarray] = {}

    def sample(e):
        k = _key(e)
        if k not in samp:
            c = BRepAdaptor_Curve(edge_of(e))

            def ev(ts, c=c):
                return np.array([xyz(c.Value(float(t))) for t in ts])

            samp[k] = adaptive_sample(ev, c.FirstParameter(), c.LastParameter(), eps=0.01)[1]
        return samp[k]

    def on_line(e):
        X = sample(e)
        X = X[np.linspace(0, len(X) - 1, min(len(X), 15)).astype(int)]
        lo, hi = X.min(0), X.max(0)
        for L, (a, b) in zip(lines, boxes):
            if (lo < a).any() or (hi > b).any():
                continue
            if point_polyline_distance(X, L).max() < tol:
                return True
        return False

    def dist_to_wire(P, wire_edges):
        return np.min([point_polyline_distance(P, sample(e)) for e in wire_edges], axis=0)

    def diag(sh):
        b = Bnd_Box()
        _s(BRepBndLib, "Add")(sh, b)
        x0, y0, z0, x1, y1, z1 = b.Get()
        return float(np.linalg.norm([x1 - x0, y1 - y0, z1 - z0]))

    def sharp_turn(wire, edges, min_turn_deg: float = 30.0):
        """Plus fort virage (deg) aux sommets de la ligne s'il atteint min_turn_deg (coin vif),
        sinon 0."""
        worst = 0.0
        for v in explore(wire, TopAbs_VERTEX):
            V = xyz(_s(BRep_Tool, "Pnt")(_s(TopoDS, "Vertex")(v)))
            dirs = []
            for e in edges:
                X = sample(e)
                if len(X) < 2:
                    continue
                if np.linalg.norm(X[0] - V) < tol:
                    dirs.append(X[1] - X[0])
                elif np.linalg.norm(X[-1] - V) < tol:
                    dirs.append(X[-2] - X[-1])
            if len(dirs) != 2:
                continue
            a, b_ = (d / max(np.linalg.norm(d), 1e-300) for d in dirs)
            turn = 180.0 - math.degrees(math.acos(float(np.clip(a @ b_, -1.0, 1.0))))
            worst = max(worst, turn)
        return worst if worst >= min_turn_deg else 0.0

    msgs: list[str] = []
    bands = []
    n_sharp = 0
    for f in unique([face_of(x) for x in explore(shape, TopAbs_FACE)]):
        ws = unique([wire_of(w) for w in explore(f, TopAbs_WIRE)])
        if len(ws) != 2:
            continue
        we = [unique([edge_of(e) for e in explore(w, TopAbs_EDGE)]) for w in ws]
        if not all(on_line(e) for es in we for e in es):
            continue
        if diag(ws[1]) > diag(ws[0]):
            ws, we = ws[::-1], we[::-1]
        sharp = max(sharp_turn(ws[0], we[0]), sharp_turn(ws[1], we[1]))
        if sharp:
            # cadre à coins vifs : le maillage libre y fait déjà des rangées avec des onglets
            # aux coins ; coupé (en onglet ou non), il devient irrégulier
            n_sharp += 1
            continue
        Po = np.vstack([sample(e) for e in we[0]])
        d = dist_to_wire(Po, we[1])
        if d.min() <= 1e-6 or d.max() > max_width_ratio * d.min():
            msgs.append(f"bande entre lignes de largeur trop variable ({d.min():.1f} à {d.max():.1f} mm) : "
                        "maillage libre")
            continue
        bands.append(dict(face=f, outer=ws[0], inner=ws[1], eo=we[0], ei=we[1], Po=Po, width=float(np.median(d)),
                          ko=frozenset(_key(e) for e in we[0]), ki=frozenset(_key(e) for e in we[1])))
    if n_sharp:
        msgs.append(f"{n_sharp} bande(s) entre lignes à coins vifs laissée(s) en maillage libre (rangées "
                    "et onglets déjà réguliers)")
    if not bands:
        return [], 0, msgs
    parent = {}
    for i, b in enumerate(bands):
        for j, a in enumerate(bands):
            if i != j and b["ko"] == a["ki"]:
                parent[i] = j
    children: dict[int, list[int]] = {}
    for i, j in parent.items():
        children.setdefault(j, []).append(i)

    def snap(P, wire, r):
        V = [xyz(_s(BRep_Tool, "Pnt")(_s(TopoDS, "Vertex")(v))) for v in explore(wire, TopAbs_VERTEX)]
        if V:
            dv = np.linalg.norm(np.asarray(V) - P, axis=1)
            k = int(np.argmin(dv))
            if dv[k] < r:
                return np.asarray(V[k])
        return P

    cuts = []
    ends: dict[int, list] = {}
    order = [i for i in range(len(bands)) if i not in parent]
    k = 0
    while k < len(order):
        i = order[k]
        k += 1
        b = bands[i]
        w = b["width"]
        if i in parent and parent[i] in ends:
            starts = ends[parent[i]]
        else:
            # deux bouts du grand axe de la ligne extérieure
            Po = b["Po"]
            c = Po.mean(0)
            _, _, vt = np.linalg.svd(Po - c, full_matrices=False)
            t = (Po - c) @ vt[0]
            starts = [snap(Po[int(np.argmax(t))], b["outer"], 0.25 * w),
                      snap(Po[int(np.argmin(t))], b["outer"], 0.25 * w)]
        plane = BRepAdaptor_Surface(b["face"]).GetType() == GeomAbs_Plane
        ends[i] = []
        for P in starts:
            dd = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*P)).Vertex(), b["inner"])
            if not dd.IsDone() or dd.NbSolution() == 0:
                raise RuntimeError("point le plus proche")
            Q = snap(xyz(dd.PointOnShape2(1)), b["inner"], 0.25 * w)
            ends[i].append(Q)
            me = BRepBuilderAPI_MakeEdge(gp_Pnt(*P), gp_Pnt(*Q))
            if not me.IsDone():
                raise RuntimeError("coupe")
            seg = me.Edge()
            if plane:
                cuts.append((seg, np.vstack([P, Q]), b["face"]))
                continue
            proj = BRepAlgo_NormalProjection(b["face"])
            proj.Add(seg)
            proj.SetParams(1e-5, 1e-3, GeomAbs_C2, 14, 16)
            proj.SetLimit(True)
            proj.Build()
            if not proj.IsDone():
                raise RuntimeError("projection de la coupe")
            for x in explore(proj.Projection(), TopAbs_EDGE):
                cuts.append((edge_of(x), sample(edge_of(x)), b["face"]))
        order += children.get(i, [])
    return cuts, len(bands), msgs


def _shapes(lst) -> list:
    """Éléments d'une TopTools_ListOfShape (itérable ou non selon la version d'OCP)."""
    try:
        return list(lst)
    except TypeError:
        from OCP.TopTools import TopTools_ListIteratorOfListOfShape
        out, it = [], TopTools_ListIteratorOfListOfShape(lst)
        while it.More():
            out.append(it.Value())
            it.Next()
        return out


def _split(shape, projected, method: str):
    """Coupe les faces de `shape` par les arêtes projetées [(arête, polyligne, face)].
    Retourne (forme, constructeur) ; (None, None) en échec."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
    from OCP.BRepFeat import BRepFeat_SplitShape
    from OCP.TopTools import TopTools_ListOfShape
    if method == "feat":
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
        from OCP.TopAbs import TopAbs_EDGE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS
        from OCP.TopTools import TopTools_HSequenceOfShape
        if any(f is None for _, _, f in projected):
            return None, None
        # segments reliés en lignes (sommets communs), puis chacun rendu à sa face par son milieu
        seq, wires = TopTools_HSequenceOfShape(), TopTools_HSequenceOfShape()
        for x, _, _ in projected:
            seq.Append(x)
        _s(ShapeAnalysis_FreeBounds, "ConnectEdgesToWires")(seq, 1e-4, False, wires)

        def mid(e):
            c = BRepAdaptor_Curve(e)
            p = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
            return np.array([p.X(), p.Y(), p.Z()])

        mids = np.array([mid(x) for x, _, _ in projected])
        sp = BRepFeat_SplitShape(shape)
        n = 0
        for i in range(1, wires.Length() + 1):
            ex = TopExp_Explorer(wires.Value(i), TopAbs_EDGE)
            while ex.More():
                e = _s(TopoDS, "Edge")(ex.Current())
                k = int(np.argmin(np.linalg.norm(mids - mid(e), axis=1)))
                sp.Add(e, projected[k][2])
                n += 1
                ex.Next()
        if n != len(projected):
            return None, None
        sp.Build()
        return (sp.Shape(), sp) if sp.IsDone() else (None, None)
    sp = BRepAlgoAPI_Splitter()
    args, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
    args.Append(shape)
    for x, _, _ in projected:
        tools.Append(x)
    sp.SetArguments(args)
    sp.SetTools(tools)
    sp.SetNonDestructive(True)
    sp.Build()
    return (sp.Shape(), sp) if sp.IsDone() else (None, None)


def imprint_job(src: str, out_path: str, out_json: str, selection: str, **kw) -> None:
    """Point d'entrée en sous-processus (spawn) : écrit le résultat en JSON."""
    import json
    sel = EdgeSelection.load(selection)
    try:
        r = imprint_kept_edges(src, out_path, sel, **kw)
        d = dict(status=r.status, path=r.path, messages=r.messages, stats=r.stats, lines=r.lines)
    except Exception as e:  # noqa: BLE001
        d = dict(status="error", path=src, messages=[f"{type(e).__name__}: {e}"[:300]], stats={})
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(d, f, default=float)
