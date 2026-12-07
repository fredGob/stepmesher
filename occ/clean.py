"""Nettoyage geometrique du STEP via OpenCASCADE (OCP) avant maillage.

Effondre les micro-aretes (slivers d'export CATIA) qui imposeraient des elements
ecrases, tout en preservant un solide valide. Outil : `ShapeFix_Wireframe.FixSmallEdges`,
qui fusionne les petites aretes sur TOUTE la forme de facon coherente (contexte de
partage global) — la ou un healing par contour, un defeaturing ou `UnifySameDomain`
cassent le solide ou n'ont aucun effet sur ces slivers.

Le module est optionnel : si OCP n'est pas installe, `clean_step` renvoie l'etat
`unavailable` et le pipeline continue sur la geometrie brute.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CleanResult:
    status: str                        # cleaned | unchanged | rejected | unavailable | error
    path: str                          # chemin STEP a utiliser en aval (nettoye ou source)
    messages: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def clean_step(src, out_path, precision: float = 0.05, max_tolerance: float | None = None,
               drop_small: bool = True, limit_angle: float = -1.0,
               max_volume_change: float = 5e-3, require_valid: bool = True,
               fillet_max_arc: float = 0.0, facet_max_width: float = 0.0,
               facet_time_s: float = 60.0) -> CleanResult:
    """Nettoie `src` (effondrement des aretes < `precision` mm) et ecrit le resultat
    dans `out_path` s'il est accepte. Accepte seulement si le nombre de solides est
    inchange, le volume varie de moins de `max_volume_change` et (si `require_valid`)
    la forme reste valide. Sinon renvoie la geometrie brute (`src`).

    `fillet_max_arc` > 0 : supprime d'abord les micro-congés de CHANT (face cylindrique
    d'arc <= fillet_max_arc mm dont la hauteur vaut ~l'épaisseur de la tôle) par
    `BRepAlgoAPI_Defeaturing` : les deux chants voisins se prolongent. Leur arc sur la peau
    imposait deux sommets rapprochés -> amas d'éléments minuscules (part_025).
    `facet_max_width` > 0 : idem pour les facettes de chant quelconques (4 arêtes : 2 ~ t,
    2 <= facet_max_width mm), une par une si la suppression groupée casse le solide."""
    src = str(src)
    try:
        from OCP.STEPControl import STEPControl_Reader, STEPControl_Writer, STEPControl_AsIs
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.ShapeFix import ShapeFix_Wireframe
        from OCP.GProp import GProp_GProps
        from OCP.BRepGProp import BRepGProp
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_SOLID
        from OCP.TopoDS import TopoDS
        from OCP.BRep import BRep_Tool
        from OCP.BRepCheck import BRepCheck_Analyzer
    except Exception as e:  # noqa: BLE001 - OCP absent : nettoyage simplement desactive
        return CleanResult("unavailable", src, [f"OCP indisponible ({type(e).__name__})"])
    # `TopTools_IndexedMapOfShape` a disparu de certaines versions d'OCP ; le comptage
    # passe alors par TopExp_Explorer (API stable) avec dé-duplication par hash de shape.
    try:
        from OCP.TopExp import TopExp
        from OCP.TopTools import TopTools_IndexedMapOfShape
    except Exception:  # noqa: BLE001
        TopExp = TopTools_IndexedMapOfShape = None

    if max_tolerance is None:
        max_tolerance = precision

    # Les méthodes statiques d'OCP sont exposées avec ou sans suffixe `_s` selon la
    # version (`TopoDS.Edge_s` vs `TopoDS.Edge`) : on sélectionne celle qui existe.
    def _s(obj, name):
        return getattr(obj, name + "_s") if hasattr(obj, name + "_s") else getattr(obj, name)

    _edge_of = _s(TopoDS, "Edge")
    _degenerated = _s(BRep_Tool, "Degenerated")
    _lin_props = _s(BRepGProp, "LinearProperties")
    _vol_props = _s(BRepGProp, "VolumeProperties")
    _map_shapes = _s(TopExp, "MapShapes") if TopExp is not None else None

    def _iter_kind(shape, kind):
        """Sous-shapes uniques de type `kind` (arête partagée comptée une fois)."""
        if TopTools_IndexedMapOfShape is not None:
            m = TopTools_IndexedMapOfShape()
            _map_shapes(shape, kind, m)
            for i in range(1, m.Extent() + 1):
                yield m.FindKey(i)
            return
        seen = {}
        ex = TopExp_Explorer(shape, kind)
        while ex.More():
            e = ex.Current()
            seen.setdefault(hash(e), e)   # Explorer visite 2x les arêtes partagées
            ex.Next()
        yield from seen.values()

    def _count_kind(shape, kind):
        return sum(1 for _ in _iter_kind(shape, kind))

    def _volume(shape):
        g = GProp_GProps()
        _vol_props(shape, g)
        return g.Mass()

    def _small(shape):
        n = 0
        for s in _iter_kind(shape, TopAbs_EDGE):
            e = _edge_of(s)
            if _degenerated(e):
                continue
            g = GProp_GProps()
            _lin_props(e, g)
            if g.Mass() < precision:
                n += 1
        return n

    try:
        r = STEPControl_Reader()
        if r.ReadFile(src) != IFSelect_RetDone:
            return CleanResult("error", src, ["lecture STEP echouee"])
        r.TransferRoots()
        shape = r.OneShape()
    except Exception as e:  # noqa: BLE001
        return CleanResult("error", src, [f"lecture OCP : {type(e).__name__}"])

    n_solids0 = _count_kind(shape, TopAbs_SOLID)
    if n_solids0 == 0:
        return CleanResult("unchanged", src, ["aucun solide : nettoyage OCP ignore (couture gmsh)"])
    messages, fil_stats = [], {}
    if fillet_max_arc > 0 or facet_max_width > 0:
        shape1, fil_msg, fil_stats = _defeature_chant_fillets(
            shape, fillet_max_arc, max_volume_change, require_valid, n_solids0, _iter_kind,
            _count_kind, _volume, facet_max_width, facet_time_s)
        if fil_msg:
            messages.append(fil_msg)
        shape = shape1
    n_fil = int(fil_stats.get("removed", 0))
    n_small0 = _small(shape)
    if n_small0 == 0:
        if n_fil:
            return _write(shape, out_path, src, messages, dict(n_solids=n_solids0, n_small=0, **fil_stats))
        return CleanResult("unchanged", src, messages + [f"aucune arete < {precision} mm"],
                           dict(n_solids=n_solids0, n_small=0, **fil_stats))
    v0 = _volume(shape)

    try:
        sfw = ShapeFix_Wireframe(shape)
        sfw.SetPrecision(precision)
        sfw.SetMaxTolerance(max_tolerance)
        sfw.SetLimitAngle(limit_angle)      # -1 : pas de limite d'angle (fusionne non-tangentes)
        sfw.ModeDropSmallEdges = bool(drop_small)
        sfw.FixSmallEdges()
        sfw.FixWireGaps()
        cleaned = sfw.Shape()
    except Exception as e:  # noqa: BLE001
        return CleanResult("error", src, [f"ShapeFix_Wireframe : {type(e).__name__}"],
                           dict(n_solids=n_solids0, n_small=n_small0))

    n_solids1 = _count_kind(cleaned, TopAbs_SOLID)
    n_small1 = _small(cleaned)
    dv = abs(_volume(cleaned) - v0) / max(abs(v0), 1e-30)
    valid = bool(BRepCheck_Analyzer(cleaned).IsValid())
    stats = dict(n_solids=n_solids1, n_small_before=n_small0, n_small_after=n_small1,
                 dv_rel=dv, valid=valid, precision=precision, **fil_stats)

    reject = None
    if n_solids1 != n_solids0:
        reject = f"solides {n_solids0} -> {n_solids1} : nettoyage OCP rejete"
    elif dv > max_volume_change:
        reject = f"dV/V = {dv:.1e} > {max_volume_change:.0e} : nettoyage OCP rejete"
    elif require_valid and not valid:
        reject = "forme invalide apres nettoyage : rejete"
    elif n_small1 >= n_small0:
        reject = f"aucune reduction ({n_small0} -> {n_small1})"
    if reject:
        # micro-arêtes non traitées, mais la suppression des micro-congés reste acquise
        if n_fil:
            return _write(shape, out_path, src, messages + [reject], stats)
        return CleanResult("unchanged" if reject.startswith("aucune") else "rejected", src,
                           messages + [reject], stats)
    return _write(cleaned, out_path, src,
                  messages + [f"micro-aretes < {precision} mm : {n_small0} -> {n_small1}, "
                              f"dV/V = {dv:.1e}, solides = {n_solids1}, valide = {valid}"], stats)


def _write(shape, out_path, src, messages, stats) -> CleanResult:
    from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
    try:
        w = STEPControl_Writer()
        w.Transfer(shape, STEPControl_AsIs)
        w.Write(str(out_path))
    except Exception as e:  # noqa: BLE001
        return CleanResult("error", src, messages + [f"ecriture STEP : {type(e).__name__}"], stats)
    return CleanResult("cleaned", str(out_path), messages, stats)


def _defeature_chant_fillets(shape, max_arc, max_volume_change, require_valid, n_solids0,
                             iter_kind, count_kind, volume, facet_max_width: float = 0.0,
                             time_budget_s: float = 60.0):
    """Supprime les micro-congés de chant et les facettes de chant. Renvoie (forme, message,
    stats) ; forme d'entrée inchangée si rien à faire ou si le résultat est rejeté.

    Candidates (chant = face reliant les deux peaux, hauteur ~ épaisseur t) :
    - micro-congé : cylindre d'arc <= max_arc, hauteur 0,7-1,5 t ;
    - facette (si facet_max_width > 0) : face quelconque à 4 arêtes, 2 de longueur ~ t
      (0,6-1,6 t) et 2 <= facet_max_width (ses arêtes sur les peaux). Ses deux sommets
      rapprochés sur la peau imposaient deux nœuds -> rosace d'éléments minuscules
      (part_004, 014, 015). Les chants voisins se prolongent.
    Toutes d'un coup ; si le résultat est rejeté (solide invalide, fréquent près d'un coin),
    une par une dans la limite de time_budget_s (4 sur 6 à 8 sur 11 réussissent)."""
    import time
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Defeaturing
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepTools import BRepTools
    from OCP.BRep import BRep_Tool
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID
    from OCP.TopoDS import TopoDS

    def _s(obj, name):
        return getattr(obj, name + "_s") if hasattr(obj, name + "_s") else getattr(obj, name)

    face_of, edge_of, uv_bounds = _s(TopoDS, "Face"), _s(TopoDS, "Edge"), _s(BRepTools, "UVBounds")
    surf_props, lin_props = _s(BRepGProp, "SurfaceProperties"), _s(BRepGProp, "LinearProperties")
    degenerated = _s(BRep_Tool, "Degenerated")

    def area(sh):
        g = GProp_GProps()
        surf_props(sh, g)
        return g.Mass()

    def length(e):
        g = GProp_GProps()
        lin_props(e, g)
        return g.Mass()

    def centre(f):
        g = GProp_GProps()
        surf_props(f, g)
        c = g.CentreOfMass()
        return round(c.X(), 3), round(c.Y(), 3), round(c.Z(), 3)

    v0 = volume(shape)
    t_est = 2.0 * v0 / max(area(shape), 1e-30)    # épaisseur d'une tôle ~ 2V/A
    # une suppression près d'un coin (plusieurs facettes voisines) peut laisser des arêtes de
    # 0,05-0,3 mm (part_014 : 10 arêtes créées) : pire que la facette -> refusée
    tiny = 0.25 * t_est

    def n_tiny(sh):
        return sum(1 for e in iter_kind(sh, TopAbs_EDGE)
                   if not degenerated(edge_of(e)) and length(edge_of(e)) < tiny)

    def candidates(sh):
        out = []
        for fs in iter_kind(sh, TopAbs_FACE):
            f = face_of(fs)
            try:
                ad = BRepAdaptor_Surface(f)
                if ad.GetType() == GeomAbs_Cylinder:
                    umin, umax, vmin, vmax = uv_bounds(f)
                    arc = ad.Cylinder().Radius() * abs(umax - umin)
                    height = abs(vmax - vmin)
                    # chant : hauteur (génératrice) ~ épaisseur ; arc court
                    if arc <= max_arc and 0.7 * t_est <= height <= 1.5 * t_est:
                        out.append(("congé", f))
                        continue
                if facet_max_width <= 0:
                    continue
                L = sorted(length(edge_of(e)) for e in iter_kind(f, TopAbs_EDGE)
                           if not degenerated(edge_of(e)))
            except Exception:  # noqa: BLE001
                continue
            if len(L) != 4:
                continue

            def is_t(x):
                return 0.6 * t_est <= x <= 1.6 * t_est
            # arêtes de peau courtes + hauteurs ~ t (dans un sens ou dans l'autre)
            if (L[1] <= facet_max_width and is_t(L[2]) and is_t(L[3]) and L[1] < 0.9 * L[2]) or \
                    (is_t(L[0]) and is_t(L[1]) and L[3] <= facet_max_width):
                out.append(("facette", f))
        return out

    def defeature(sh, faces):
        """Forme sans `faces`, ou None si échec / rejet (solides, volume, validité, aucune face retirée).

        Garde-fous locaux : l'écart de volume doit rester de l'ordre de celui des facettes
        (<= 3 x aire x t ; part_018 upper : 8 facettes de <= 3 mm, dV/V 1,6e-3, chants voisins
        prolongés de travers -> hexa retournés) ; au plus 3 faces disparues par face demandée
        (un micro-congé entre deux chants de même surface en retire 3 : légitime, part_037)."""
        try:
            d = BRepAlgoAPI_Defeaturing()
            d.SetShape(sh)
            for f in faces:
                d.AddFaceToRemove(f)
            d.SetRunParallel(False)
            d.Build()
            if not d.IsDone():
                return None
            out = d.Shape()
        except Exception:  # noqa: BLE001
            return None
        dv = abs(volume(out) - v0) / max(abs(v0), 1e-30)
        n_before, n_after = count_kind(sh, TopAbs_FACE), count_kind(out, TopAbs_FACE)
        dv_local = abs(volume(out) - volume(sh))
        dv_bound = 3.0 * t_est * sum(area(f) for f in faces) + 1e-9 * abs(v0)
        if count_kind(out, TopAbs_SOLID) != n_solids0 or dv > max_volume_change or \
                n_after >= n_before or n_before - n_after > 3 * len(faces) + 1 or dv_local > dv_bound or \
                n_tiny(out) > n_tiny(sh) or \
                (require_valid and not BRepCheck_Analyzer(out).IsValid()):
            return None
        return out

    cands = candidates(shape)
    n_fil = sum(1 for k, _ in cands if k == "congé")
    stats = dict(chant_fillets_found=n_fil, chant_facets_found=len(cands) - n_fil, removed=0)
    if not cands:
        return shape, "", stats
    T0 = time.time()
    n_faces0 = count_kind(shape, TopAbs_FACE)
    out = defeature(shape, [f for _, f in cands])
    mode = "toutes"
    if out is None:
        # une par une (re-détection après chaque succès : les faces sont reconstruites)
        mode, cur, tried = "une par une", shape, set()
        while time.time() - T0 < time_budget_s:
            progress = False
            for _, f in candidates(cur):
                key = centre(f)
                if key in tried:
                    continue
                tried.add(key)
                o = defeature(cur, [f])
                if o is not None:
                    cur, progress = o, True
                    break
                if time.time() - T0 >= time_budget_s:
                    break
            if not progress:
                break
        out = cur if count_kind(cur, TopAbs_FACE) < n_faces0 else None
    if out is None:
        return shape, f"chants : suppression en échec ({n_fil} congés, {len(cands) - n_fil} facettes)", stats
    dv = abs(volume(out) - v0) / max(abs(v0), 1e-30)
    removed = n_faces0 - count_kind(out, TopAbs_FACE)
    stats.update(removed=removed, fillet_dv_rel=dv, chant_mode=mode, chant_time_s=round(time.time() - T0, 1))
    return out, (f"micro-congés/facettes de chant supprimés : {removed} faces sur {len(cands)} candidates "
                 f"({n_fil} congés arc <= {max_arc} mm, {len(cands) - n_fil} facettes <= {facet_max_width} mm ; "
                 f"{mode}, {time.time() - T0:.1f} s, dV/V = {dv:.1e})"), stats


def clean_step_job(src: str, out_path: str, out_json: str, **kw) -> None:
    """clean_step en sous-processus (strategy.runner.run_isolated) : un seul appel
    BRepAlgoAPI_Defeaturing peut durer plusieurs minutes (part_018 upper : 334 s)."""
    import json
    r = clean_step(src, out_path, **kw)
    Path(out_json).write_text(json.dumps(dict(status=r.status, path=r.path, messages=r.messages,
                                              stats=r.stats), default=str))


def absorb_strips(src, out_path, max_width: float = 0.6, tangent_deg: float = 3.0,
                  max_volume_change: float = 1e-3, max_iter: int = 50, micro_edge_mm: float = 1.0) -> CleanResult:
    """Supprime les faces-lanières (largeur moyenne 2A/P < max_width, longueur > 5 x largeur)
    en les absorbant dans leur voisine TANGENTE : une seule face, sur la surface de la voisine,
    bordée par les arêtes des deux faces hors arête commune ; les autres faces sont intactes.

    Cas type (ferrures V5311419700000) : plat de 0,46 mm x 30 mm tangent à un congé R4 d'un côté,
    pli de 22° de l'autre -> bande de tétras minuscules. Écart de forme ~ w²/2R (0,026 mm).
    `BRepAlgoAPI_Defeaturing` et `ShapeFix_FixSmallFace` n'y font rien ; `UnifySameDomain` sur
    toute la forme casse des faces voisines (aires négatives).
    stats["micro_vertices"] : sommets CAO des arêtes < micro_edge_mm et des faces étroites
    restantes (tétras qui s'y appuient = imposés par la géométrie)."""
    src = str(src)
    try:
        from OCP.BRep import BRep_Tool
        from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy, BRepBuilderAPI_MakeFace
        from OCP.BRepCheck import BRepCheck_Analyzer
        from OCP.BRepGProp import BRepGProp
        from OCP.BRepLProp import BRepLProp_SLProps
        from OCP.BRepTools import BRepTools_ReShape
        from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
        from OCP.GProp import GProp_GProps
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
        from OCP.ShapeFix import ShapeFix_Face
        from OCP.STEPControl import STEPControl_Reader
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_SOLID
        from OCP.TopExp import TopExp, TopExp_Explorer
        from OCP.TopoDS import TopoDS
        from OCP.TopTools import (TopTools_HSequenceOfShape, TopTools_IndexedDataMapOfShapeListOfShape,
                                  TopTools_IndexedMapOfShape)
    except Exception as e:  # noqa: BLE001
        return CleanResult("unavailable", src, [f"OCP indisponible ({type(e).__name__})"])

    def _s(obj, name):
        return getattr(obj, name + "_s") if hasattr(obj, name + "_s") else getattr(obj, name)

    face_of, edge_of, wire_of = _s(TopoDS, "Face"), _s(TopoDS, "Edge"), _s(TopoDS, "Wire")

    def props(sh, kind):
        g = GProp_GProps()
        _s(BRepGProp, {"v": "VolumeProperties", "s": "SurfaceProperties", "l": "LinearProperties"}[kind])(sh, g)
        return g.Mass()

    def items(sh, kind):
        m = TopTools_IndexedMapOfShape()
        _s(TopExp, "MapShapes")(sh, kind, m)
        return [m.FindKey(i) for i in range(1, m.Extent() + 1)]

    def edges(f):
        out, ex = [], TopExp_Explorer(f, TopAbs_EDGE)
        while ex.More():
            out.append(edge_of(ex.Current()))
            ex.Next()
        return out

    def normal(f, p):
        u, v = GeomAPI_ProjectPointOnSurf(p, _s(BRep_Tool, "Surface")(f)).LowerDistanceParameters()
        n = BRepLProp_SLProps(BRepAdaptor_Surface(f), u, v, 1, 1e-6).Normal()
        if f.Orientation() == TopAbs_REVERSED:
            n.Reverse()
        return n

    def strips(sh):
        out = []
        for fs in items(sh, TopAbs_FACE):
            f = face_of(fs)
            es = edges(f)
            if any(_s(BRep_Tool, "Degenerated")(e) for e in es):
                continue
            A, P = props(f, "s"), sum(props(e, "l") for e in es)
            w = 2 * A / max(P, 1e-12)
            if 0 < w < max_width and P / 2 > 5 * w:
                out.append((f, w, P / 2))
        return out

    def tangent_neighbour(sh, S):
        e2f = TopTools_IndexedDataMapOfShapeListOfShape()
        _s(TopExp, "MapShapesAndAncestors")(sh, TopAbs_EDGE, TopAbs_FACE, e2f)
        es = edges(S)
        lmax = max(props(e, "l") for e in es)
        best = None
        for e in es:
            if props(e, "l") < 0.5 * lmax:
                continue
            c = BRepAdaptor_Curve(e)
            ts = [c.FirstParameter() + k * (c.LastParameter() - c.FirstParameter()) / 4 for k in (1, 2, 3)]
            for g in e2f.FindFromKey(e):
                N = face_of(g)
                if N.IsSame(S):
                    continue
                ang = max(normal(S, c.Value(t)).Angle(normal(N, c.Value(t))) for t in ts)
                if math.degrees(ang) < tangent_deg and (best is None or props(N, "s") > props(best, "s")):
                    best = N
        return best

    def absorb(sh, S, N):
        eN, eS = edges(N.Oriented(TopAbs_FORWARD)), edges(S.Oriented(TopAbs_FORWARD))
        shared = [e for e in eN if any(e.IsSame(x) for x in eS)]
        seq = TopTools_HSequenceOfShape()
        for e in eN + eS:
            if not any(e.IsSame(x) for x in shared):
                seq.Append(e)
        wires = TopTools_HSequenceOfShape()
        _s(ShapeAnalysis_FreeBounds, "ConnectEdgesToWires")(seq, 1e-4, False, wires)
        if not shared or wires.Length() != 1:
            return None
        surf = _s(BRep_Tool, "Surface")(N)
        target = props(N, "s") + props(S, "s")
        w0 = wire_of(wires.Value(1))
        # sens du contour indéterminé sur une surface périodique : celui qui donne l'aire attendue
        for w in (w0, wire_of(w0.Reversed())):
            mf = BRepBuilderAPI_MakeFace(surf, w, True)
            if not mf.IsDone():
                continue
            sf = ShapeFix_Face(mf.Face())
            sf.SetPrecision(1e-3)
            sf.SetMaxTolerance(0.1)
            sf.FixOrientationMode = 0
            sf.Perform()
            F = sf.Face()
            if abs(props(F, "s") - target) < 0.02 * target:
                rs = BRepTools_ReShape()
                rs.Replace(N, F.Oriented(N.Orientation()))
                rs.Remove(S)
                return rs.Apply(sh)
        return None

    def faces_ok(sh):
        ex = TopExp_Explorer(sh, TopAbs_FACE)
        while ex.More():
            if props(ex.Current(), "s") <= 0:
                return False
            ex.Next()
        return True

    def micro_vertices(sh):
        from OCP.TopAbs import TopAbs_VERTEX
        pts = {}
        smalls = [e for e in items(sh, TopAbs_EDGE)
                  if not _s(BRep_Tool, "Degenerated")(edge_of(e)) and props(e, "l") < micro_edge_mm]
        for fs in items(sh, TopAbs_FACE):
            es = edges(face_of(fs))
            if 2 * props(fs, "s") / max(sum(props(e, "l") for e in es), 1e-12) < max_width:
                smalls.append(fs)
        for s in smalls:
            for v in items(s, TopAbs_VERTEX):
                p = _s(BRep_Tool, "Pnt")(_s(TopoDS, "Vertex")(v))
                pts[(round(p.X(), 4), round(p.Y(), 4), round(p.Z(), 4))] = [p.X(), p.Y(), p.Z()]
        return list(pts.values())

    try:
        r = STEPControl_Reader()
        if r.ReadFile(src) != IFSelect_RetDone:
            return CleanResult("error", src, ["lecture STEP echouee"])
        r.TransferRoots()
        shape = r.OneShape()
    except Exception as e:  # noqa: BLE001
        return CleanResult("error", src, [f"lecture OCP : {type(e).__name__}"])
    v0, n_sol = props(shape, "v"), len(items(shape, TopAbs_SOLID))
    if n_sol == 0:
        return CleanResult("unchanged", src, ["aucun solide"])
    found = strips(shape)
    done, failed, tried = [], 0, set()
    for _ in range(max_iter):
        progress = False
        for S, w, L in strips(shape):
            key = (round(w, 3), round(L, 2))
            if key in tried:
                continue
            tried.add(key)
            N = tangent_neighbour(shape, S)
            if N is None:
                failed += 1
                continue
            try:
                # copie : MakeFace / ShapeFix modifient en place les arêtes partagées
                cp = BRepBuilderAPI_Copy(shape, True, False)
                new = absorb(cp.Shape(), face_of(cp.ModifiedShape(S)), face_of(cp.ModifiedShape(N)))
            except Exception:  # noqa: BLE001
                new = None
            if new is None or len(items(new, TopAbs_SOLID)) != n_sol or not faces_ok(new) \
                    or abs(props(new, "v") - v0) > max_volume_change * abs(v0) \
                    or not BRepCheck_Analyzer(new).IsValid():
                failed += 1
                continue
            shape, progress = new, True
            done.append(f"{w:.2f} x {L:.1f} mm")
            break
        if not progress:
            break
    stats = dict(strips_found=len(found), strips_absorbed=len(done), strips_failed=failed,
                 dv_rel=abs(props(shape, "v") - v0) / max(abs(v0), 1e-30))
    try:
        stats["micro_vertices"] = micro_vertices(shape)
    except Exception:  # noqa: BLE001
        stats["micro_vertices"] = []
    if not done:
        return CleanResult("unchanged", src, [f"lanieres < {max_width} mm : {len(found)} trouvee(s), aucune absorbee"]
                           if found else [], stats)
    return _write(shape, out_path, src, [f"lanieres < {max_width} mm absorbees dans leur voisine tangente : "
                                         f"{len(done)}/{len(found)} ({', '.join(done)}), dV/V = {stats['dv_rel']:.1e}"],
                  stats)


def absorb_strips_job(src: str, out_path: str, out_json: str, **kw) -> None:
    """absorb_strips en sous-processus (OCP chargé hors du processus principal)."""
    import json
    r = absorb_strips(src, out_path, **kw)
    Path(out_json).write_text(json.dumps(dict(status=r.status, path=r.path, messages=r.messages,
                                              stats=r.stats), default=str))
