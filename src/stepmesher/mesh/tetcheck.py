"""Contrôles des maillages tétraédriques, numpy/scipy seuls : utilisables dans le
sous-processus Netgen, qui ne doit charger ni gmsh ni OCP (chacun son OpenCASCADE)."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# arêtes des nœuds milieux C3D10 (Abaqus) : 5:(1,2) 6:(2,3) 7:(3,1) 8:(1,4) 9:(2,4) 10:(3,4)
ABQ_EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
TET_FACES = [(0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)]
TET_EDGES = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def mesh_pieces(n_nodes: int, *conns) -> int:
    """Nombre de morceaux disjoints (éléments reliés par au moins un nœud commun)."""
    conns = [np.asarray(c) for c in conns if len(c)]
    if not conns:
        return 0
    rows = np.concatenate([np.repeat(np.arange(len(c)) + sum(len(d) for d in conns[:i]), c.shape[1])
                           for i, c in enumerate(conns)])
    cols = np.concatenate([c.ravel() for c in conns])
    n_el = sum(len(c) for c in conns)
    A = coo_matrix((np.ones(len(rows)), (rows, cols + n_el)), shape=(n_el + n_nodes,) * 2)
    used = np.zeros(n_el + n_nodes, bool)
    used[:n_el] = True
    used[cols + n_el] = True
    _, lab = connected_components(A, directed=False)
    return int(len(np.unique(lab[used])))


def corner_quality(X: np.ndarray, T4: np.ndarray):
    """Volume signé et qualité de forme (rayon inscrit normalisé, 1 = régulier) des tétras."""
    a, b, c, d = (X[T4[:, i]] for i in range(4))
    vol = np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) / 6.0
    areas = sum(0.5 * np.linalg.norm(np.cross(X[T4[:, j]] - X[T4[:, i]], X[T4[:, k]] - X[T4[:, i]]), axis=1)
                for i, j, k in TET_FACES)
    r_in = 3 * np.abs(vol) / np.maximum(areas, 1e-300)
    lmax = np.max(edge_lengths(X, T4), axis=1)
    # tétra régulier : r_in / lmax = 1 / (2*sqrt(6))
    q = r_in / np.maximum(lmax, 1e-300) * 2 * np.sqrt(6)
    return vol, q


def edge_lengths(X: np.ndarray, T4: np.ndarray) -> np.ndarray:
    return np.stack([np.linalg.norm(X[T4[:, j]] - X[T4[:, i]], axis=1) for i, j in TET_EDGES], 1)


def abaqus_order(X: np.ndarray, conn: np.ndarray) -> np.ndarray:
    """Réordonne les nœuds milieux selon la convention Abaqus C3D10 (par géométrie, 1er élément)."""
    e = conn[0]
    perm = [0, 1, 2, 3]
    for i, j in ABQ_EDGES:
        mid = 0.5 * (X[e[i]] + X[e[j]])
        perm.append(4 + int(np.argmin([np.linalg.norm(X[e[4 + m]] - mid) for m in range(6)])))
    if sorted(perm) != list(range(10)):
        raise RuntimeError("ordre des nœuds C3D10 non reconnu")
    return conn[:, perm]


def c3d10_detj_ratio(X: np.ndarray, conn: np.ndarray) -> np.ndarray:
    """Min, aux 4 coins et au centre, de det J (C3D10 courbe) / det J (tétra droit) : <= 0 = invalide."""
    dL = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    P = X[conn]
    ref = np.einsum("ij,ij->i", P[:, 1] - P[:, 0], np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]))
    pts = [np.eye(4)[k] for k in range(4)] + [np.full(4, 0.25)]
    out = np.full(len(conn), np.inf)
    for L in pts:
        dN = [(4 * L[i] - 1) * dL[i] for i in range(4)] + [4 * (L[j] * dL[i] + L[i] * dL[j]) for i, j in ABQ_EDGES]
        J = np.einsum("ka,nkb->nab", np.array(dN), P)          # J[n, a, b] = d x_b / d xi_a
        out = np.minimum(out, np.linalg.det(J) / np.where(np.abs(ref) > 1e-300, ref, 1e-300))
    return out


def skin_faces(T4: np.ndarray) -> np.ndarray:
    """Triangles de peau (faces portées par un seul tétra), sommets triés."""
    F = np.sort(np.concatenate([T4[:, f] for f in TET_FACES]), axis=1)
    _, inv, cnt = np.unique(F, axis=0, return_inverse=True, return_counts=True)
    return F[np.nonzero(cnt[inv.ravel()] == 1)[0]]


def skin_regularity(X: np.ndarray, T4: np.ndarray, jump_max: float = 1.5) -> dict:
    """Régularité VISIBLE (peau) d'un maillage tétra :
    - jump_pct : % des arêtes de peau entre deux triangles dont les tailles diffèrent de plus de jump_max ;
    - irregular_pct : % des nœuds de peau à moins de 5 ou plus de 7 triangles (« étoiles »)."""
    S = skin_faces(T4)
    if not len(S):
        return dict(jump_pct=0.0, irregular_pct=0.0, n_skin_tri=0)
    A, B, C = X[S[:, 0]], X[S[:, 1]], X[S[:, 2]]
    size = (np.linalg.norm(B - A, axis=1) + np.linalg.norm(C - B, axis=1) + np.linalg.norm(A - C, axis=1)) / 3
    E = np.sort(np.concatenate([S[:, [0, 1]], S[:, [1, 2]], S[:, [2, 0]]]), axis=1)
    own = np.tile(np.arange(len(S)), 3)
    _, inv = np.unique(E, axis=0, return_inverse=True)
    o = np.argsort(inv.ravel(), kind="stable")
    ei, eo = inv.ravel()[o], own[o]
    k = np.nonzero(ei[1:] == ei[:-1])[0]
    r = size[eo[k]] / np.maximum(size[eo[k + 1]], 1e-300)
    r = np.maximum(r, 1 / np.maximum(r, 1e-300))
    val = np.bincount(S.ravel())[np.unique(S)]
    return dict(jump_pct=float(100 * np.mean(r > jump_max)) if len(r) else 0.0,
                irregular_pct=float(100 * np.mean((val < 5) | (val > 7))), n_skin_tri=int(len(S)))


def imposed_tets(X: np.ndarray, T4: np.ndarray, hmin: float, micro_pts=None) -> np.ndarray:
    """Tétras imposés par la CAO : une arête < 10 % de hmin, ou un sommet posé sur un sommet
    CAO d'une micro-arête / micro-face (`micro_pts`, voir occ.clean.micro_vertices)."""
    imp = edge_lengths(X, T4).min(1) < 0.1 * hmin
    if micro_pts is not None and len(micro_pts):
        from scipy.spatial import cKDTree
        d, _ = cKDTree(np.asarray(micro_pts, float)).query(X)
        imp |= (d < max(1e-3 * hmin, 1e-3))[T4].any(1)
    return imp


def evaluate_tet(X: np.ndarray, conn: np.ndarray, h: float, hmin: float, min_q: float, flat_q: float,
                 volume_cad: float, geometry: str, micro_pts=None) -> tuple[dict, list[str], np.ndarray, np.ndarray]:
    """Critères d'acceptation et métriques d'un maillage tétra -> (metrics, raisons, vol, q).

    Critères durs : aucun volume négatif, un seul morceau, qualité >= flat_q (« pas de tétra
    plat », Fred) et >= min_q pour TOUT élément, sauf ceux imposés par une micro-géométrie CAO
    (`imposed_tets`), comptés et localisés dans `geometry_imposed`."""
    T4 = conn[:, :4]
    vol, q = corner_quality(X, T4)
    imposed = imposed_tets(X, T4, hmin, micro_pts)
    q_req = max(min_q, flat_q)
    low = q < q_req
    reasons = []
    n_neg = int((vol <= 0).sum())
    if n_neg:
        reasons.append(f"{n_neg} tétraèdre(s) de volume négatif")
    n_pieces = mesh_pieces(len(X), T4)
    if n_pieces > 1:
        reasons.append(f"maillage en {n_pieces} morceaux disjoints (critère dur)")
    if (low & ~imposed).any():
        reasons.append(f"tétraèdre(s) plat(s) : qualité min {q[~imposed].min():.3f} < {q_req:g} "
                       f"({int((low & ~imposed).sum())} élément(s) hors micro-géométrie)")
    reg = skin_regularity(X, T4)
    m = dict(n_nodes=int(len(X)), n_elements=int(len(conn)), element_type="C3D10" if conn.shape[1] == 10 else "C3D4",
             size=float(h), shape_quality=dict(min=float(q.min()), p05=float(np.percentile(q, 5)),
                                               median=float(np.median(q))),
             n_below_0_1=int((q < 0.1).sum()), n_negative_volume=n_neg, n_pieces=n_pieces,
             volume_mesh=float(vol.sum()),
             geometry_imposed=dict(count=int((low & imposed).sum()), edge_threshold_mm=0.1 * hmin,
                                   elements=(np.nonzero(low & imposed)[0] + 1).tolist()[:500],
                                   centres=[[round(float(v), 1) for v in X[T4[e]].mean(0)]
                                            for e in np.nonzero(low & imposed)[0][:20]]),
             volume_cad=float(volume_cad), geometry=geometry,
             regularity=dict(jump_pct=reg["jump_pct"], irregular_pct=reg["irregular_pct"],
                             penalty=reg["jump_pct"] + reg["irregular_pct"]))
    m["volume_rel_error"] = abs(m["volume_mesh"] - m["volume_cad"]) / max(m["volume_cad"], 1e-30)
    m["score"] = float(-n_neg + (q[~imposed].min() if (~imposed).any() else 1.0))
    return m, reasons, vol, q


def flat_tets(X: np.ndarray, T4: np.ndarray, hmin: float, flat_q: float, micro_pts=None) -> np.ndarray:
    """Indices des tétras plats (qualité < flat_q) non imposés par une micro-géométrie CAO."""
    _, q = corner_quality(X, T4)
    return np.nonzero((q < flat_q) & ~imposed_tets(X, T4, hmin, micro_pts))[0]
