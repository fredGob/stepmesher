// Scene 3D de stepmesher pick (vtk.js), sur le modele de fe_solver (topopt/gui/static/scene.js) :
// faces CAO, aretes CAO, aretes choisies (tubes verts / rouges), arete survolee, faces
// regulieres (bleu), maillage calcule (elements hors cibles en rouge), triedre.
// Selection : rayon -> face sous le curseur ; arete = la plus proche A L'ECRAN parmi celles
// de cette face et de ses voisines (14 px).
(function (root) {
'use strict';
const R = vtk.Rendering.Core;
const DM = vtk.Common.DataModel;
const vtkDataArray = vtk.Common.Core.vtkDataArray;
const vtkPoints = vtk.Common.Core.vtkPoints;
const vtkCellArray = vtk.Common.Core.vtkCellArray;

const Scene = { onHover: null, onPick: null };
root.Scene = Scene;

const COL = {
    face: [206, 210, 216], regular: [128, 166, 230], hoverFace: [238, 206, 132], hoverRegular: [96, 136, 214],
    source: [74, 168, 160], hoverSource: [52, 140, 132],
    keep: [0x66 / 255, 0x84 / 255, 0x3a / 255], remove: [0xc0 / 255, 0x39 / 255, 0x2b / 255],
    hover: [0xe2 / 255, 0xa0 / 255, 0x1a / 255], mesh: [176, 202, 232], warn: [222, 64, 52],
};
const PICK_PX = 14;

Scene.decode = function decode(b64, Type) {
    const bin = atob(b64);
    const buf = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
    return new Type(buf.buffer);
};

let grw, renderer, renderWindow, container, triadCanvas;
let part = null;
let partL, edgeL, keepL, removeL, hoverL, meshL, meshEdgeL, colors;
let mode = 'edge';                  // 'edge' | 'face' | 'none'
let display = 'geometry';           // 'geometry' | 'mesh'
let seeThrough = false;
let selEdges = new Map();           // courbe -> 'keep' | 'remove'
let selFaces = new Set();
let sourceFace = null;              // face du cote source (peau de reference)
let hover = null;                   // { kind, curve, face }
let hasMesh = false;

function layer(opts) {
    const pd = DM.vtkPolyData.newInstance();
    const mapper = R.vtkMapper.newInstance(opts || {});
    mapper.setInputData(pd);
    const actor = R.vtkActor.newInstance();
    actor.setMapper(mapper);
    actor.setVisibility(false);
    return { pd, mapper, actor };
}

function tubeLayer(rgb) {
    const pd = DM.vtkPolyData.newInstance();
    const tube = vtk.Filters.General.vtkTubeFilter.newInstance({ capping: true, numberOfSides: 10, radius: 1 });
    tube.setInputData(pd);
    const mapper = R.vtkMapper.newInstance({ scalarVisibility: false });
    mapper.setInputConnection(tube.getOutputPort());
    const actor = R.vtkActor.newInstance();
    actor.setMapper(mapper);
    const p = actor.getProperty();
    p.setColor(...rgb); p.setAmbient(0.35); p.setDiffuse(0.7); p.setSpecular(0.2); p.setSpecularPower(20);
    actor.setVisibility(false);
    return { pd, tube, mapper, actor, empty: true, scale: 1 };
}

function polygonOffset(mapper, f) {
    if (mapper.setResolveCoincidentTopologyToPolygonOffset) {
        mapper.setResolveCoincidentTopologyToPolygonOffset();
        mapper.setResolveCoincidentTopologyPolygonOffsetParameters(f, f);
    }
}

Scene.init = function init(el, triad) {
    container = el;
    triadCanvas = triad;
    grw = vtk.Rendering.Misc.vtkGenericRenderWindow.newInstance({ background: [0, 0, 0, 0] });
    grw.setContainer(el);
    grw.resize();
    renderer = grw.getRenderer();
    renderWindow = grw.getRenderWindow();
    grw.getInteractor().setInteractorStyle(
        vtk.Interaction.Style.vtkInteractorStyleTrackballCamera.newInstance());
    window.addEventListener('resize', () => { grw.resize(); Scene.render(); });
    if (window.ResizeObserver) new ResizeObserver(() => { grw.resize(); Scene.render(); }).observe(el);

    partL = layer({ scalarVisibility: true });
    partL.mapper.setScalarModeToUseCellData();
    partL.mapper.setColorModeToDirectScalars();
    polygonOffset(partL.mapper, 1);
    const pp = partL.actor.getProperty();
    pp.setInterpolationToPhong?.();
    pp.setAmbient(0.25); pp.setDiffuse(0.75); pp.setSpecular(0.2); pp.setSpecularPower(30);

    edgeL = layer({ scalarVisibility: false });
    edgeL.actor.getProperty().setColor(0.14, 0.15, 0.19);
    edgeL.actor.getProperty().setOpacity(0.75);
    edgeL.actor.getProperty().setLighting?.(false);

    keepL = tubeLayer(COL.keep);
    removeL = tubeLayer(COL.remove);
    hoverL = tubeLayer(COL.hover);
    hoverL.scale = 1.35;

    meshL = layer({ scalarVisibility: true });
    meshL.mapper.setScalarModeToUseCellData();
    meshL.mapper.setColorModeToDirectScalars();
    polygonOffset(meshL.mapper, 1.5);
    const mp = meshL.actor.getProperty();
    mp.setAmbient(0.3); mp.setDiffuse(0.72); mp.setSpecular(0.12); mp.setSpecularPower(20);
    meshEdgeL = layer({ scalarVisibility: false });
    meshEdgeL.actor.getProperty().setColor(0.12, 0.13, 0.17);
    meshEdgeL.actor.getProperty().setOpacity(0.55);
    meshEdgeL.actor.getProperty().setLighting?.(false);

    for (const a of [partL.actor, edgeL.actor, meshL.actor, meshEdgeL.actor, keepL.actor, removeL.actor, hoverL.actor])
        renderer.addActor(a);
    renderer.getActiveCamera().onModified(() => { drawTriad(); scheduleTubes(); });
    bindPointer();
    Scene.render();
};

Scene.render = function render() {
    if (!renderWindow) return;
    renderWindow.render();
    drawTriad();
};

// ---------- Piece ----------
Scene.setPart = function setPart(g) {
    const pts = Scene.decode(g.pts, Float32Array);
    const tri = Scene.decode(g.tri, Uint32Array);
    const triFace = Scene.decode(g.triFace, Int32Array);
    const nP = pts.length / 3, nT = tri.length / 3;
    // sommets dupliques par triangle : normales lissees dans chaque face, aretes vives entre faces
    const acc = new Map();
    const tn = new Float64Array(3 * nT);
    for (let t = 0; t < nT; t++) {
        const a = 3 * tri[3 * t], b = 3 * tri[3 * t + 1], c = 3 * tri[3 * t + 2];
        const ux = pts[b] - pts[a], uy = pts[b + 1] - pts[a + 1], uz = pts[b + 2] - pts[a + 2];
        const vx = pts[c] - pts[a], vy = pts[c + 1] - pts[a + 1], vz = pts[c + 2] - pts[a + 2];
        tn[3 * t] = uy * vz - uz * vy; tn[3 * t + 1] = uz * vx - ux * vz; tn[3 * t + 2] = ux * vy - uy * vx;
        for (let k = 0; k < 3; k++) {
            const key = triFace[t] * nP + tri[3 * t + k];
            const n = acc.get(key);
            if (n) { n[0] += tn[3 * t]; n[1] += tn[3 * t + 1]; n[2] += tn[3 * t + 2]; }
            else acc.set(key, [tn[3 * t], tn[3 * t + 1], tn[3 * t + 2]]);
        }
    }
    const xyz = new Float32Array(9 * nT), nrm = new Float32Array(9 * nT), polys = new Uint32Array(4 * nT);
    for (let t = 0; t < nT; t++) {
        for (let k = 0; k < 3; k++) {
            const v = tri[3 * t + k], o = 9 * t + 3 * k;
            xyz[o] = pts[3 * v]; xyz[o + 1] = pts[3 * v + 1]; xyz[o + 2] = pts[3 * v + 2];
            const n = acc.get(triFace[t] * nP + v), l = Math.hypot(n[0], n[1], n[2]) || 1;
            nrm[o] = n[0] / l; nrm[o + 1] = n[1] / l; nrm[o + 2] = n[2] / l;
        }
        polys[4 * t] = 3; polys[4 * t + 1] = 3 * t; polys[4 * t + 2] = 3 * t + 1; polys[4 * t + 3] = 3 * t + 2;
    }
    const p = vtkPoints.newInstance(); p.setData(xyz, 3);
    partL.pd.setPoints(p);
    partL.pd.setPolys(vtkCellArray.newInstance({ values: polys }));
    partL.pd.getPointData().setNormals(vtkDataArray.newInstance({ name: 'n', values: nrm, numberOfComponents: 3 }));
    colors = vtkDataArray.newInstance({ name: 'rgb', values: new Uint8Array(3 * nT), numberOfComponents: 3 });
    partL.pd.getCellData().setScalars(colors);

    // aretes CAO : polylignes
    const tags = Scene.decode(g.curveTags, Int32Array);
    const off = Scene.decode(g.curveOff, Uint32Array);
    const cpts = Scene.decode(g.curvePts, Float32Array);
    const lines = [];
    for (let i = 0; i < tags.length; i++) {
        const n = off[i + 1] - off[i];
        if (n < 2) continue;
        lines.push(n);
        for (let k = 0; k < n; k++) lines.push(off[i] + k);
    }
    const ep = vtkPoints.newInstance(); ep.setData(cpts, 3);
    edgeL.pd.setPoints(ep);
    edgeL.pd.setLines(vtkCellArray.newInstance({ values: Uint32Array.from(lines) }));

    const index = new Map(), faceCurves = new Map();
    for (let i = 0; i < tags.length; i++) {
        index.set(tags[i], i);
        for (const f of g.curveFaces[i]) {
            if (!faceCurves.has(f)) faceCurves.set(f, []);
            faceCurves.get(f).push(tags[i]);
        }
    }
    const faceNb = new Map();
    for (let i = 0; i < tags.length; i++) {
        const fs = g.curveFaces[i];
        for (const f of fs) {
            if (!faceNb.has(f)) faceNb.set(f, new Set());
            for (const h of fs) if (h !== f) faceNb.get(f).add(h);
        }
    }
    const faceTris = new Map();
    for (let t = 0; t < nT; t++) {
        const f = triFace[t];
        if (!faceTris.has(f)) faceTris.set(f, []);
        faceTris.get(f).push(t);
    }
    const bounds = [Infinity, -Infinity, Infinity, -Infinity, Infinity, -Infinity];
    for (let i = 0; i < nP; i++)
        for (let d = 0; d < 3; d++) {
            bounds[2 * d] = Math.min(bounds[2 * d], pts[3 * i + d]);
            bounds[2 * d + 1] = Math.max(bounds[2 * d + 1], pts[3 * i + d]);
        }
    part = { pts, tri, triFace, nT, bounds, tags, off, cpts, index, faceCurves, faceNb, faceTris,
             curveLen: g.curveLen, axes: g.axes,
             diag: Math.hypot(bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4]) };
    hover = null;
    selEdges = new Map(); selFaces = new Set(); sourceFace = null;
    Scene.clearMesh();
    display = 'geometry';
    applyDisplay();
    refreshFaces();
    refreshTubes();
    Scene.setView('iso');
};

Scene.hasPart = () => part !== null;
Scene.curveLength = c => (part && part.index.has(c) ? part.curveLen[part.index.get(c)] : 0);

function curvePolyline(c) {
    const i = part.index.get(c);
    if (i === undefined) return null;
    return part.cpts.subarray(3 * part.off[i], 3 * part.off[i + 1]);
}

function setLines(L, curves) {
    let n = 0, m = 0;
    for (const c of curves) { const X = curvePolyline(c); if (X && X.length >= 6) { n += X.length / 3; m++; } }
    const xyz = new Float32Array(3 * n), cells = new Uint32Array(n + m);
    let o = 0, q = 0;
    for (const c of curves) {
        const X = curvePolyline(c);
        if (!X || X.length < 6) continue;
        const k = X.length / 3;
        cells[q++] = k;
        for (let j = 0; j < k; j++) cells[q++] = o / 3 + j;
        xyz.set(X, o); o += X.length;
    }
    const p = vtkPoints.newInstance(); p.setData(xyz, 3);
    L.pd.setPoints(p);
    L.pd.setLines(vtkCellArray.newInstance({ values: cells }));
    L.pd.modified();
    L.empty = m === 0;
}

// rayon des tubes : ~2 pixels a l'ecran, quelle que soit la distance
function pixelWorld() {
    const cam = renderer.getActiveCamera();
    const h = container.clientHeight || 600;
    if (cam.getParallelProjection()) return 2 * cam.getParallelScale() / h;
    return 2 * cam.getDistance() * Math.tan(cam.getViewAngle() * Math.PI / 360) / h;
}
let tubeTimer = 0, lastPx = 0;
function scheduleTubes() {
    if (tubeTimer) return;
    tubeTimer = requestAnimationFrame(() => {
        tubeTimer = 0;
        const px = pixelWorld();
        if (lastPx && Math.abs(px - lastPx) / lastPx < 0.12) return;
        lastPx = px;
        for (const L of [keepL, removeL, hoverL]) L.tube.setRadius(1.7 * px * L.scale);
        renderWindow.render();
    });
}
function refreshTubes() {
    if (!part) return;
    const keep = [], rem = [];
    for (const [c, a] of selEdges) (a === 'remove' ? rem : keep).push(c);
    setLines(keepL, keep);
    setLines(removeL, rem);
    setLines(hoverL, hover && hover.kind === 'edge' ? [hover.curve] : []);
    const px = pixelWorld();
    lastPx = px;
    for (const L of [keepL, removeL, hoverL]) {
        L.tube.setRadius(1.7 * px * L.scale);
        L.actor.setVisibility(!L.empty);
    }
}

function refreshFaces() {
    if (!part || !colors) return;
    const c = colors.getData();
    const hf = hover && hover.kind === 'face' ? hover.face : null;
    for (let t = 0; t < part.nT; t++) {
        const f = part.triFace[t];
        const reg = selFaces.has(f), src = f === sourceFace;
        const rgb = f === hf ? (src ? COL.hoverSource : reg ? COL.hoverRegular : COL.hoverFace)
            : src ? COL.source : reg ? COL.regular : COL.face;
        c[3 * t] = rgb[0]; c[3 * t + 1] = rgb[1]; c[3 * t + 2] = rgb[2];
    }
    colors.modified();
    partL.pd.modified();
}

Scene.setSelection = function setSelection(edges, faces, source) {
    selEdges = new Map(edges);
    const fs = new Set(faces);
    const src = source == null ? null : source;
    const facesChanged = fs.size !== selFaces.size || [...fs].some(f => !selFaces.has(f)) || src !== sourceFace;
    selFaces = fs;
    sourceFace = src;
    refreshTubes();
    if (facesChanged) refreshFaces();
    Scene.render();
};

Scene.setPickMode = function setPickMode(m) {
    mode = m;
    if (hover) { hover = null; refreshTubes(); refreshFaces(); }
    Scene.render();
};

// ---------- Maillage ----------
Scene.setMesh = function setMesh(m) {
    const pts = Scene.decode(m.pts, Float32Array);
    const tri = Scene.decode(m.tri, Uint32Array);
    const warn = Scene.decode(m.triWarn, Uint8Array);
    const edges = Scene.decode(m.edges, Uint32Array);
    const nT = tri.length / 3;
    const polys = new Uint32Array(4 * nT);
    const rgb = new Uint8Array(3 * nT);
    for (let t = 0; t < nT; t++) {
        polys[4 * t] = 3; polys[4 * t + 1] = tri[3 * t]; polys[4 * t + 2] = tri[3 * t + 1]; polys[4 * t + 3] = tri[3 * t + 2];
        const c = warn[t] ? COL.warn : COL.mesh;
        rgb[3 * t] = c[0]; rgb[3 * t + 1] = c[1]; rgb[3 * t + 2] = c[2];
    }
    const p = vtkPoints.newInstance(); p.setData(pts, 3);
    meshL.pd.setPoints(p);
    meshL.pd.setPolys(vtkCellArray.newInstance({ values: polys }));
    meshL.pd.getCellData().setScalars(vtkDataArray.newInstance({ name: 'rgb', values: rgb, numberOfComponents: 3 }));
    meshL.pd.modified();
    const nE = edges.length / 2, lines = new Uint32Array(3 * nE);
    for (let e = 0; e < nE; e++) { lines[3 * e] = 2; lines[3 * e + 1] = edges[2 * e]; lines[3 * e + 2] = edges[2 * e + 1]; }
    const p2 = vtkPoints.newInstance(); p2.setData(pts, 3);
    meshEdgeL.pd.setPoints(p2);
    meshEdgeL.pd.setLines(vtkCellArray.newInstance({ values: lines }));
    meshEdgeL.pd.modified();
    hasMesh = true;
};
Scene.clearMesh = function clearMesh() {
    hasMesh = false;
    if (display === 'mesh') display = 'geometry';
    applyDisplay();
};
Scene.hasMesh = () => hasMesh;

function applyDisplay() {
    if (!partL) return;
    const geo = display === 'geometry' || !hasMesh;
    partL.actor.setVisibility(!!part && geo);
    edgeL.actor.setVisibility(!!part && geo);
    meshL.actor.setVisibility(hasMesh && !geo);
    meshEdgeL.actor.setVisibility(hasMesh && !geo);
    const op = seeThrough ? 0.35 : 1;
    partL.actor.getProperty().setOpacity(op);
    meshL.actor.getProperty().setOpacity(op);
    edgeL.actor.getProperty().setOpacity(seeThrough ? 0.9 : 0.75);
}
Scene.setDisplay = function setDisplay(d) {
    display = d === 'mesh' && hasMesh ? 'mesh' : 'geometry';
    if (hover) { hover = null; refreshTubes(); refreshFaces(); }
    applyDisplay();
    Scene.render();
    return display;
};
Scene.display = () => display;
Scene.setSeeThrough = function setSeeThrough(on) {
    seeThrough = !!on;
    applyDisplay();
    Scene.render();
};

// ---------- Vues (axes principaux de la piece : dessus = normale d'une plaque) ----------
Scene.setView = function setView(name) {
    if (!part) return;
    const cam = renderer.getActiveCamera();
    if (name === 'fit') {
        renderer.resetCamera(); cam.zoom(1.1); renderer.resetCameraClippingRange(); Scene.render();
        return;
    }
    const b = part.bounds;
    const c = [(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2];
    const A = part.axes || [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    let d, up;
    if (name === 'top') { d = A[2]; up = A[1]; }
    else if (name === 'bottom') { d = A[2].map(x => -x); up = A[1]; }
    else { d = [0, 1, 2].map(k => A[2][k] + 0.8 * A[0][k] - 0.8 * A[1][k]); up = A[2]; }
    cam.setFocalPoint(...c);
    cam.setPosition(c[0] + d[0], c[1] + d[1], c[2] + d[2]);
    cam.setViewUp(...up);
    renderer.resetCamera();
    cam.zoom(1.1);
    renderer.resetCameraClippingRange();
    Scene.render();
};

// ---------- Selection ----------
function apiView() { return renderWindow.getViews()[0] || grw.getApiSpecificRenderWindow(); }

function canvasXY(clientX, clientY) {
    const view = apiView(), canvas = view.getCanvas(), r = canvas.getBoundingClientRect();
    return [(clientX - r.left) * canvas.width / r.width, (r.bottom - clientY) * canvas.height / r.height,
            canvas.width / r.width];
}

function rayAt(clientX, clientY) {
    const view = apiView();
    const [x, y] = canvasXY(clientX, clientY);
    const p0 = view.displayToWorld(x, y, 0, renderer);
    const p1 = view.displayToWorld(x, y, 1, renderer);
    return [p0, [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]]];
}

Scene.faceAt = function faceAt(clientX, clientY) {
    if (!part || !partL.actor.getVisibility()) return null;
    const [o, d] = rayAt(clientX, clientY);
    const P = part.pts, T = part.tri;
    let best = Infinity, face = null;
    for (let t = 0; t < part.nT; t++) {
        const a = 3 * T[3 * t], b = 3 * T[3 * t + 1], c = 3 * T[3 * t + 2];
        const e1x = P[b] - P[a], e1y = P[b + 1] - P[a + 1], e1z = P[b + 2] - P[a + 2];
        const e2x = P[c] - P[a], e2y = P[c + 1] - P[a + 1], e2z = P[c + 2] - P[a + 2];
        const px = d[1] * e2z - d[2] * e2y, py = d[2] * e2x - d[0] * e2z, pz = d[0] * e2y - d[1] * e2x;
        const det = e1x * px + e1y * py + e1z * pz;
        if (Math.abs(det) < 1e-14) continue;
        const inv = 1 / det;
        const sx = o[0] - P[a], sy = o[1] - P[a + 1], sz = o[2] - P[a + 2];
        const u = (sx * px + sy * py + sz * pz) * inv;
        if (u < 0 || u > 1) continue;
        const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
        const v = (d[0] * qx + d[1] * qy + d[2] * qz) * inv;
        if (v < 0 || u + v > 1) continue;
        const s = (e2x * qx + e2y * qy + e2z * qz) * inv;
        if (s > 0 && s < best) { best = s; face = part.triFace[t]; }
    }
    return face;
};

// points des courbes projetes a l'ecran, gardes tant que la camera ne bouge pas
let projCache = new Map(), projStamp = -1;
function projected(c) {
    const cam = renderer.getActiveCamera(), stamp = cam.getMTime() + 1e6 * (container.clientWidth + container.clientHeight);
    if (stamp !== projStamp) { projCache = new Map(); projStamp = stamp; }
    let q = projCache.get(c);
    if (q) return q;
    const X = curvePolyline(c), view = apiView(), n = X ? X.length / 3 : 0;
    q = new Float64Array(2 * n);
    for (let k = 0; k < n; k++) {
        const s = view.worldToDisplay(X[3 * k], X[3 * k + 1], X[3 * k + 2], renderer);
        q[2 * k] = s[0]; q[2 * k + 1] = s[1];
    }
    projCache.set(c, q);
    return q;
}

function segDist(x, y, ax, ay, bx, by) {
    const vx = bx - ax, vy = by - ay, l2 = vx * vx + vy * vy;
    let t = l2 > 0 ? ((x - ax) * vx + (y - ay) * vy) / l2 : 0;
    t = Math.max(0, Math.min(1, t));
    return Math.hypot(x - ax - t * vx, y - ay - t * vy);
}

Scene.curveAt = function curveAt(clientX, clientY, face) {
    if (!part || face == null) return null;
    const [x, y, ratio] = canvasXY(clientX, clientY);
    const cands = new Set(part.faceCurves.get(face) || []);
    for (const h of part.faceNb.get(face) || []) for (const c of part.faceCurves.get(h) || []) cands.add(c);
    let best = PICK_PX * ratio, curve = null;
    for (const c of cands) {
        const q = projected(c);
        for (let k = 0; k + 3 < q.length; k += 2) {
            const d = segDist(x, y, q[k], q[k + 1], q[k + 2], q[k + 3]);
            if (d < best) { best = d; curve = c; }
        }
    }
    return curve;
};

function infoAt(x, y) {
    if (mode === 'none' || display !== 'geometry' || !part) return null;
    const f = Scene.faceAt(x, y);
    if (f == null) return null;
    if (mode === 'face') return { kind: 'face', face: f };
    const c = Scene.curveAt(x, y, f);
    return c == null ? null : { kind: 'edge', curve: c, face: f };
}

function setHover(h) {
    const same = (h === null && hover === null) || (h && hover && h.kind === hover.kind && h.curve === hover.curve && h.face === hover.face);
    if (same) return false;
    const faceChange = (h && h.kind === 'face') || (hover && hover.kind === 'face');
    hover = h;
    if (faceChange) refreshFaces();
    setLines(hoverL, hover && hover.kind === 'edge' ? [hover.curve] : []);
    hoverL.tube.setRadius(1.7 * pixelWorld() * hoverL.scale);
    hoverL.actor.setVisibility(!hoverL.empty);
    Scene.render();
    return true;
}

function bindPointer() {
    let downAt = null, pending = null;
    container.addEventListener('pointerdown', e => { downAt = e.button === 0 ? [e.clientX, e.clientY] : null; });
    container.addEventListener('pointerup', e => {
        if (downAt && e.button === 0 && Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) < 4) {
            const info = infoAt(e.clientX, e.clientY);
            if (Scene.onPick) Scene.onPick(info, e);
        }
        downAt = null;
    });
    container.addEventListener('pointermove', e => {
        if (e.buttons) return;
        pending = [e.clientX, e.clientY];
        const later = document.hidden ? (f => setTimeout(f, 16)) : requestAnimationFrame;
        later(() => {
            if (!pending) return;
            const [x, y] = pending; pending = null;
            const info = infoAt(x, y);
            setHover(info);
            if (Scene.onHover) Scene.onHover(info, x, y);
        });
    });
    container.addEventListener('pointerleave', () => {
        pending = null;
        setHover(null);
        if (Scene.onHover) Scene.onHover(null, 0, 0);
    });
}

// ---------- Aides pour les essais automatiques : position a l'ecran ----------
function toClient(w) {
    const view = apiView(), canvas = view.getCanvas(), r = canvas.getBoundingClientRect();
    const s = view.worldToDisplay(w[0], w[1], w[2], renderer);
    return [r.left + s[0] * r.width / canvas.width, r.bottom - s[1] * r.height / canvas.height];
}
Scene.curveScreen = function curveScreen(c) {
    const X = curvePolyline(c);
    if (!X) return null;
    const k = Math.floor(X.length / 6);
    return toClient([X[3 * k], X[3 * k + 1], X[3 * k + 2]]);
};
Scene.faceScreen = function faceScreen(f) {
    const ts = (part && part.faceTris.get(f)) || [];
    const P = part.pts, T = part.tri;
    let best = null, bestA = -1;
    for (const t of ts) {
        const a = 3 * T[3 * t], b = 3 * T[3 * t + 1], c = 3 * T[3 * t + 2];
        const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
        const vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
        const ar = Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
        if (ar <= bestA) continue;
        const g = [(P[a] + P[b] + P[c]) / 3, (P[a + 1] + P[b + 1] + P[c + 1]) / 3, (P[a + 2] + P[b + 2] + P[c + 2]) / 3];
        const xy = toClient(g);
        if (Scene.faceAt(xy[0], xy[1]) === f) { best = xy; bestA = ar; }
    }
    return best;
};
Scene.faces = () => (part ? [...part.faceTris.keys()] : []);
Scene.curves = () => (part ? [...part.tags] : []);

// ---------- Triedre ----------
const AXES = [
    { label: 'X', dir: [1, 0, 0], color: '#d0453b' },
    { label: 'Y', dir: [0, 1, 0], color: '#3a9a52' },
    { label: 'Z', dir: [0, 0, 1], color: '#3a6fd8' },
];
function drawTriad() {
    if (!triadCanvas || !renderer) return;
    const cv = triadCanvas, size = cv.clientWidth || 96, dpr = window.devicePixelRatio || 1;
    if (cv.width !== size * dpr) { cv.width = size * dpr; cv.height = size * dpr; }
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size, size);
    const cam = renderer.getActiveCamera();
    const d = cam.getDirectionOfProjection(), up = cam.getViewUp();
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const norm = v => { const l = Math.hypot(...v) || 1; return v.map(x => x / l); };
    const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const r = norm(cross(d, up)), u = cross(r, d);
    const c = size / 2, L = size * 0.3;
    const items = AXES.map(a => ({ ...a, x: dot(a.dir, r), y: dot(a.dir, u), z: dot(a.dir, d) }))
        .sort((a, b) => b.z - a.z);
    ctx.lineCap = 'round';
    for (const a of items) {
        const ex = c + a.x * L, ey = c - a.y * L;
        ctx.globalAlpha = a.z > 0.3 ? 0.45 : 1;
        ctx.strokeStyle = ctx.fillStyle = a.color;
        ctx.lineWidth = 2.5;
        ctx.beginPath(); ctx.moveTo(c, c); ctx.lineTo(ex, ey); ctx.stroke();
        ctx.font = '600 12px Bahnschrift, "Segoe UI", sans-serif';
        ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText(a.label, c + a.x * (L + 12), c - a.y * (L + 12));
    }
    ctx.globalAlpha = 1;
}
})(window);
