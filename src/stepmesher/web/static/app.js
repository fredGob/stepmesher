// stepmesher pick : deroule Piece -> Aretes -> Faces regulieres -> Maillage -> Resultat.
// Presentation de fe_solver (rail d'etapes, panneau a gauche, vue 3D a droite).
(function () {
'use strict';
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const num = (x, d = 0) => (x == null || !Number.isFinite(+x) ? '–' :
    (+x).toLocaleString('fr-FR', { minimumFractionDigits: d, maximumFractionDigits: d }));
const size = b => (b > 1e6 ? `${num(b / 1e6, 1)} Mo` : b > 1e3 ? `${num(b / 1e3, 0)} ko` : `${b} o`);

const STEPS = [
    { id: 'part', label: 'Pièce', role: 'var(--ink)' },
    { id: 'source', label: 'Face source', role: 'var(--source)' },
    { id: 'edges', label: 'Arêtes', role: 'var(--keep)' },
    { id: 'faces', label: 'Faces régulières', role: 'var(--regular)' },
    { id: 'mesh', label: 'Maillage', role: 'var(--mesh)' },
    { id: 'result', label: 'Résultat', role: 'var(--ok)' },
];
const OK = new Set(['OK', 'OK_APPROX', 'OK_TET']);

const S = {
    step: 'part', scene: null, loading: false, error: null, version: 0,
    edges: new Map(), faces: new Set(), source: null, nextChain: 0, undo: [],
    mode: 'keep', chainMode: false, elements: 'sc8r',
    job: null, log: [], logSince: 0, result: null, saved: '', seeThrough: false,
};

// ================= outils =================
function toast(msg, isError) {
    const t = $('toast');
    t.textContent = msg;
    t.classList.toggle('error', !!isError);
    t.classList.add('show');
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => t.classList.remove('show'), isError ? 7000 : 3500);
}
function busy(text) {
    $('busy').hidden = !text;
    $('busy-text').textContent = text || '';
}
async function api(url, opts) {
    const r = await fetch(url, opts);
    let data;
    try { data = await r.json(); } catch (e) { throw new Error(`Réponse illisible du serveur (${r.status})`); }
    if (!r.ok) throw new Error(data.error || `Erreur du serveur (${r.status})`);
    return data;
}
const post = (url, body) => api(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });

function counts() {
    let keep = 0, remove = 0;
    const chains = new Set();
    for (const v of S.edges.values()) {
        if (v.action === 'remove') remove++; else keep++;
        if (v.chain >= 0) chains.add(v.chain);
    }
    return { keep, remove, chains: chains.size, faces: S.faces.size };
}

// ================= deroule =================
function stepState(id) {
    const c = counts();
    const running = S.job && S.job.running;
    switch (id) {
        case 'part': return S.scene ? 'done' : 'todo';
        case 'source': return !S.scene ? 'locked' : S.source != null ? 'done' : 'todo';
        case 'edges': return !S.scene ? 'locked' : c.keep + c.remove ? 'done' : 'todo';
        case 'faces': return !S.scene ? 'locked' : c.faces ? 'done' : 'todo';
        case 'mesh': return !S.scene ? 'locked' : running ? 'todo' : S.result ? 'done' : 'todo';
        case 'result': return !S.result ? 'locked' : OK.has(S.result.status) ? 'done' : 'warn';
    }
    return 'todo';
}
function stepSummary(id) {
    const c = counts();
    switch (id) {
        case 'part': return S.scene ? S.scene.step : S.loading ? 'lecture…' : '';
        case 'source': return !S.scene ? '' : S.source != null ? `côté face ${S.source}` : 'automatique';
        case 'edges': return !S.scene ? '' : c.keep + c.remove ? `${c.keep} à garder, ${c.remove} à supprimer` : 'aucune';
        case 'faces': return !S.scene ? '' : c.faces ? `${c.faces} face${c.faces > 1 ? 's' : ''}` : 'aucune';
        case 'mesh': return S.job && S.job.running ? `en cours… ${num(S.job.elapsed)} s` : S.result ? 'fait' : '';
        case 'result': return S.result ? `${S.result.status} · ${num(S.result.n_elements)} él.` : '';
    }
    return '';
}
const prevState = {};
function initRail() {
    $('rail').innerHTML = STEPS.map((s, i) =>
        `<li class="station" data-step="${s.id}" style="--role:${s.role}">` +
        `<button type="button"><span class="num">${i + 1}</span><span class="txt">` +
        `<span class="label">${s.label}</span><span class="sum"></span></span></button>` +
        '<span class="scan"></span></li>').join('');
    $('rail').addEventListener('click', e => {
        const li = e.target.closest('.station');
        if (li && li.dataset.state !== 'locked') goto(li.dataset.step);
    });
    $('prev').addEventListener('click', () => { const i = STEPS.findIndex(s => s.id === S.step); if (i > 0) goto(STEPS[i - 1].id); });
    $('next').addEventListener('click', () => {
        const i = STEPS.findIndex(s => s.id === S.step);
        if (i < STEPS.length - 1 && stepState(STEPS[i + 1].id) !== 'locked') goto(STEPS[i + 1].id);
    });
}
function updateRail() {
    for (const li of $('rail').children) {
        const id = li.dataset.step, st = stepState(id);
        if (st === 'done' && prevState[id] && prevState[id] !== 'done') {
            li.classList.remove('just-done');
            void li.offsetWidth;
            li.classList.add('just-done');
            setTimeout(() => li.classList.remove('just-done'), 700);
        }
        prevState[id] = st;
        li.dataset.state = st;
        const btn = li.querySelector('button');
        if (S.step === id) { li.setAttribute('data-current', ''); btn.setAttribute('aria-current', 'step'); }
        else { li.removeAttribute('data-current'); btn.removeAttribute('aria-current'); }
        btn.setAttribute('aria-disabled', st === 'locked' ? 'true' : 'false');
        li.querySelector('.sum').textContent = stepSummary(id);
    }
    $('project-label').textContent = S.scene ? S.scene.step : S.loading ? 'lecture…' : 'aucune pièce';
    $('project-label').title = S.scene ? S.scene.path : '';
    const i = STEPS.findIndex(s => s.id === S.step);
    const prev = STEPS[i - 1], next = STEPS[i + 1];
    $('prev').textContent = prev ? `Précédent : ${prev.label}` : '';
    $('next').textContent = next && stepState(next.id) !== 'locked' ? `Suivant : ${next.label}` : '';
    const saved = $('saved');
    saved.textContent = S.saved === 'ok' ? 'sélection enregistrée' : S.saved === 'saving' ? 'enregistrement…' :
        S.saved === 'error' ? 'non enregistrée' : '';
    saved.className = 'saved ' + (S.saved || '');
    const running = S.job && S.job.running;
    $('run-chip').hidden = !(running && S.step !== 'mesh');
    $('run-chip-text').textContent = running ? `Maillage en cours… ${num(S.job.elapsed)} s` : '';
    $('work').classList.toggle('wide', S.step === 'mesh' && !!running);
}
function goto(id) {
    S.step = id;
    Scene.setPickMode(id === 'edges' ? 'edge' : id === 'faces' || id === 'source' ? 'face' : 'none');
    if (id === 'result' && Scene.hasMesh()) setDisplay('mesh');
    else if ((id === 'edges' || id === 'faces' || id === 'source') && Scene.display() === 'mesh') setDisplay('geometry');
    render();
}

// ================= panneau =================
function render() {
    const el = $('step');
    el.innerHTML = PANELS[S.step]();
    if (BIND[S.step]) BIND[S.step](el);
    updateRail();
    updateLegend();
    $('empty').hidden = !!S.scene || S.loading;
    $('display-tools').hidden = !Scene.hasMesh();
    for (const b of document.querySelectorAll('[data-display]'))
        b.setAttribute('aria-pressed', String(b.dataset.display === Scene.display()));
    $('see-through').setAttribute('aria-pressed', String(S.seeThrough));
}

const PANELS = {
    part() {
        if (!S.scene) {
            return `<h1>Pièce</h1>
            <p class="lead">${S.loading ? 'Lecture de la pièce en cours…' : 'Choisissez le fichier STEP à mailler.'}</p>
            ${S.loading ? '<div class="bar indeterminate"><i></i></div>' : ''}
            ${S.error ? `<p class="note error">${esc(S.error)}</p>` : ''}
            ${openBlock()}`;
        }
        const sc = S.scene;
        return `<h1>Pièce</h1>
        <p class="lead">La sélection (arêtes, faces) est enregistrée à chaque changement dans un fichier à côté
          du STEP, lu automatiquement par <code>stepmesher mesh</code>.</p>
        <dl class="facts">
          <dt>Fichier</dt><dd>${esc(sc.step)}</dd>
          <dt>Dossier</dt><dd class="path">${esc(sc.folder)}</dd>
          <dt>Faces</dt><dd>${num(sc.n_faces)}${sc.failed_faces.length ? ` <span class="muted">(${sc.failed_faces.length} non affichée(s))</span>` : ''}</dd>
          <dt>Arêtes</dt><dd>${num(sc.n_curves)}</dd>
          <dt>Diagonale</dt><dd>${num(sc.diag, 0)} mm</dd>
          <dt>Sélection</dt><dd class="path">${esc(sc.keep_file.split(/[\\/]/).pop())}</dd>
        </dl>
        ${sc.selection && sc.selection.message ? `<p class="note">${esc(sc.selection.message)}</p>` : ''}
        <h2>Autre pièce</h2>
        ${openBlock()}`;
    },
    source() {
        return `<h1>Face source</h1>
        <p class="lead">Le côté source de la tôle est maillé en quads, puis balayé selon sa normale jusqu'à
          l'autre peau : un élément SC8R dans l'épaisseur. <b>Un seul clic suffit</b> : cliquez UNE face de
          ce côté, <b>tout le côté qui la porte</b> devient la source.</p>
        <dl class="counts one"><div class="source"><dt>côté source</dt>
          <dd>${S.source != null ? `côté de la face ${S.source}` : 'automatique'}</dd></div></dl>
        <p class="hint">${S.source != null
            ? 'Toutes les faces de ce côté suivent : inutile de les cliquer (seule la face cliquée est colorée). '
              + 'Un clic sur une autre face change de côté ; sur la même face, retour au choix automatique.'
            : 'Automatique : peau la moins découpée si l\'épaisseur varie, sinon la peau intérieure.'}</p>
        <div class="actions">
          <button type="button" class="secondary" id="undo" ${S.undo.length ? '' : 'disabled'}>Annuler</button>
          <button type="button" class="ghost danger" id="clear-source" ${S.source != null ? '' : 'disabled'}>Automatique</button>
        </div>
        <details class="help"><summary>Quel côté choisir ?</summary>
          <p>Celui dont le maillage doit être le plus propre, en général la face moule (non usinée) d'une
          pièce composite : les marches d'épaisseur sont alors reportées sur l'autre peau.</p>
          <p>Une face de chant (tranche) ne désigne aucun côté : le choix reste automatique.</p>
        </details>`;
    },
    edges() {
        const c = counts();
        return `<h1>Arêtes</h1>
        <p class="lead">Cliquez les arêtes de la pièce. <b>À garder</b> : le maillage aura une rangée de nœuds
          tout le long (lâchers de plis, limites de zones). <b>À supprimer</b> : ligne entre deux faces
          tangentes, ignorée par le maillage.</p>
        <div class="segmented full" role="group" aria-label="Mode">
          <button type="button" data-mode="keep" aria-pressed="${S.mode === 'keep'}">À garder</button>
          <button type="button" data-mode="remove" aria-pressed="${S.mode === 'remove'}">À supprimer</button>
        </div>
        <label class="check"><input type="checkbox" id="chain" ${S.chainMode ? 'checked' : ''}>
          <span>Ligne entière <span class="muted">: prolongée par les arêtes tangentes (ou Maj+clic)</span></span></label>
        <dl class="counts">
          <div class="keep"><dt>à garder</dt><dd>${c.keep}</dd></div>
          <div class="remove"><dt>à supprimer</dt><dd>${c.remove}</dd></div>
          <div><dt>lignes entières</dt><dd>${c.chains}</dd></div>
        </dl>
        <div class="actions">
          <button type="button" class="secondary" id="undo" ${S.undo.length ? '' : 'disabled'}>Annuler</button>
          <button type="button" class="ghost danger" id="clear-edges" ${c.keep + c.remove ? '' : 'disabled'}>Tout effacer</button>
        </div>
        <ul class="keys">
          <li><kbd>Clic</kbd> sur une arête : la choisir, ou la retirer</li>
          <li><kbd>Maj</kbd> + <kbd>clic</kbd> : ligne entière</li>
          <li><kbd>G</kbd> à garder · <kbd>X</kbd> à supprimer · <kbd>Ctrl</kbd> + <kbd>Z</kbd> annuler</li>
          <li>Glisser : tourner · molette : zoom · <kbd>Maj</kbd> + glisser : déplacer</li>
        </ul>`;
    },
    faces() {
        const fs = [...S.faces].sort((a, b) => a - b);
        return `<h1>Faces régulières</h1>
        <p class="lead">Cliquez les faces à mailler en <b>rangées régulières</b> (grille). Les 4 coins sont
          trouvés automatiquement : les plus forts angles du contour. Une face qui ne s'y prête pas est
          maillée en libre, et le résultat dit pourquoi.</p>
        <dl class="counts"><div class="regular"><dt>faces choisies</dt><dd>${fs.length}</dd></div></dl>
        <div class="chips">${fs.length ? fs.map(f => `<span class="chip">Face ${f}<button type="button" data-unface="${f}" title="Retirer">×</button></span>`).join('')
            : '<p class="chips-empty">Aucune face : cliquez une face dans la vue.</p>'}</div>
        <div class="actions">
          <button type="button" class="secondary" id="undo" ${S.undo.length ? '' : 'disabled'}>Annuler</button>
          <button type="button" class="ghost danger" id="clear-faces" ${fs.length ? '' : 'disabled'}>Tout effacer</button>
        </div>
        <details class="help"><summary>Quelles faces choisir ?</summary>
          <p>Les faces à quatre côtés nets : semelles, âmes, pattes, bandes entre deux lignes de lâcher.
          Une face de la peau opposée est reportée sur la peau de référence (même zone).</p>
          <p>Une face à plus de 4 coins, ou dont les côtés opposés diffèrent trop, reste en maillage libre.</p>
        </details>`;
    },
    mesh() {
        const c = counts();
        const running = S.job && S.job.running;
        const els = [['sc8r', 'SC8R'], ['auto', 'Auto'], ['tet', 'Tétra C3D10']];
        return `<h1>Maillage</h1>
        <p class="lead">Lance le maillage de la pièce avec la sélection. Le résultat s'affiche à la fin.</p>
        <div class="field"><span>Éléments</span>
          <div class="segmented full" role="group" aria-label="Éléments">
            ${els.map(([k, l]) => `<button type="button" data-el="${k}" aria-pressed="${S.elements === k}" ${running ? 'disabled' : ''}>${l}</button>`).join('')}
          </div></div>
        <p class="hint">${S.elements === 'sc8r' ? 'Coque épaisse, un élément dans l\'épaisseur.' :
            S.elements === 'tet' ? 'Tétraèdres quadratiques (pièces massives).' :
            'Règles de stepmesher : une pièce non plane part en tétra, sauf si des arêtes ou des faces sont choisies (SC8R).'}</p>
        <dl class="facts">
          <dt>Source</dt><dd>${S.source != null ? `côté de la face ${S.source}` : 'automatique'}</dd>
          <dt>Sélection</dt><dd>${c.keep} arête(s) à garder, ${c.remove} à supprimer, ${c.faces} face(s) régulière(s)</dd>
          <dt>Sortie</dt><dd class="path">${esc(S.scene ? S.scene.out_dir : '')}</dd>
        </dl>
        <div class="actions">
          ${running ? '<button type="button" class="primary stop" id="stop">Arrêter</button>'
                    : '<button type="button" class="primary" id="go">Mailler</button>'}
        </div>
        ${running ? `<div class="status-line"><span class="run-badge" data-state="running">en cours</span>
            <span class="elapsed" id="elapsed">${num(S.job.elapsed)} s</span></div><div class="bar indeterminate"><i></i></div>` : ''}
        ${S.log.length ? `<details class="log-box" open><summary>Journal</summary><div class="log tall" id="log">${esc(S.log.join('\n'))}</div></details>` : ''}`;
    },
    result() {
        const r = S.result;
        if (!r) return '<h1>Résultat</h1><p class="lead">Pas encore de maillage.</p>';
        const ok = OK.has(r.status);
        const ur = r.user_regular || {};
        const refused = Object.entries(ur.refused || {});
        const q = r.element_type === 'C3D10' || r.element_type === 'C3D4'
            ? ['Qualité min', num(r.tet_q_min, 3)] : ['Jacobien min', num(r.sj_min, 2)];
        return `<div class="run-head"><div class="run-title"><h1>Résultat</h1></div>
          <span class="run-badge" data-state="${ok ? 'done' : 'failed'}">${esc(r.status)}</span></div>
        <dl class="metrics">
          <div><dt>Éléments</dt><dd>${num(r.n_elements)}</dd><small>${esc(r.element_type || '')}</small></div>
          <div><dt>${q[0]}</dt><dd>${q[1]}</dd></div>
          <div><dt>Hors cibles</dt><dd>${r.soft_pct == null ? '–' : num(r.soft_pct, 2) + ' %'}</dd></div>
          <div><dt>Faces régulières</dt><dd>${ur.asked ? `${ur.structured} / ${ur.asked}` : '–'}</dd></div>
          <div><dt>Faces irrégulières</dt><dd>${r.irregular_faces == null ? '–' : num(r.irregular_faces)}</dd></div>
          <div><dt>Durée</dt><dd>${num(r.time_s)} s</dd></div>
        </dl>
        ${!ok && r.reasons.length ? `<p class="note error">${r.reasons.slice(0, 3).map(esc).join('<br>')}</p>` : ''}
        ${r.reference && r.element_type === 'SC8R' ? `<p class="hint">Côté source : ${esc(r.reference)}</p>` : ''}
        ${r.tet_direct_failed ? '<p class="note">Le tétra direct a échoué : maillage SC8R obtenu à la place.</p>' : ''}
        ${refused.length ? `<h2>Faces maillées en libre</h2><ul class="refused">${refused.map(([f, why]) =>
            `<li><b>Face ${esc(f)}</b> : ${esc(why)}</li>`).join('')}</ul>` : ''}
        ${r.mesh_error ? `<p class="note error">Affichage du maillage impossible : ${esc(r.mesh_error)}</p>` : ''}
        ${r.mesh && r.mesh.n_warn ? `<p class="hint">${num(r.mesh.n_warn)} élément(s) hors cibles, en rouge dans la vue.</p>` : ''}
        <h2>Fichiers</h2>
        <ul class="files">${r.files.map(f => `<li><span>${esc(f.name)}</span><span class="size">${size(f.size)}</span></li>`).join('')}</ul>
        <p class="path">${esc(r.out_dir)}</p>
        <div class="actions"><button type="button" class="secondary" id="reveal">Ouvrir le dossier</button>
          <button type="button" class="ghost" id="again">Modifier la sélection</button></div>`;
    },
};

function openBlock() {
    return `<div class="actions"><button type="button" class="secondary" data-browse>Choisir un fichier…</button></div>
        <div class="empty-path"><input type="text" class="path-input" id="path-input" placeholder="ou collez son chemin" spellcheck="false">
        <button type="button" class="secondary" id="path-go">Ouvrir</button></div>`;
}

const BIND = {
    part(el) {
        bindOpen(el);
    },
    source(el) {
        el.querySelector('#undo').addEventListener('click', undo);
        el.querySelector('#clear-source').addEventListener('click', () => { pushUndo(); S.source = null; changed(); });
    },
    edges(el) {
        for (const b of el.querySelectorAll('[data-mode]')) b.addEventListener('click', () => { S.mode = b.dataset.mode; render(); });
        el.querySelector('#chain').addEventListener('change', e => { S.chainMode = e.target.checked; });
        el.querySelector('#undo').addEventListener('click', undo);
        el.querySelector('#clear-edges').addEventListener('click', () => { pushUndo(); S.edges.clear(); changed(); });
    },
    faces(el) {
        for (const b of el.querySelectorAll('[data-unface]'))
            b.addEventListener('click', () => { pushUndo(); S.faces.delete(+b.dataset.unface); changed(); });
        el.querySelector('#undo').addEventListener('click', undo);
        el.querySelector('#clear-faces').addEventListener('click', () => { pushUndo(); S.faces.clear(); changed(); });
    },
    mesh(el) {
        for (const b of el.querySelectorAll('[data-el]')) b.addEventListener('click', () => { S.elements = b.dataset.el; render(); });
        const go = el.querySelector('#go');
        if (go) go.addEventListener('click', startMesh);
        const stop = el.querySelector('#stop');
        if (stop) stop.addEventListener('click', () => post('api/mesh/stop').catch(e => toast(e.message, true)));
        const log = el.querySelector('#log');
        if (log) log.scrollTop = log.scrollHeight;
    },
    result(el) {
        const rv = el.querySelector('#reveal');
        if (rv) rv.addEventListener('click', () => post('api/reveal').catch(e => toast(e.message, true)));
        const ag = el.querySelector('#again');
        if (ag) ag.addEventListener('click', () => goto('edges'));
    },
};

function bindOpen(el) {
    for (const b of el.querySelectorAll('[data-browse]')) b.addEventListener('click', browse);
    const go = el.querySelector('#path-go'), inp = el.querySelector('#path-input');
    if (go && inp) {
        go.addEventListener('click', () => openPath(inp.value));
        inp.addEventListener('keydown', e => { if (e.key === 'Enter') openPath(inp.value); });
    }
}

// ================= selection =================
function pushUndo() {
    S.undo.push({ edges: new Map([...S.edges].map(([k, v]) => [k, { ...v }])), faces: new Set(S.faces), source: S.source });
    if (S.undo.length > 200) S.undo.shift();
}
function undo() {
    const u = S.undo.pop();
    if (!u) return;
    S.edges = u.edges; S.faces = u.faces; S.source = u.source;
    changed();
}
function sceneSelection() {
    Scene.setSelection([...S.edges].map(([c, v]) => [c, v.action]), S.faces, S.source);
}
function changed() {
    sceneSelection();
    render();
    scheduleSave();
}
let saveTimer = 0;
function scheduleSave() {
    S.saved = 'saving';
    clearTimeout(saveTimer);
    saveTimer = setTimeout(saveNow, 350);
}
async function saveNow() {
    clearTimeout(saveTimer);
    try {
        await post('api/selection', {
            edges: [...S.edges].map(([c, v]) => ({ c, action: v.action, chain: v.chain })),
            faces: [...S.faces],
            source: S.source,
        });
        S.saved = 'ok';
    } catch (e) {
        S.saved = 'error';
        toast(`Sélection non enregistrée : ${e.message}`, true);
    }
    updateRail();
}

async function pickEdge(curve, chain) {
    let curves = [curve];
    let cid = -1;
    if (chain) {
        try { curves = (await api(`api/chain?c=${curve}`)).curves; } catch (e) { toast(e.message, true); return; }
        if (!curves.length) curves = [curve];
    }
    pushUndo();
    const act = S.mode;
    if (curves.length > 1) {
        const all = curves.every(c => S.edges.has(c) && S.edges.get(c).action === act);
        if (all) curves.forEach(c => S.edges.delete(c));
        else { cid = S.nextChain++; curves.forEach(c => S.edges.set(c, { action: act, chain: cid })); }
        toast(all ? `Ligne retirée (${curves.length} arêtes)` : `Ligne entière : ${curves.length} arêtes ${act === 'keep' ? 'à garder' : 'à supprimer'}`);
    } else {
        const cur = S.edges.get(curve);
        if (cur && cur.action === act) S.edges.delete(curve);
        else S.edges.set(curve, { action: act, chain: -1 });
    }
    changed();
}
function pickFace(face) {
    pushUndo();
    if (S.faces.has(face)) S.faces.delete(face); else S.faces.add(face);
    changed();
}
function pickSource(face) {
    pushUndo();
    const before = S.source;
    S.source = before === face ? null : face;
    changed();
    toast(S.source == null ? 'Source : choix automatique'
        : before == null ? `Tout le côté de la face ${face} sera la source (inutile de cliquer les autres faces)`
        : `Source déplacée sur le côté de la face ${face}`);
}

function onPick(info, e) {
    if (!info) return;
    if (info.kind === 'edge' && S.step === 'edges') pickEdge(info.curve, S.chainMode || e.shiftKey);
    else if (info.kind === 'face' && S.step === 'faces') pickFace(info.face);
    else if (info.kind === 'face' && S.step === 'source') pickSource(info.face);
}
function onHover(info, x, y) {
    const tip = $('tip');
    if (!info) { tip.hidden = true; return; }
    let html;
    if (info.kind === 'edge') {
        const v = S.edges.get(info.curve);
        html = `<b>Arête ${info.curve}</b> · ${num(Scene.curveLength(info.curve), 1)} mm` +
            (v ? ` · ${v.action === 'keep' ? 'à garder' : 'à supprimer'}` : '');
    } else {
        html = `<b>Face ${info.face}</b>` + (info.face === S.source ? ' · source' : '') +
            (S.faces.has(info.face) ? ' · régulière' : '');
    }
    tip.innerHTML = html;
    const r = $('stage').getBoundingClientRect();
    tip.style.left = `${x - r.left}px`;
    tip.style.top = `${y - r.top}px`;
    tip.hidden = false;
}

function updateLegend() {
    const L = $('legend');
    if (!S.scene) { L.innerHTML = ''; return; }
    const it = (c, t) => `<span><i style="--c:${c}"></i>${t}</span>`;
    L.innerHTML = Scene.display() === 'mesh'
        ? it('#b0caE8', 'Élément') + it('#de4034', 'Hors cibles') + it('var(--keep)', 'Arête gardée')
        : it('var(--keep)', 'À garder') + it('var(--remove)', 'À supprimer') + it('#80a6e6', 'Face régulière') +
          it('#4aa8a0', 'Face source (tout son côté)');
}

function setDisplay(d) {
    Scene.setDisplay(d);
    for (const b of document.querySelectorAll('[data-display]'))
        b.setAttribute('aria-pressed', String(b.dataset.display === Scene.display()));
    updateLegend();
}

// ================= piece =================
async function browse() {
    busy('Choix du fichier (fenêtre de votre poste)…');
    try {
        const r = await post('api/open', { browse: true });
        if (r.cancelled) return;
        afterOpen();
    } catch (e) {
        toast(e.message, true);
    } finally {
        busy('');
    }
}
async function openPath(p) {
    if (!p || !p.trim()) { toast('Collez le chemin du fichier STEP', true); return; }
    try { await post('api/open', { path: p.trim() }); afterOpen(); } catch (e) { toast(e.message, true); }
}
function afterOpen() {
    S.scene = null; S.result = null; S.job = null; S.log = []; S.logSince = 0;
    S.edges = new Map(); S.faces = new Set(); S.source = null; S.undo = []; S.saved = '';
    S.loading = true; S.error = null;
    S.step = 'part';
    render();
    pollLoad();
}

async function pollLoad() {
    let st;
    try { st = await api('api/state'); } catch (e) { setTimeout(pollLoad, 1000); return; }
    S.loading = st.loading; S.error = st.error;
    if (st.loading) {
        busy(`Lecture de ${st.step}…`);
        render();
        setTimeout(pollLoad, 500);
        return;
    }
    busy('');
    if (st.ready && st.version !== S.version) await loadScene(st.version);
    if (st.mesh && st.mesh.running) { S.job = st.mesh; pollMesh(); }
    render();
}

async function loadScene(version) {
    busy('Affichage de la pièce…');
    try {
        const g = await api('api/scene');
        Scene.setPart(g);
        S.version = version;
        const { pts, tri, triFace, curveTags, curveOff, curvePts, ...meta } = g;
        S.scene = meta;
        S.edges = new Map();
        S.faces = new Set(g.selection.faces || []);
        S.source = g.selection.source == null ? null : g.selection.source;
        for (const e of g.selection.edges || []) {
            S.edges.set(e.c, { action: e.action, chain: e.chain });
            if (e.chain >= S.nextChain) S.nextChain = e.chain + 1;
        }
        sceneSelection();
        S.step = 'source';
        Scene.setPickMode('face');
        if (g.has_result) await loadResult(false);
    } catch (e) {
        toast(e.message, true);
    } finally {
        busy('');
    }
}

// ================= maillage =================
async function startMesh() {
    await saveNow();
    try {
        S.job = await post('api/mesh', { elements: S.elements });
        S.log = []; S.logSince = 0;
        S.result = null;
        Scene.clearMesh();
        render();
        pollMesh();
    } catch (e) {
        toast(e.message, true);
    }
}
let meshTimer = 0;
async function pollMesh() {
    clearTimeout(meshTimer);
    let st;
    try { st = await api(`api/mesh/status?since=${S.logSince}`); } catch (e) { meshTimer = setTimeout(pollMesh, 1500); return; }
    if (st.none) return;
    S.job = st;
    if (st.lines && st.lines.length) {
        S.log.push(...st.lines);
        S.logSince = st.since + st.lines.length;
    }
    if (S.step === 'mesh') {
        const log = $('log');
        if (log && st.lines && st.lines.length) {
            const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 30;
            log.textContent = S.log.join('\n');
            if (atEnd) log.scrollTop = log.scrollHeight;
        } else if (!log && S.log.length) render();
        const el = $('elapsed');
        if (el) el.textContent = `${num(st.elapsed)} s`;
    }
    updateRail();
    if (st.running) { meshTimer = setTimeout(pollMesh, 700); return; }
    render();
    await loadResult(true);
}
async function loadResult(show) {
    try {
        const r = await api('api/result');
        if (r.none) {
            if (show) toast(S.job && S.job.stopped ? 'Maillage arrêté.' : 'Maillage interrompu : voir le journal.', !(S.job && S.job.stopped));
            return;
        }
        S.result = r;
        if (r.mesh) {
            Scene.setMesh(r.mesh);
            if (show) { goto('result'); setDisplay('mesh'); }
        } else if (show) goto('result');
        render();
    } catch (e) {
        toast(e.message, true);
    }
}

// ================= vue =================
function initView() {
    Scene.init($('view'), $('triad'));
    Scene.onPick = onPick;
    Scene.onHover = onHover;
    for (const b of document.querySelectorAll('[data-view]')) b.addEventListener('click', () => Scene.setView(b.dataset.view));
    for (const b of document.querySelectorAll('[data-display]')) b.addEventListener('click', () => {
        if (b.dataset.display === 'geometry' && S.step === 'result') { setDisplay('geometry'); return; }
        setDisplay(b.dataset.display);
    });
    $('see-through').addEventListener('click', () => {
        S.seeThrough = !S.seeThrough;
        Scene.setSeeThrough(S.seeThrough);
        $('see-through').setAttribute('aria-pressed', String(S.seeThrough));
    });
    $('run-chip').addEventListener('click', () => goto('mesh'));
    $('open-other').addEventListener('click', () => { goto('part'); browse(); });
    $('empty-open').addEventListener('click', browse);
    $('empty-path-go').addEventListener('click', () => openPath($('empty-path-input').value));
    $('empty-path-input').addEventListener('keydown', e => { if (e.key === 'Enter') openPath(e.target.value); });
    document.addEventListener('keydown', e => {
        if (e.target.matches('input, textarea')) return;
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); return; }
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') { e.preventDefault(); saveNow(); return; }
        if (S.step === 'edges' && !e.ctrlKey && !e.metaKey) {
            const k = e.key.toLowerCase();
            if (k === 'g' || k === 'x') { S.mode = k === 'g' ? 'keep' : 'remove'; render(); }
        }
    });
}

// essais automatiques (navigateur pilote) : etat lisible
window.SM = { S, goto, counts };

initRail();
initView();
render();
pollLoad();
})();
