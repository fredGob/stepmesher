// Pilote la page de `stepmesher pick` (tests/test_web.py) : node web_drive.js URL PREFIXE_PNG
// Clic sur une arête du contour (à garder), clic sur la face du dessus (régulière), « Mailler »
// en SC8R, attente du résultat ; écrit l'état final en JSON sur la dernière ligne.
const { chromium } = require('playwright');
(async () => {
    const [url, out] = process.argv.slice(2);
    const b = await chromium.launch({ args: ['--use-gl=swiftshader', '--enable-unsafe-swiftshader'] });
    const p = await b.newPage({ viewport: { width: 1400, height: 850 }, deviceScaleFactor: 1 });
    const errors = [];
    p.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
    p.on('pageerror', e => errors.push('pageerror: ' + e.message));
    await p.goto(url);
    await p.waitForFunction(() => window.SM && window.SM.S.scene, null, { timeout: 120000 });
    await p.waitForTimeout(300);
    // face source (étape ouverte au chargement) : vue de dessous, clic au centre = face du dessous
    await p.click('[data-view="bottom"]');
    await p.waitForTimeout(200);
    const center = await p.evaluate(() => {
        const r = document.getElementById('view').getBoundingClientRect();
        return [r.left + r.width / 2, r.top + r.height / 2];
    });
    await p.mouse.move(center[0], center[1]);
    await p.waitForTimeout(100);
    await p.mouse.click(center[0], center[1]);
    await p.waitForTimeout(200);
    const source = await p.evaluate(() => window.SM.S.source);
    // arêtes : une arête visible (son milieu à l'écran pointe bien sur elle)
    await p.click('.station[data-step="edges"] button');
    await p.click('[data-view="iso"]');
    await p.waitForTimeout(200);
    let edge = null;
    for (const c of await p.evaluate(() => Scene.curves())) {
        const xy = await p.evaluate(c => Scene.curveScreen(c), c);
        if (!xy) continue;
        const hit = await p.evaluate(([x, y]) => { const f = Scene.faceAt(x, y); return f == null ? null : Scene.curveAt(x, y, f); }, xy);
        if (hit === c) { edge = xy; break; }
    }
    if (!edge) throw new Error('aucune arête cliquable');
    await p.mouse.move(edge[0], edge[1]);
    await p.waitForTimeout(100);
    await p.mouse.click(edge[0], edge[1]);
    await p.waitForTimeout(200);
    const edges = await p.evaluate(() => window.SM.counts());
    // faces : vue de dessus, clic au centre de la vue = face du dessus (z = 2)
    await p.click('.station[data-step="faces"] button');
    await p.click('[data-view="top"]');
    await p.waitForTimeout(200);
    const target = await p.evaluate(() => {
        const r = document.getElementById('view').getBoundingClientRect();
        const c = [r.left + r.width / 2, r.top + r.height / 2];
        return { f: Scene.faceAt(c[0], c[1]), xy: c };
    });
    await p.mouse.move(target.xy[0], target.xy[1]);
    await p.waitForTimeout(100);
    await p.mouse.click(target.xy[0], target.xy[1]);
    await p.waitForTimeout(600);                    // enregistrement différé
    const faces = await p.evaluate(() => window.SM.S.faces.size);
    await p.screenshot({ path: out + '_faces.png' });
    await p.click('.station[data-step="mesh"] button');
    await p.click('[data-el="sc8r"]');
    await p.click('#go');
    await p.waitForFunction(() => window.SM.S.job && !window.SM.S.job.running && window.SM.S.result, null,
                            { timeout: 800000, polling: 1000 });
    await p.waitForTimeout(800);
    await p.screenshot({ path: out + '_result.png' });
    const result = await p.evaluate(() => {
        const r = window.SM.S.result;
        return { status: r.status, n: r.n_elements, structured: r.user_regular.structured,
                 mesh_tri: r.mesh ? r.mesh.n_tri : 0, reference: r.reference };
    });
    const display = await p.evaluate(() => Scene.display());
    await b.close();
    console.log(JSON.stringify({ errors, source, edges, faces, target: target.f, result, display }));
})().catch(e => { console.error(e); process.exit(1); });
