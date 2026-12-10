import { buildModel, Tracker, inspect, variance } from './model.js';
import { normalizeConfig, feasible } from './solver.js';
import { fairnessVariance } from './pareto.js';
import { explorationKey, previewObjectives } from './preview.js';
import { inferRepositoryUrl } from './config.js';
import { LANGUAGES, getLanguage, setLanguage, t, formatShapeLabel, formatError, applyStaticTranslations } from './i18n.js';
const $ = id => document.getElementById(id);
const COLORS = [
    '#248052', '#3763b3', '#b83b59', '#aa731e', '#157b8b', '#7952b0', '#a44e91', '#697b28',
    '#cf5327', '#274378', '#824d29', '#0f79a3', '#c75d8e', '#4e6775', '#917612', '#872c48', '#5c546e'
];
const SYMBOLS = [
    '▲', '×', '●', '◆', '★', '■', '⬡', '✚',
    '▼', '△', '○', '◇', '☆', '□', '◈', '◎', '✦'
];
const fmt = (v, d = 2) => Number.isFinite(v) ? Number(v.toFixed(d)).toLocaleString('en-US', { maximumFractionDigits: d }) : '—';
// UI state is deliberately independent of the worker's optimization state.
let worker = null;
let config = null;
let shapes = [];
let sampled = 0;
let quickCount = 0;
let results = null;
let selected = null;
let selectedShape = null;
let tracker = null;
let follow = true;
let manual = false;
let hover = -1;
let updateCount = 0;
let quickSummaryState = { key: 'quickSummaryWaiting', params: null };
let statusState = { key: 'statusReady', params: null, kind: '' };
let phaseKey = 'statusReady';
let boardEmptyKey = 'boardEmptyPrompt';
let boardTitleKey = 'boardIdleTitle';
let inspectorKey = 'inspectorIdle';
let shapesStateKey = 'shapesSampling';
// The first pass is independent of the second pass. The UI keeps its
// exploration pool so the variance slider can be changed without a new Worker.
let exploration = null;
let explorationPool = new Map();
let lastWorkerMessage = null;
let minimumByMode = { threshold: 0, thresholdF: 0 };
let previousMode = 'pareto';
let varianceMaximum = 1;
let originalEnvelope = [];
let activeLimit = null;
// Recommend a cap only once, after the first successful quick exploration.
// Subsequent runs must respect the user's existing cap or unlimited setting.
let hasSuggestedInitialLimit = false;
let runKind = null;
let configuredKey = '';
let currentTip = null;
let toastTimer;
const models = new Map();
function toast(s) {
    $('toast').textContent = s;
    $('toast').hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => $('toast').hidden = true, 2600);
}
function setStatus(key, kind = '', params = null) {
    statusState = { key, kind, params };
    const e = $('status');
    e.className = 'status' + (kind ? ' ' + kind : '');
    e.querySelector('span').textContent = t(key, params);
}
function setPhase(key) {
    phaseKey = key;
    $('phaseLabel').textContent = t(key);
}
function setQuickSummary(key, params = null) {
    quickSummaryState = { key, params };
    $('quickSummary').dataset.tip = t(key, params);
}
function currentMode() {
    return document.querySelector('input[name="mode"]:checked').value;
}
function inputs() {
    const mode = currentMode();
    return {
        landMode: $('landMode').value,
        tiles: +$('tiles').value,
        rows: +$('rows').value,
        cols: +$('cols').value,
        k: +$('k').value,
        rule: 'neighbor3x3',
        requireAll: true,
        mode,
        minF: mode === 'threshold' ? +$('minimum').value : 0,
        minS: mode === 'thresholdF' ? +$('minimum').value : 0,
        maxV: $('allV').checked ? null : +$('vLimit').value,
        balance: true,
        balanceMetric: 'separate',
        samples: +$('samples').value,
        candidates: +$('candidates').value,
        depth: +$('depth').value,
        seed: +$('seed').value
    };
}
function landSize() {
    return Math.max(1, $('landMode').value === 'rect' ? +$('rows').value * +$('cols').value : +$('tiles').value);
}
function updateMinimum() {
    const mode = currentMode();
    $('thresholdFields').hidden = mode === 'pareto';
    if (mode !== previousMode) {
        if (previousMode !== 'pareto') {
            minimumByMode[previousMode] = +$('minimum').value;
        }
        $('minimum').value = minimumByMode[mode] ?? 0;
        previousMode = mode;
    }
    const maximum = Math.min(2000, 8 * landSize());
    const value = Math.max(0, Math.min(maximum, Math.round(+$('minimum').value || 0)));
    $('minimum').max = maximum;
    $('minimumSlider').max = maximum;
    $('minimumSlider').value = value;
    $('minimumAverage').textContent = t('minAverage', { avg: fmt(value / landSize()) });
    $('minimumLabel').textContent = t(mode === 'thresholdF' ? 'minLabelStrange' : 'minLabelPlump');
}
function updateControls() {
    const k = +$('k').value;
    const auto = $('landMode').value === 'auto';
    $('autoFields').hidden = !auto;
    $('rectFields').hidden = auto;
    $('shapeSearchFields').hidden = !auto;
    $('kValue').textContent = t('cropCountUnit', { k });
    $('legend').innerHTML = Array.from({ length: k }, (_, i) => `<span><i style="background:${COLORS[i]}"></i>${SYMBOLS[i]} T${i + 1}</span>`).join('');
    updateMinimum();
    updateStageControls();
}
function solutionKey(s) {
    return s ? `${s.shapeId}/${s.grid.join('')}` : '';
}
function showSolution(sol, { auto = false, manualEdit = false } = {}) {
    if (!sol)
        return;
    const shape = shapes.find(s => s.id === sol.shapeId);
    if (!shape)
        return;
    const changed = solutionKey(selected) !== solutionKey(sol) || !tracker;
    selected = sol;
    selectedShape = shape;
    manual = manualEdit;
    if (!auto)
        follow = false;
    if (changed || manualEdit) {
        let model = models.get(shape.id);
        if (!model) {
            model = buildModel(shape.coords, config.rule);
            models.set(shape.id, model);
        }
        tracker = new Tracker(model, sol.grid, config.k);
        hover = -1;
        renderBoard();
    }
    renderMetrics();
    renderDistribution();
    updateFollow();
}
function updateFollow() {
    $('follow').classList.toggle('active', follow);
    $('follow').textContent = t(follow ? 'followBtnActive' : 'followBtn');
}
function isScorePareto() {
    return config?.mode === 'pareto';
}
function bestDefault() {
    if (!results) {
        return null;
    }
    if (isScorePareto() && results.knee) {
        return results.knee.solution;
    }
    return results.best;
}
function resetMetricTips() {
    $('capSHelp').dataset.tip = t('capSTipBase');
    $('capFHelp').dataset.tip = t('capFTipBase');
    $('uniformityHelp').dataset.tip = t('uniformityTipBase');
}
function renderMetrics() {
    if (!tracker)
        return;
    const { s, f, model } = tracker, n = model.n;
    $('metricS').textContent = s;
    $('metricF').textContent = f;
    $('metricSum').textContent = s + f;
    $('avgS').textContent = fmt(s / n);
    $('avgF').textContent = fmt(f / n);
    $('avgSum').textContent = fmt((s + f) / n);
    $('capSHelp').dataset.tip = t('capSTipDetail', { cap: model.capS, avg: fmt(model.capS / n) });
    $('capFHelp').dataset.tip = t('capFTipDetail', { cap: model.capF, avg: fmt(model.capF / n) });
    const fairness = fairnessVariance(tracker);
    $('uniformityHelp').dataset.tip = t('uniformityTipDetail', { varS: fmt(variance(tracker.sCrop)), varF: fmt(variance(tracker.fCrop)) });
    $('metricObjective').textContent = fmt(fairness);
    const limits = [];
    if (activeLimit != null) {
        limits.push(`V ≤ ${fmt(activeLimit, 4)}`);
    }
    if (config.mode === 'threshold') {
        limits.push(`F ≥ ${config.minF}`);
    }
    if (config.mode === 'thresholdF') {
        limits.push(`S ≥ ${config.minS}`);
    }
    const valid = feasible(tracker, config);
    $('metricObjectiveLabel').textContent = limits.length ? `${t(valid ? 'constraintMet' : 'constraintMissed')} ${limits.join(' · ')}` : t('objectiveLowerBetter');
    $('metricObjectiveLabel').classList.toggle('warning-text', !valid);
    const tags = [];
    if (manual)
        tags.push(t('tagManual'));
    else if (follow)
        tags.push(t('tagAutoFollow'));
    else
        tags.push(t('tagSelected'));
    if (config.requireAll && !tracker.allUsed())
        tags.push(t('tagMissingCrop'));
    $('boardTitle').textContent = `${formatShapeLabel(selectedShape)} · ${tags.join(' · ')}`;
}
function renderBoard() {
    if (!tracker)
        return;
    const { model, grid, sCell, fCell } = tracker, svg = $('board'), wrap = $('boardWrap');
    $('boardEmpty').hidden = true;
    const cell = 58, pad = 8, W = model.cols * cell + 2 * pad, H = model.rows * cell + 2 * pad;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const desired = Math.min(W, Math.max(200, wrap.clientWidth - 28));
    const actual = Math.max(desired, model.cols * 29);
    svg.style.width = `${actual}px`;
    svg.style.height = `${actual * H / W}px`;
    wrap.classList.toggle('scroll-board', actual > wrap.clientWidth - 20);
    let h = '';
    model.coords.forEach(([r, c], i) => {
        const x = pad + c * cell, y = pad + r * cell, v = grid[i], color = COLORS[v];
        h += `<g class="farm-cell" data-i="${i}" tabindex="0" role="button" aria-label="${t('cellAria', { r: r + 1, c: c + 1, crop: v + 1, s: sCell[i], f: fCell[i] })}"><rect class="tile-outline" x="${x + 2}" y="${y + 2}" width="54" height="54" rx="7" fill="${color}" fill-opacity=".21" stroke="${color}" stroke-width="1.1"/><text x="${x + 7}" y="${y + 13}" font-size="10" fill="#344b35" font-weight="700">T${v + 1}</text><text x="${x + 29}" y="${y + 35}" text-anchor="middle" fill="${color}" font-size="24" font-weight="800">${SYMBOLS[v]}</text><text x="${x + 8}" y="${y + 49}" fill="#215f3d" font-size="13" font-weight="800">${sCell[i]}</text><text x="${x + 50}" y="${y + 49}" text-anchor="end" fill="#865616" font-size="13" font-weight="800">${fCell[i]}</text></g>`;
    });
    svg.innerHTML = h + '<g id="overlay" pointer-events="none"></g>';
    renderHover(-1);
}
function renderHover(i) {
    if (!tracker)
        return;
    hover = i;
    const o = $('overlay');
    if (!o)
        return;
    if (i < 0) {
        o.innerHTML = '';
        inspectorKey = 'inspectorIdle';
        $('inspector').textContent = t(inspectorKey);
        return;
    }
    const { model, grid, sCell, fCell } = tracker;
    const [r, c] = model.coords[i], center = j => [8 + model.coords[j][1] * 58 + 29, 8 + model.coords[j][0] * 58 + 29];
    const [x, y] = center(i), info = inspect(tracker, i);
    let h = '';
    if (model.rule === 'neighbor3x3') {
        h += `<rect x="${x - 87}" y="${y - 87}" width="174" height="174" rx="8" stroke="#7a9470" stroke-width="2" stroke-dasharray="5 5" opacity=".65" fill="none"/>`;
    }
    for (const j of info.same) {
        const [a, b] = center(j);
        h += `<line x1="${x}" y1="${y}" x2="${a}" y2="${b}" stroke="#a97120" stroke-width="3" stroke-dasharray="4 3" opacity=".85"/><circle cx="${a}" cy="${b}" r="5" fill="#a97120"/>`;
    }
    info.lines.forEach(([a, , b]) => {
        const [x1, y1] = center(a), [x2, y2] = center(b);
        h += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#218455" stroke-width="3.2" stroke-linecap="round" opacity=".92"/>`;
    });
    h += `<rect x="${x - 26}" y="${y - 26}" width="52" height="52" rx="6" stroke="#244a30" stroke-width="2" fill="none"/>`;
    o.innerHTML = h;
    $('inspector').innerHTML = t('inspectorCell', { r: r + 1, c: c + 1, crop: grid[i] + 1, s: sCell[i], f: fCell[i], sum: sCell[i] + fCell[i] });
}
function manualChange(i) {
    if (!tracker || !selected)
        return;
    const g = Array.from(tracker.grid);
    if (tracker.count[g[i]] <= 1) {
        toast(t('toastNeedAllCrops'));
        return;
    }
    g[i] = (g[i] + 1) % config.k;
    showSolution({ ...selected, grid: g }, { manualEdit: true });
    renderHover(i);
    renderFront();
    renderShapes();
}
function renderDistribution() {
    if (!tracker) {
        $('distribution').innerHTML = `<div class="empty small">${t(exploration ? 'distNoFeasible' : 'distWaiting')}</div>`;
        return;
    }
    const { sCrop, fCrop, count } = tracker, max = Math.max(1, ...Array.from(sCrop, (x, i) => x + fCrop[i]));
    $('distribution').innerHTML = Array.from(sCrop, (s, i) => {
        const f = fCrop[i], n = count[i], sum = s + f;
        return `<div class="dist-row"><div class="dist-head"><b><i class="crop-dot" style="background:${COLORS[i]}"></i>T${i + 1} ${SYMBOLS[i]}</b><span>${t('distTilesPct', { n, pct: fmt(n / tracker.model.n * 100, 1) })}</span></div><div class="dist-bar"><i style="width:${100 * s / max}%;background:var(--s)"></i><i style="width:${100 * f / max}%;background:var(--f)"></i></div><div class="dist-counts"><span class="row-label">${t('distTotal')}</span><span class="s-color">S ${s}</span><span class="f-color">F ${f}</span><b>${t('distSum', { sum })}</b></div><div class="dist-detail"><span class="row-label">${t('distAvg')}</span><span class="s-color">${n ? fmt(s / n) : '—'}</span><span class="f-color">${n ? fmt(f / n) : '—'}</span><b>${n ? fmt(sum / n) : '—'}</b></div></div>`;
    }).join('');
}
// The 2D envelope is separate from the quick-exploration projection.
function visibleFront() {
    if (!results)
        return [];
    const points = $('frontView').value === 'envelope'
        ? results.envelope || []
        : results.front || [];
    if ($('frontSort').value === 'fairness') {
        return [...points].sort((a, b) => a.fairness - b.fairness || b.s + b.f - a.s - a.f);
    }
    if ($('frontSort').value === 'sum') {
        return [...points].sort((a, b) => b.s + b.f - a.s - a.f || a.fairness - b.fairness);
    }
    return points;
}
function selectFront(index) {
    const solution = visibleFront()[index];
    if (!solution)
        return;
    showSolution(solution);
    renderFront();
    renderShapes();
}
function colorForVariance(value, low, high) {
    const span = Math.log1p(high) - Math.log1p(low);
    const fraction = span > 0 ? (Math.log1p(value) - Math.log1p(low)) / span : 0;
    const t = Math.max(0, Math.min(1, fraction));
    const lowColor = [33, 107, 66];
    const highColor = [181, 200, 154];
    return `rgb(${lowColor.map((v, i) => Math.round(v + t * (highColor[i] - v))).join(',')})`;
}
function renderKnee() {
    const knee = isScorePareto() ? results?.knee : null;
    $('kneeLegend').hidden = !knee;
    if (!knee)
        return;
    const point = knee.solution;
    $('kneeHelp').dataset.tip = t('kneeTipDetail', { s: point.s, f: point.f, sum: point.s + point.f, v: fmt(point.fairness) });
}
function renderFront() {
    const fullFairness = $('frontView').value === 'full';
    $('paretoPanel').hidden = false;
    $('frontViewControls').hidden = false;
    const solutions = visibleFront();
    const labels = [t('chartAxisS'), t('chartAxisF')];
    const knee = isScorePareto() ? results?.knee?.solution : null;
    const kneeKey = solutionKey(knee);
    const activeKey = solutionKey(selected);
    const pointValues = point => [point.s, point.f];
    const varianceLow = 0;
    const varianceHigh = activeLimit ?? Math.max(0, ...solutions.map(point => point.fairness), knee?.fairness ?? 0);
    renderKnee();
    $('referenceLegend').hidden = !(originalEnvelope.length > 1 && (activeLimit != null || config?.mode !== 'pareto'));
    $('frontCount').textContent = activeLimit == null
        ? t('frontCount', { count: solutions.length })
        : t('frontCountCap', { count: solutions.length, cap: fmt(activeLimit, 4) });
    $('frontEmpty').hidden = solutions.length > 0;
    $('frontEmpty').textContent = t(exploration ? 'frontEmptyNone' : 'frontEmptyWaiting');
    $('frontHead').innerHTML = `<tr><th>${t('frontHeadSol')}</th><th>${t('frontHeadS')}</th><th>${t('frontHeadF')}</th><th>${t('frontHeadSum')}</th><th>${t('frontHeadV')}</th><th>${t('frontHeadShape')}</th></tr>`;
    const scrollTop = $('frontScroll').scrollTop;
    $('frontBody').innerHTML = solutions.map((point, index) => {
        const key = solutionKey(point);
        const isKnee = key === kneeKey;
        const isSelected = !manual && key === activeKey;
        const shape = shapes.find(item => item.id === point.shapeId);
        const shapeLabel = shape ? formatShapeLabel(shape) : '';
        return `<tr class="front-row ${isSelected ? 'selected' : ''}" data-index="${index}" tabindex="0">
            <td>#${index + 1}${isKnee ? ` <span class="knee-ring small-ring" title="${t('kneeLegend')}"></span>` : ''}</td>
            ${pointValues(point).map(value => `<td>${fmt(value)}</td>`).join('')}
            <td>${point.s + point.f}</td><td>${fmt(point.fairness)}</td>
            <td>${shapeLabel}</td></tr>`;
    }).join('');
    $('frontScroll').scrollTop = scrollTop;
    $('frontNote').dataset.tip = t(fullFairness ? 'frontNoteFull' : 'frontNoteEnvelope');
    $('chartWrap').hidden = false;
    $('varianceLegend').hidden = !solutions.length;
    $('varianceLow').textContent = fmt(varianceLow);
    $('varianceHigh').textContent = fmt(varianceHigh);
    $('varianceHighLabel').textContent = t(activeLimit == null ? 'varianceHighRangeLabel' : 'varianceHighCapLabel');
    renderFrontChart(solutions, labels, pointValues, knee, fullFairness, varianceLow, varianceHigh);
}
function renderFrontChart(solutions, labels, pointValues, knee, fullFairness, varianceLow, varianceHigh) {
    const x0 = 57, y0 = 249, width = 535, height = 218;
    const boundsPoints = fullFairness ? [...solutions, ...(results?.envelope || []), ...originalEnvelope] : [...solutions, ...originalEnvelope];
    const maxX = Math.max(1, ...boundsPoints.map(point => pointValues(point)[0]), knee?.s || 0);
    const maxY = Math.max(1, ...boundsPoints.map(point => pointValues(point)[1]), knee?.f || 0);
    const axisMax = value => {
        const unit = 10 ** Math.floor(Math.log10(value));
        return Math.ceil(value / unit * 2) / 2 * unit;
    };
    const mx = axisMax(maxX), my = axisMax(maxY);
    const X = value => x0 + width * value / mx;
    const Y = value => y0 - height * value / my;
    const activeKey = solutionKey(selected);
    const kneeKey = solutionKey(knee);
    let svg = `<rect x="${x0}" y="${y0 - height}" width="${width}" height="${height}" fill="#f6f8eb"/>`;
    for (let tick = 0; tick <= 4; tick++) {
        const x = mx * tick / 4, y = my * tick / 4;
        svg += `<path d="M${X(x)} ${y0 - height}V${y0} M${x0} ${Y(y)}H${x0 + width}" fill="none" stroke="#dce3cf" stroke-width="1"/>
            <text x="${X(x)}" y="${y0 + 17}" text-anchor="middle" fill="#586953" font-size="12">${fmt(x, 1)}</text>
            <text x="${x0 - 8}" y="${Y(y) + 4}" text-anchor="end" fill="#586953" font-size="12">${fmt(y, 1)}</text>`;
    }
    svg += `<text x="${x0 + width / 2}" y="291" text-anchor="middle" fill="#40583b" font-size="13">${labels[0]}</text>
        <text x="15" y="${y0 - height / 2}" text-anchor="middle" transform="rotate(-90 15 ${y0 - height / 2})" fill="#40583b" font-size="13">${labels[1]}</text>`;
    if (originalEnvelope.length > 1 && (activeLimit != null || config?.mode !== 'pareto')) {
        svg += `<polyline points="${originalEnvelope.map(point => `${X(point.s)},${Y(point.f)}`).join(' ')}" fill="none" stroke="#a1ad95" stroke-width="1.5" stroke-dasharray="5 4" opacity=".75"/>`;
    }
    // Only connect the actual 2D nondominated envelope, never the full projection.
    const curve = fullFairness ? (results?.envelope || []) : solutions;
    if (curve.length > 1) {
        const sorted = [...curve].sort((a, b) => pointValues(a)[0] - pointValues(b)[0]);
        svg += `<polyline points="${sorted.map(point => `${X(pointValues(point)[0])},${Y(pointValues(point)[1])}`).join(' ')}" fill="none" stroke="#599561" stroke-width="1.5" stroke-opacity=".7" stroke-dasharray="4 3"/>`;
    }
    const ordered = solutions.map((point, index) => ({ point, index })).sort((a, b) => b.point.fairness - a.point.fairness);
    // Paint selected points last so overlapping projected solutions remain inspectable.
    ordered.sort((a, b) => Number(solutionKey(a.point) === activeKey) - Number(solutionKey(b.point) === activeKey));
    for (const { point, index } of ordered) {
        const [x, y] = pointValues(point);
        const isSelected = !manual && solutionKey(point) === activeKey;
        const isKnee = solutionKey(point) === kneeKey;
        if (isKnee) {
            continue;
        }
        const color = colorForVariance(point.fairness, varianceLow, varianceHigh);
        svg += `<circle class="chart-point" data-index="${index}" tabindex="0" role="button" aria-label="${t('chartPointAria', { index: index + 1, x, y, v: fmt(point.fairness) })}"
            cx="${X(x)}" cy="${Y(y)}" r="${isSelected ? 6 : 4}" fill="${color}"
            stroke="${isSelected ? '#213e29' : '#fffdf3'}" stroke-width="${isSelected ? 2 : 1}">
            <title>${t('chartPointTitle', { index: index + 1, labelX: labels[0], x, labelY: labels[1], y, v: fmt(point.fairness) })}</title></circle>`;
    }
    if (knee) {
        const x = X(knee.s), y = Y(knee.f);
        const isSelected = !manual && kneeKey === activeKey;
        // Draw a filled ring, not a floating text label. The inner point
        // still encodes V; the dark outer ring identifies the recommendation.
        svg += `<g data-knee="true" class="chart-point knee-point" tabindex="0" role="button" aria-label="${t('chartKneeAria')}">
            <circle class="knee-outer" cx="${x}" cy="${y}" r="${isSelected ? 9 : 8}" fill="#2d7445" stroke="${isSelected ? '#183d27' : '#fffdf3'}" stroke-width="1.5"/>
            <circle cx="${x}" cy="${y}" r="5" fill="${colorForVariance(knee.fairness, varianceLow, varianceHigh)}" stroke="#fffdf3" stroke-width="1.5" pointer-events="none"/>
            <title>${t('chartKneeTitle', { s: knee.s, f: knee.f, v: fmt(knee.fairness) })}</title></g>`;
    }
    $('chart').innerHTML = svg;
}
function renderShapes() {
    if (!shapes.length) {
        $('shapeSummary').textContent = t(shapesStateKey);
        $('shapeList').innerHTML = '';
        return;
    }
    const solved = new Map((results?.byShape || []).map((s, i) => [s.shapeId, { s, rank: i + 1 }]));
    const a = [...shapes].sort((p, q) => (solved.get(p.id)?.rank ?? 9999) - (solved.get(q.id)?.rank ?? 9999));
    $('shapeSummary').textContent = t('shapesSummary', { sampled, quick: quickCount, total: shapes.length, solved: solved.size });
    $('shapeList').innerHTML = a.map(sh => {
        const found = solved.get(sh.id), sol = found?.s, fill = selectedShape?.id === sh.id ? '#2d7445' : '#8eac79', svg = `<svg viewBox="0 0 ${sh.cols * 8} ${sh.rows * 8}" aria-hidden="true">${sh.coords.map(([r, c]) => `<rect x="${c * 8}" y="${r * 8}" width="7" height="7" rx="1" fill="${fill}"/>`).join('')}</svg>`;
        const solText = sol ? t('shapeSolved', { s: sol.s, f: sol.f, sum: sol.s + sol.f }) : t('shapeUnsolved');
        return `<button class="shape-card ${selectedShape?.id === sh.id ? 'selected' : ''}" data-shape="${sh.id}" ${sol ? '' : 'disabled'}>${svg}<div><b>${found ? '#' + found.rank + ' ' : ''}${formatShapeLabel(sh)}</b><small>${t('shapeCap', { capS: sh.capS, capF: sh.capF })}</small><small>${solText}</small></div></button>`;
    }).join('');
}
function resetDisplay() {
    $('frontView').value = 'envelope';
    $('frontSort').value = 'default';
    selected = selectedShape = tracker = null;
    results = null;
    shapes = [];
    models.clear();
    manual = false;
    hover = -1;
    follow = true;
    updateFollow();
    $('board').innerHTML = '';
    $('boardEmpty').hidden = false;
    boardTitleKey = 'boardWaitingTitle';
    $('boardTitle').textContent = t(boardTitleKey);
    resetMetricTips();
    $('distribution').innerHTML = `<div class="empty small">${t('distWaiting')}</div>`;
    $('shapeList').innerHTML = '';
    shapesStateKey = 'shapesSampling';
    $('shapeSummary').textContent = t(shapesStateKey);
    ['metricS', 'metricF', 'metricSum', 'metricObjective', 'avgS', 'avgF', 'avgSum', 'metricObjectiveLabel'].forEach(x => $(x).textContent = '—');
    inspectorKey = 'inspectorWaiting';
    $('inspector').textContent = t(inspectorKey);
    setQuickSummary('quickSummaryWaiting');
    ['solvedShapes', 'rounds', 'updates'].forEach(x => $(x).textContent = '0');
    $('elapsed').textContent = '0.0 s';
    setPhase('phaseSampling');
    $('progress').style.width = '5%';
    renderFront();
}
function settingsMatch() {
    if (!exploration) {
        return false;
    }
    try {
        return explorationKey(normalizeConfig(inputs())) === configuredKey;
    }
    catch {
        return false;
    }
}
function updateStageControls() {
    const busy = worker !== null;
    const ready = !busy && settingsMatch();
    $('run').disabled = busy;
    $('stop').disabled = !busy;
    $('deepRun').disabled = !ready;
    for (const id of ['landMode', 'tiles', 'rows', 'cols', 'k', 'samples', 'candidates', 'seed', 'randomSeed', 'depth']) {
        $(id).disabled = busy;
    }
    for (const input of document.querySelectorAll('input[name="mode"], #presets button')) {
        input.disabled = busy;
    }
    $('minimum').disabled = busy;
    $('minimumSlider').disabled = busy;
    $('allV').disabled = !ready;
    $('vSlider').disabled = !ready || $('allV').checked;
    $('vLimit').disabled = !ready || $('allV').checked;
    $('useKneeV').disabled = !ready || !exploration?.knee;
    if (exploration && !ready && !busy) {
        $('vSummary').textContent = t('vSummaryChanged');
    }
    else if (ready) {
        updateVarianceSummary();
    }
    else if (!exploration && !busy) {
        $('vSummary').textContent = t('vSummaryInitial');
    }
}
function collectPoints(message) {
    for (const point of [...(message.front || []), ...(message.envelope || []),
        ...(message.byShape || []), message.best].filter(Boolean)) {
        explorationPool.set(solutionKey(point), point);
    }
}
function roundedCap(value) {
    return Math.max(0, Math.ceil(value * 100 - 1e-8) / 100);
}
function syncVarianceSlider() {
    varianceMaximum = Math.max(1, ...Array.from(explorationPool.values(), point => roundedCap(point.fairness)), activeLimit ?? 0);
    $('vSlider').max = Math.log1p(varianceMaximum);
    $('vSlider').value = Math.log1p(activeLimit ?? varianceMaximum);
}
function updateVarianceSummary() {
    if (!exploration) {
        return;
    }
    const count = results?.front?.length || results?.envelope?.length || 0;
    const prefix = activeLimit == null ? t('vUnlimited') : `V ≤ ${fmt(activeLimit, 4)}`;
    $('vSummary').textContent = count ? t('vSummaryMatch', { prefix, count }) : t('vSummaryEmpty', { prefix });
}
function clearSelection() {
    selected = selectedShape = tracker = null;
    manual = false;
    $('board').innerHTML = '';
    $('boardEmpty').hidden = false;
    boardTitleKey = 'boardNoFeasibleTitle';
    inspectorKey = 'inspectorNoFeasible';
    boardEmptyKey = 'boardEmptyNoFeasible';
    $('boardTitle').textContent = t(boardTitleKey);
    $('inspector').textContent = t(inspectorKey);
    $('boardEmpty').textContent = t(boardEmptyKey);
    resetMetricTips();
    $('distribution').innerHTML = `<div class="empty small">${t('distNoFeasible')}</div>`;
    for (const id of ['metricS', 'metricF', 'metricSum', 'avgS', 'avgF', 'avgSum', 'metricObjective', 'metricObjectiveLabel']) {
        $(id).textContent = '—';
    }
}
function applyPreview(choose = true) {
    if (!exploration || worker || !settingsMatch()) {
        return;
    }
    config = normalizeConfig(inputs());
    activeLimit = config.maxV;
    syncVarianceSlider();
    const preview = previewObjectives([...explorationPool.values()], config);
    results = { ...exploration, ...preview };
    if (!preview.best) {
        clearSelection();
    }
    else if (choose || !selected || !tracker || !feasible(tracker, config)) {
        follow = true;
        showSolution(bestDefault(), { auto: true });
    }
    else {
        renderMetrics();
    }
    renderFront();
    renderShapes();
    updateStageControls();
}
function setVarianceLimit(limit) {
    $('allV').checked = limit == null;
    if (limit != null) {
        $('vLimit').value = limit;
    }
    applyPreview();
}
function finishRun(message) {
    const wasQuick = runKind === 'quick';
    if (worker) {
        worker.terminate();
    }
    worker = null;
    if (message) {
        collectPoints(message);
        if (wasQuick && message.best) {
            exploration = message;
            originalEnvelope = message.envelope || [];
            if (!hasSuggestedInitialLimit) {
                hasSuggestedInitialLimit = true;
                const suggested = message.knee?.solution || message.best;
                setVarianceLimit(roundedCap(suggested.fairness));
            }
            else {
                applyPreview();
            }
        }
        else if (!wasQuick) {
            applyPreview(follow);
        }
    }
    runKind = null;
    updateStageControls();
}
function stopRun(user = true) {
    if (!worker) {
        return;
    }
    finishRun(lastWorkerMessage);
    if (user) {
        setStatus('statusStopped');
        setPhase('phaseStopped');
        toast(t('toastStopped'));
    }
}
function launch(configForWorker, kind, resume = null) {
    runKind = kind;
    lastWorkerMessage = null;
    setStatus(kind === 'quick' ? 'statusQuickLaunching' : 'statusDeepLaunching', 'busy');
    try {
        worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    }
    catch (error) {
        setStatus('statusWorkerInitError', 'error');
        toast(t('toastWorkerHttp'));
        runKind = null;
        updateStageControls();
        return;
    }
    updateStageControls();
    worker.onmessage = ({ data: message }) => {
        if (message.type === 'error') {
            console.error(message.message);
            setStatus('statusError', 'error');
            toast(message.code ? formatError(message) : message.message.split('\n')[0]);
            stopRun(false);
            return;
        }
        if (message.type === 'status') {
            setStatus(message.code || 'statusQuickLaunching', 'busy');
            return;
        }
        if (message.type === 'shapes') {
            shapes = message.shapes;
            sampled = message.sampled;
            quickCount = message.quickCount;
            renderShapes();
            return;
        }
        if (message.type !== 'results')
            return;
        lastWorkerMessage = message;
        // Quick exploration retains diverse candidates independently of the
        // requested final objective. Publish only layouts satisfying the UI constraints.
        if (kind === 'quick') {
            collectPoints(message);
            results = { ...message, ...previewObjectives([...explorationPool.values()], config) };
        }
        else {
            // Keep the quick preview available even while the worker uses only
            // a compact two-dimensional archive. Do not accumulate every deep update.
            const retained = new Map();
            for (const point of [...explorationPool.values(), ...message.envelope, ...message.byShape, message.best].filter(Boolean)) {
                if (feasible(point, config)) {
                    retained.set(solutionKey(point), point);
                }
            }
            results = { ...message, front: [...retained.values()] };
        }
        updateCount++;
        $('updates').textContent = updateCount;
        $('rounds').textContent = message.tries;
        $('solvedShapes').textContent = `${message.doneShapes} / ${shapes.length}`;
        $('elapsed').textContent = `${message.elapsed.toFixed(1)} s`;
        const phaseMap = { quick: 'phaseQuick', quickDone: 'phaseQuickDone', deep: 'phaseDeep', done: 'phaseDone' };
        setPhase(phaseMap[message.phase] || 'phaseDone');
        if (message.phase === 'quickDone') {
            const point = message.knee?.solution || message.best;
            if (point) {
                setQuickSummary('quickSummaryDone', { s: point.s, f: point.f, sum: point.s + point.f, v: fmt(point.fairness), count: message.front.length });
            }
            else {
                setQuickSummary('quickSummaryNone');
            }
        }
        if (message.phase === 'quick' || message.phase === 'quickDone') {
            $('progress').style.width = `${5 + 95 * message.doneShapes / Math.max(1, quickCount)}%`;
            setStatus('statusQuickAnnealing', 'busy');
        }
        else if (message.phase === 'deep') {
            $('progress').style.width = `${100 * Math.min(1, message.deepElapsed / Math.max(1, message.deepBudget))}%`;
            if (activeLimit == null) {
                setStatus('statusDeepUnlimited', 'busy');
            }
            else {
                setStatus('statusDeepCapped', 'busy', { cap: fmt(activeLimit, 4) });
            }
        }
        if (results.best) {
            if (follow || !selected || !tracker || !feasible(tracker, config))
                showSolution(bestDefault(), { auto: true });
        }
        else {
            clearSelection();
        }
        renderFront();
        renderShapes();
        if (message.phase === 'done') {
            const quick = kind === 'quick';
            finishRun(message);
            $('progress').style.width = '100%';
            setPhase(quick ? 'phaseDoneQuick' : 'phaseDoneDeep');
            setStatus(quick ? 'statusQuickDone' : message.best ? 'statusDeepDone' : 'statusDeepNoFeasible');
            updateVarianceSummary();
        }
    };
    worker.onerror = error => {
        console.error(error);
        setStatus('statusWorkerStartError', 'error');
        toast(t('toastWorkerHttpError'));
        stopRun(false);
    };
    worker.postMessage({ type: 'start', config: configForWorker, resume });
}
function startRun() {
    if (worker) {
        return;
    }
    try {
        config = normalizeConfig(inputs());
    }
    catch (error) {
        toast(formatError(error));
        return;
    }
    configuredKey = explorationKey(config);
    exploration = null;
    explorationPool = new Map();
    originalEnvelope = [];
    // The worker explores without a cap, but UI previews retain the chosen cap.
    activeLimit = config.maxV;
    sampled = quickCount = updateCount = 0;
    resetDisplay();
    boardEmptyKey = 'boardEmptyExploring';
    $('boardEmpty').textContent = t(boardEmptyKey);
    $('vSummary').textContent = t('vSummaryExploring');
    launch({ ...config, mode: 'fairPareto', maxV: null, depth: 0, reserveDepth: true }, 'quick');
}
function startDeep() {
    if (worker || !settingsMatch()) {
        toast(t('toastSettingsChanged'));
        return;
    }
    if (!$('allV').checked && ($('vLimit').value === '' || !Number.isFinite(+$('vLimit').value) || +$('vLimit').value < 0)) {
        toast(t('toastInvalidV'));
        return;
    }
    applyPreview();
    const seeds = [...explorationPool.values()];
    follow = true;
    manual = false;
    updateFollow();
    const deeper = { ...config, depth: +$('depth').value };
    $('progress').style.width = '0%';
    setPhase('phaseLoadingSeeds');
    launch(deeper, 'deep', { shapes, sampled, seeds });
}
$('run').addEventListener('click', startRun);
$('deepRun').addEventListener('click', startDeep);
$('stop').addEventListener('click', () => stopRun());
$('vSlider').addEventListener('input', () => {
    setVarianceLimit(roundedCap(Math.expm1(+$('vSlider').value)));
});
$('vLimit').addEventListener('input', () => {
    const value = Number($('vLimit').value);
    if ($('vLimit').value !== '' && Number.isFinite(value) && value >= 0) {
        applyPreview();
    }
});
$('vLimit').addEventListener('change', () => {
    if ($('vLimit').value === '' || !Number.isFinite(+$('vLimit').value) || +$('vLimit').value < 0) {
        $('vLimit').value = activeLimit ?? 20;
        applyPreview();
    }
});
$('useKneeV').addEventListener('click', () => {
    if (exploration?.knee) {
        setVarianceLimit(roundedCap(exploration.knee.solution.fairness));
    }
});
$('allV').addEventListener('change', () => applyPreview());
$('minimumSlider').addEventListener('input', () => {
    $('minimum').value = $('minimumSlider').value;
    updateMinimum();
    applyPreview();
});
$('minimum').addEventListener('input', () => {
    updateMinimum();
    if ($('minimum').value !== '') {
        applyPreview();
    }
});
$('minimum').addEventListener('change', () => {
    $('minimum').value = $('minimumSlider').value;
    applyPreview();
});
for (const input of document.querySelectorAll('input[name="mode"]')) {
    input.addEventListener('change', () => {
        updateMinimum();
        applyPreview();
    });
}
$('follow').addEventListener('click', () => {
    follow = true;
    manual = false;
    showSolution(bestDefault(), { auto: true });
    renderFront();
    renderShapes();
    updateFollow();
});
for (const id of ['landMode', 'k', 'tiles', 'rows', 'cols', 'samples', 'candidates', 'seed']) {
    $(id).addEventListener('input', updateControls);
}
$('presets').addEventListener('click', e => {
    if (e.target.dataset.tiles) {
        $('tiles').value = e.target.dataset.tiles;
        updateControls();
    }
});
$('randomSeed').addEventListener('click', () => {
    $('seed').value = Math.floor(Math.random() * 4294967296);
    updateStageControls();
});
$('board').addEventListener('pointerover', e => {
    const g = e.target.closest?.('[data-i]');
    if (g && +g.dataset.i !== hover)
        renderHover(+g.dataset.i);
});
$('board').addEventListener('pointerleave', () => renderHover(-1));
$('board').addEventListener('click', e => {
    const g = e.target.closest?.('[data-i]');
    if (g)
        manualChange(+g.dataset.i);
});
$('board').addEventListener('keydown', e => {
    const g = e.target.closest?.('[data-i]');
    if (g && (e.key === 'Enter' || e.key === ' ')) {
        e.preventDefault();
        manualChange(+g.dataset.i);
    }
});
$('board').addEventListener('focusin', e => {
    const g = e.target.closest?.('[data-i]');
    if (g)
        renderHover(+g.dataset.i);
});
$('frontView').addEventListener('change', renderFront);
$('frontSort').addEventListener('change', renderFront);
function selectKnee() {
    const solution = results?.knee?.solution;
    if (!solution)
        return;
    showSolution(solution);
    renderFront();
    renderShapes();
}
$('selectKnee').addEventListener('click', selectKnee);
$('chart').addEventListener('click', event => {
    if (event.target.closest?.('[data-knee]'))
        selectKnee();
});
$('chart').addEventListener('keydown', event => {
    if ((event.key === 'Enter' || event.key === ' ') && event.target.closest?.('[data-knee]')) {
        event.preventDefault();
        selectKnee();
    }
});
for (const id of ['frontBody', 'chart']) {
    $(id).addEventListener('click', e => {
        const row = e.target.closest?.('[data-index]');
        if (row)
            selectFront(+row.dataset.index);
    });
    $(id).addEventListener('keydown', e => {
        const row = e.target.closest?.('[data-index]');
        if (row && (e.key === 'Enter' || e.key === ' ')) {
            e.preventDefault();
            selectFront(+row.dataset.index);
        }
    });
}
$('shapeList').addEventListener('click', e => {
    const b = e.target.closest?.('[data-shape]'), sol = results?.byShape?.find(x => x.shapeId === b?.dataset.shape);
    if (sol) {
        showSolution(sol);
        renderFront();
        renderShapes();
    }
});
function matrix() {
    if (!tracker)
        return null;
    const { model, grid } = tracker;
    return Array.from({ length: model.rows }, (_, r) => Array.from({ length: model.cols }, (_, c) => {
        const i = model.map.get(`${r},${c}`);
        return i === undefined ? '.' : `T${grid[i] + 1}`;
    }));
}
$('copy').addEventListener('click', async () => {
    const a = matrix();
    if (!a)
        return;
    const text = a.map(r => r.join('\t')).join('\n');
    try {
        await navigator.clipboard.writeText(text);
        toast(t('toastCopied'));
    }
    catch {
        const tArea = document.createElement('textarea');
        tArea.value = text;
        document.body.append(tArea);
        tArea.select();
        const ok = document.execCommand('copy');
        tArea.remove();
        toast(t(ok ? 'toastCopied' : 'toastCopyFailed'));
    }
});
let resizeTimer;
window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
        if (tracker)
            renderBoard();
    }, 120);
});
function hideTip() {
    if (currentTip)
        currentTip.removeAttribute('aria-describedby');
    currentTip = null;
    $('tooltip').hidden = true;
}
function showTip(button) {
    if (!button?.dataset.tip)
        return;
    hideTip();
    currentTip = button;
    button.setAttribute('aria-describedby', 'tooltip');
    const tip = $('tooltip');
    tip.textContent = button.dataset.tip;
    tip.hidden = false;
    const rect = button.getBoundingClientRect();
    const width = tip.offsetWidth;
    const height = tip.offsetHeight;
    tip.style.left = `${Math.max(12, Math.min(rect.left, window.innerWidth - width - 12))}px`;
    const below = rect.bottom + 8;
    tip.style.top = `${below + height <= window.innerHeight - 10 ? below : Math.max(10, rect.top - height - 8)}px`;
}
document.addEventListener('pointerover', event => {
    const button = event.target.closest?.('.help');
    if (button && button !== currentTip)
        showTip(button);
});
document.addEventListener('pointerout', event => {
    if (currentTip && event.target.closest?.('.help') === currentTip && !currentTip.contains(event.relatedTarget))
        hideTip();
});
document.addEventListener('focusin', event => {
    if (event.target.matches?.('.help'))
        showTip(event.target);
    else
        hideTip();
});
document.addEventListener('focusout', event => {
    if (event.target === currentTip)
        hideTip();
});
document.addEventListener('click', event => {
    const button = event.target.closest?.('.help');
    if (button)
        showTip(button);
    else
        hideTip();
});
document.addEventListener('keydown', event => {
    if (event.key === 'Escape')
        hideTip();
});
window.addEventListener('scroll', hideTip, true);
window.addEventListener('resize', hideTip);
function refreshLanguage() {
    applyStaticTranslations();
    if (!repoUrl) {
        $('repoLink').title = t('repoUnsetTitle');
    }
    setStatus(statusState.key, statusState.kind, statusState.params);
    setPhase(phaseKey);
    setQuickSummary(quickSummaryState.key, quickSummaryState.params);
    updateControls();
    updateFollow();
    if (tracker) {
        renderBoard();
        renderHover(hover);
        renderMetrics();
    }
    else {
        resetMetricTips();
        $('boardTitle').textContent = t(boardTitleKey);
        $('boardEmpty').textContent = t(boardEmptyKey);
        $('inspector').textContent = t(inspectorKey);
    }
    renderDistribution();
    renderFront();
    renderShapes();
}
const langSelect = $('lang');
langSelect.innerHTML = LANGUAGES.map(({ code, label }) => `<option value="${code}">${label}</option>`).join('');
langSelect.value = getLanguage();
langSelect.addEventListener('change', () => {
    setLanguage(langSelect.value, { updateUrl: true });
    refreshLanguage();
});
const repoUrl = inferRepositoryUrl(window.location);
if (repoUrl) {
    $('repoLink').href = repoUrl;
}
else {
    $('repoLink').setAttribute('aria-disabled', 'true');
    $('repoLink').title = t('repoUnsetTitle');
}
refreshLanguage();
startRun();
