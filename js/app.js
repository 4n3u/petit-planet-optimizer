import { buildModel, Tracker, inspect, variance } from './model.js';
import { normalizeConfig, feasible } from './solver.js';
import { fairnessVariance } from './pareto.js';
import { explorationKey, previewObjectives } from './preview.js';
import { inferRepositoryUrl } from './config.js';
const $ = id => document.getElementById(id);
const COLORS = ['#248052', '#3763b3', '#b83b59', '#aa731e', '#157b8b', '#7952b0', '#a44e91', '#697b28'];
const SYMBOLS = ['▲', '×', '●', '◆', '★', '■', '⬡', '✚'];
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
let quickSummary = '';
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
function status(msg, kind = '') {
    const e = $('status');
    e.className = 'status' + (kind ? ' ' + kind : '');
    e.querySelector('span').textContent = msg;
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
    $('minimumAverage').textContent = `平均每格至少 ${fmt(value / landSize())} 次`;
    $('minimumLabel').textContent = mode === 'thresholdF' ? '最低奇異判定' : '最低豐碩判定';
}
function updateControls() {
    const k = +$('k').value;
    const auto = $('landMode').value === 'auto';
    $('autoFields').hidden = !auto;
    $('rectFields').hidden = auto;
    $('shapeSearchFields').hidden = !auto;
    $('kValue').textContent = `${k} 種`;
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
    $('follow').textContent = follow ? '跟隨推薦解 ✓' : '跟隨推薦解';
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
    $('capSHelp').dataset.tip = '每棵作物檢查自身九宮格內的完整直線，三種作物互異即計一次。';
    $('capFHelp').dataset.tip = '每棵作物檢查周遭八格，每棵同種作物計一次。';
    $('uniformityHelp').dataset.tip = 'V = Var(Sᵢ) + Var(Fᵢ)。各作物的兩種判定總數分開計算母體變異數，不互相抵銷。V 越低越均勻。';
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
    $('capSHelp').dataset.tip = `每棵作物檢查自身九宮格內的完整直線，三種作物互異即計一次。奇異幾何容量 ${model.capS} 次（平均 ${fmt(model.capS / n)} 次／格）；不保證可同時達成。`;
    $('capFHelp').dataset.tip = `每棵作物檢查周遭八格，每棵同種作物計一次。豐碩幾何容量 ${model.capF} 次（平均 ${fmt(model.capF / n)} 次／格）；不保證可同時達成。`;
    const fairness = fairnessVariance(tracker);
    $('uniformityHelp').dataset.tip = `V = Var(Sᵢ) + Var(Fᵢ)。各作物的兩種判定總數分開計算母體變異數，不互相抵銷。V 越低越均勻。\n奇異變異數：${fmt(variance(tracker.sCrop))}；豐碩變異數：${fmt(variance(tracker.fCrop))}。`;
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
    $('metricObjectiveLabel').textContent = limits.length ? `${valid ? '符合' : '未達'} ${limits.join(' · ')}` : '越低越均勻';
    $('metricObjectiveLabel').classList.toggle('warning-text', !valid);
    const tags = [];
    if (manual)
        tags.push('手動配置');
    else if (follow)
        tags.push('自動跟隨');
    else
        tags.push('已選定解');
    if (config.requireAll && !tracker.allUsed())
        tags.push('未使用全部作物');
    $('boardTitle').textContent = `${selectedShape.label} · ${n} 格 · ${tags.join(' · ')}`;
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
        h += `<g class="farm-cell" data-i="${i}" tabindex="0" role="button" aria-label="第 ${r + 1} 列 ${c + 1} 行 T${v + 1}，奇異 ${sCell[i]}，豐碩 ${fCell[i]}"><rect class="tile-outline" x="${x + 2}" y="${y + 2}" width="54" height="54" rx="7" fill="${color}" fill-opacity=".21" stroke="${color}" stroke-width="1.1"/><text x="${x + 7}" y="${y + 13}" font-size="10" fill="#344b35" font-weight="700">T${v + 1}</text><text x="${x + 29}" y="${y + 35}" text-anchor="middle" fill="${color}" font-size="24" font-weight="800">${SYMBOLS[v]}</text><text x="${x + 8}" y="${y + 49}" fill="#215f3d" font-size="13" font-weight="800">${sCell[i]}</text><text x="${x + 50}" y="${y + 49}" text-anchor="end" fill="#865616" font-size="13" font-weight="800">${fCell[i]}</text></g>`;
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
        $('inspector').textContent = '懸停格子查看判定';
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
    $('inspector').innerHTML = `<b>(${r + 1}, ${c + 1}) · T${grid[i] + 1}</b>　<span class="s-color">奇異 ${sCell[i]} 條</span>　<span class="f-color">豐碩 ${fCell[i]} 個鄰居</span>　合計 ${sCell[i] + fCell[i]} 次`;
}
function manualChange(i) {
    if (!tracker || !selected)
        return;
    const g = Array.from(tracker.grid);
    if (tracker.count[g[i]] <= 1) {
        toast('每種作物至少要保留一格。');
        return;
    }
    g[i] = (g[i] + 1) % config.k;
    showSolution({ ...selected, grid: g }, { manualEdit: true });
    renderHover(i);
    renderFront();
    renderShapes();
}
function renderDistribution() {
    if (!tracker)
        return;
    const { sCrop, fCrop, count } = tracker, max = Math.max(1, ...Array.from(sCrop, (x, i) => x + fCrop[i]));
    $('distribution').innerHTML = Array.from(sCrop, (s, i) => {
        const f = fCrop[i], n = count[i], sum = s + f;
        return `<div class="dist-row"><div class="dist-head"><b><i class="crop-dot" style="background:${COLORS[i]}"></i>T${i + 1} ${SYMBOLS[i]}</b><span>${n} 格 · ${fmt(n / tracker.model.n * 100, 1)}%</span></div><div class="dist-bar"><i style="width:${100 * s / max}%;background:var(--s)"></i><i style="width:${100 * f / max}%;background:var(--f)"></i></div><div class="dist-counts"><span class="row-label">總計</span><span class="s-color">S ${s}</span><span class="f-color">F ${f}</span><b>合 ${sum}</b></div><div class="dist-detail"><span class="row-label">平均</span><span class="s-color">${n ? fmt(s / n) : '—'}</span><span class="f-color">${n ? fmt(f / n) : '—'}</span><b>${n ? fmt(sum / n) : '—'}</b></div></div>`;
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
    $('kneeHelp').dataset.tip = `S ${point.s} · F ${point.f} · 合計 ${point.s + point.f} · V ${fmt(point.fairness)}。由目前可行二維外緣的正規化弦距估計；此為啟發式推薦。`;
}
function renderFront() {
    const fullFairness = $('frontView').value === 'full';
    $('paretoPanel').hidden = false;
    $('frontViewControls').hidden = false;
    const solutions = visibleFront();
    const labels = ['奇異 S', '豐碩 F'];
    const knee = isScorePareto() ? results?.knee?.solution : null;
    const kneeKey = solutionKey(knee);
    const activeKey = solutionKey(selected);
    const pointValues = point => [point.s, point.f];
    const varianceLow = 0;
    const varianceHigh = activeLimit ?? Math.max(0, ...solutions.map(point => point.fairness), knee?.fairness ?? 0);
    renderKnee();
    $('referenceLegend').hidden = !(originalEnvelope.length > 1 && (activeLimit != null || config?.mode !== 'pareto'));
    $('frontCount').textContent = `${solutions.length} 解${activeLimit == null ? '' : ` · V ≤ ${fmt(activeLimit, 4)}`}`;
    $('frontEmpty').hidden = solutions.length > 0;
    $('frontEmpty').textContent = exploration ? '尚未找到符合限制的配置' : '等待首輪結果';
    $('frontHead').innerHTML = '<tr><th>解</th><th>奇異 S</th><th>豐碩 F</th><th>合計</th><th>均勻度 V ↓</th><th>形狀</th></tr>';
    const scrollTop = $('frontScroll').scrollTop;
    $('frontBody').innerHTML = solutions.map((point, index) => {
        const key = solutionKey(point);
        const isKnee = key === kneeKey;
        const isSelected = !manual && key === activeKey;
        const shapeLabel = shapes.find(shape => shape.id === point.shapeId)?.label.split(' · ')[0] || '';
        return `<tr class="front-row ${isSelected ? 'selected' : ''}" data-index="${index}" tabindex="0">
            <td>#${index + 1}${isKnee ? ' <span class="knee-ring small-ring" title="推薦轉折點"></span>' : ''}</td>
            ${pointValues(point).map(value => `<td>${fmt(value)}</td>`).join('')}
            <td>${point.s + point.f}</td><td>${fmt(point.fairness)}</td>
            <td>${shapeLabel}</td></tr>`;
    }).join('');
    $('frontScroll').scrollTop = scrollTop;
    $('frontNote').dataset.tip = fullFairness
        ? '已探索且符合限制的配置投影，可能包含被其他可行解支配的點。'
        : '目前符合限制的 S / F 非支配外緣；同分保留已知最低 V。淡色虛線是首輪無限制外緣。結果為啟發式近似，不保證全域最優。';
    $('chartWrap').hidden = false;
    $('varianceLegend').hidden = !solutions.length;
    $('varianceLow').textContent = fmt(varianceLow);
    $('varianceHigh').textContent = fmt(varianceHigh);
    $('varianceHighLabel').textContent = activeLimit == null ? '最大 V（搜尋範圍）' : '最大 V（均衡）';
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
        svg += `<circle class="chart-point" data-index="${index}" tabindex="0" role="button" aria-label="解 ${index + 1}: ${x}, ${y}, V ${fmt(point.fairness)}"
            cx="${X(x)}" cy="${Y(y)}" r="${isSelected ? 6 : 4}" fill="${color}"
            stroke="${isSelected ? '#213e29' : '#fffdf3'}" stroke-width="${isSelected ? 2 : 1}">
            <title>#${index + 1} · ${labels[0]} ${x} · ${labels[1]} ${y} · V ${fmt(point.fairness)}</title></circle>`;
    }
    if (knee) {
        const x = X(knee.s), y = Y(knee.f);
        const isSelected = !manual && kneeKey === activeKey;
        // Draw a filled ring, not a floating text label. The inner point
        // still encodes V; the dark outer ring identifies the recommendation.
        svg += `<g data-knee="true" class="chart-point knee-point" tabindex="0" role="button" aria-label="檢視推薦轉折點">
            <circle class="knee-outer" cx="${x}" cy="${y}" r="${isSelected ? 9 : 8}" fill="#2d7445" stroke="${isSelected ? '#183d27' : '#fffdf3'}" stroke-width="1.5"/>
            <circle cx="${x}" cy="${y}" r="5" fill="${colorForVariance(knee.fairness, varianceLow, varianceHigh)}" stroke="#fffdf3" stroke-width="1.5" pointer-events="none"/>
            <title>推薦轉折點 · S ${knee.s} · F ${knee.f} · V ${fmt(knee.fairness)}</title></g>`;
    }
    $('chart').innerHTML = svg;
}
function renderShapes() {
    const solved = new Map((results?.byShape || []).map((s, i) => [s.shapeId, { s, rank: i + 1 }]));
    const a = [...shapes].sort((p, q) => (solved.get(p.id)?.rank ?? 9999) - (solved.get(q.id)?.rank ?? 9999));
    $('shapeSummary').textContent = `採樣去重 ${sampled} 種 · 首輪 ${quickCount} 種 · 候選 ${shapes.length} 種 · 已實算 ${solved.size} 種`;
    $('shapeList').innerHTML = a.map(sh => {
        const found = solved.get(sh.id), sol = found?.s, fill = selectedShape?.id === sh.id ? '#2d7445' : '#8eac79', svg = `<svg viewBox="0 0 ${sh.cols * 8} ${sh.rows * 8}" aria-hidden="true">${sh.coords.map(([r, c]) => `<rect x="${c * 8}" y="${r * 8}" width="7" height="7" rx="1" fill="${fill}"/>`).join('')}</svg>`;
        return `<button class="shape-card ${selectedShape?.id === sh.id ? 'selected' : ''}" data-shape="${sh.id}" ${sol ? '' : 'disabled'}>${svg}<div><b>${found ? '#' + found.rank + ' ' : ''}${sh.label}</b><small>上限 S ${sh.capS} · F ${sh.capF}</small><small>${sol ? `實算 ${sol.s} + ${sol.f} = ${sol.s + sol.f}` : '尚未實算'}</small></div></button>`;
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
    $('boardTitle').textContent = '等待搜尋結果';
    resetMetricTips();
    $('distribution').innerHTML = '<div class="empty small">等待結果</div>';
    $('shapeList').innerHTML = '';
    $('shapeSummary').textContent = '正在取樣候選形狀…';
    ['metricS', 'metricF', 'metricSum', 'metricObjective', 'avgS', 'avgF', 'avgSum', 'metricObjectiveLabel'].forEach(x => $(x).textContent = '—');
    $('inspector').textContent = '懸停任一格可檢視判定。';
    $('quickSummary').dataset.tip = '等待首輪快速答案。';
    ['solvedShapes', 'rounds', 'updates'].forEach(x => $(x).textContent = '0');
    $('elapsed').textContent = '0.0 s';
    $('phaseLabel').textContent = '形狀採樣';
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
        $('vSummary').textContent = '農田設定已變更，請重新快速探索。';
    }
    else if (ready) {
        updateVarianceSummary();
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
    const prefix = activeLimit == null ? 'V 無限制' : `V ≤ ${fmt(activeLimit, 4)}`;
    $('vSummary').textContent = count ? `${prefix} · ${count} 個符合條件的已知解`
        : `${prefix} · 尚未找到可行解，可嘗試深度搜尋。`;
}
function clearSelection() {
    selected = selectedShape = tracker = null;
    manual = false;
    $('board').innerHTML = '';
    $('boardEmpty').hidden = false;
    $('boardTitle').textContent = '尚未找到符合限制的配置';
    $('inspector').textContent = '尚未找到可行配置';
    $('boardEmpty').textContent = '尚未找到可行解，可放寬限制或開始深度搜尋';
    resetMetricTips();
    $('distribution').innerHTML = '<div class="empty small">尚未找到可行解</div>';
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
        status('已停止 · 保留結果');
        $('phaseLabel').textContent = '手動停止';
        toast('已保留目前找到的解');
    }
}
function launch(configForWorker, kind, resume = null) {
    runKind = kind;
    lastWorkerMessage = null;
    status(kind === 'quick' ? '快速探索中…' : '載入候選解…', 'busy');
    try {
        worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    }
    catch (error) {
        status('無法建立 Worker', 'error');
        toast('請透過 HTTP 網站開啟，不要直接雙擊 HTML。');
        runKind = null;
        updateStageControls();
        return;
    }
    updateStageControls();
    worker.onmessage = ({ data: message }) => {
        if (message.type === 'error') {
            console.error(message.message);
            status('求解失敗', 'error');
            toast(message.message.split('\n')[0]);
            stopRun(false);
            return;
        }
        if (message.type === 'status') {
            status(message.message, 'busy');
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
        const phase = { quick: '首輪模擬退火', quickDone: '快速探索完成', deep: '區塊深化搜尋', done: '完成' }[message.phase];
        $('phaseLabel').textContent = phase;
        if (message.phase === 'quickDone') {
            const point = message.knee?.solution || message.best;
            quickSummary = point ? `首輪答案：S ${point.s}、F ${point.f}、合計 ${point.s + point.f}、V ${fmt(point.fairness)}；${message.front.length} 個非支配解。` : '首輪未找到解。';
            $('quickSummary').dataset.tip = quickSummary;
        }
        if (message.phase === 'quick' || message.phase === 'quickDone') {
            $('progress').style.width = `${5 + 95 * message.doneShapes / Math.max(1, quickCount)}%`;
            status('快速退火…', 'busy');
        }
        else if (message.phase === 'deep') {
            $('progress').style.width = `${100 * Math.min(1, message.deepElapsed / Math.max(1, message.deepBudget))}%`;
            status(activeLimit == null ? '背景深化 · 即時更新' : `深化中 · V ≤ ${fmt(activeLimit, 4)}`, 'busy');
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
            $('phaseLabel').textContent = quick ? '探索完成' : '深化完成';
            status(quick ? '探索完成 · 可調整限制' : message.best ? '深化完成' : '尚未找到可行解');
            updateVarianceSummary();
        }
    };
    worker.onerror = error => {
        console.error(error);
        status('Worker 啟動失敗', 'error');
        toast('請透過 HTTP/GitHub Pages 開啟網站。');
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
        toast(error.message);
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
    $('boardEmpty').textContent = '快速探索中…';
    $('vSummary').textContent = '快速探索中…';
    launch({ ...config, mode: 'fairPareto', maxV: null, depth: 0, reserveDepth: true }, 'quick');
}
function startDeep() {
    if (worker || !settingsMatch()) {
        toast('農田設定已變更，請先快速探索。');
        return;
    }
    if (!$('allV').checked && ($('vLimit').value === '' || !Number.isFinite(+$('vLimit').value) || +$('vLimit').value < 0)) {
        toast('請輸入非負的 V 上限。');
        return;
    }
    applyPreview();
    const seeds = [...explorationPool.values()];
    follow = true;
    manual = false;
    updateFollow();
    const deeper = { ...config, depth: +$('depth').value };
    $('progress').style.width = '0%';
    $('phaseLabel').textContent = '載入候選解';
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
        toast('已複製農田矩陣');
    }
    catch {
        const t = document.createElement('textarea');
        t.value = text;
        document.body.append(t);
        t.select();
        const ok = document.execCommand('copy');
        t.remove();
        toast(ok ? '已複製農田矩陣' : '無法複製，請確認瀏覽器的剪貼簿權限');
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
const repoUrl = inferRepositoryUrl(window.location);
if (repoUrl) {
    $('repoLink').href = repoUrl;
}
else {
    $('repoLink').setAttribute('aria-disabled', 'true');
    $('repoLink').title = '請在 js/config.js 設定 GitHub repository URL';
}
updateControls();
startRun();
