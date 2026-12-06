import { Tracker, variance, cropVector, buildModel } from './model.js';
import { generateShapes, selectCandidates, rng } from './shapes.js';
import { fairnessVariance, ScoreEnvelope, findKnee, searchObjectives, searchLimit } from './pareto.js';
const EPS = 1e-9;
const pick = (a, r) => a[Math.floor(r() * a.length)];
const greater = (a, b) => a > b + EPS;
export function normalizeConfig(c) {
    const clamp = (x, a, b, def) => Number.isFinite(+x) ? Math.max(a, Math.min(b, +x)) : def;
    const int = (x, a, b, d) => Math.round(clamp(x, a, b, d));
    const mode = ['S', 'F', 'sum', 'weighted', 'pareto', 'fairPareto', 'cropPareto', 'threshold', 'thresholdF'].includes(c.mode) ? c.mode : 'pareto';
    const k = int(c.k, 2, 8, 3);
    const rows = int(c.rows, 1, 30, 7);
    const cols = int(c.cols, 1, 30, 7);
    const tiles = int(c.tiles, 1, 240, 50);
    const landMode = c.landMode === 'rect' ? 'rect' : 'auto';
    if (landMode === 'rect' && rows * cols > 240)
        throw Error('矩形農田上限為 240 格。');
    if ((landMode === 'rect' ? rows * cols : tiles) < k)
        throw Error('農田格數小於作物種類數，無法要求每種作物都出現。');
    let targets = [...new Set((c.targets || [0, 1]).filter(x => Number.isInteger(x) && x >= 0 && x < k))];
    if (mode === 'cropPareto' && targets.length < 2)
        throw Error('指定作物 Pareto 至少選擇兩種作物。');
    return {
        landMode, rows, cols, tiles, k, mode, targets,
        rule: 'neighbor3x3',
        cropMetric: ['S', 'F', 'sum'].includes(c.cropMetric) ? c.cropMetric : 'sum',
        weight: clamp(c.weight, 0, 1, .5),
        minF: int(c.minF, 0, 2000, 0),
        minS: int(c.minS, 0, 2000, 0),
        balance: !!c.balance,
        balanceMetric: ['S', 'F', 'sum', 'separate', 'objective'].includes(c.balanceMetric)
            ? c.balanceMetric : 'objective',
        maxV: c.maxV != null && Number.isFinite(+c.maxV) ? Math.max(0, +c.maxV) : null,
        reserveDepth: !!c.reserveDepth,
        requireAll: true,
        samples: int(c.samples, 10, 800, 150),
        candidates: int(c.candidates, 2, 24, 5),
        depth: int(c.depth, 0, 3600, 15),
        seed: int(c.seed, 0, 4294967295, 12345)
    };
}
export function balanceMetric(c) {
    if (c.balanceMetric !== 'objective')
        return c.balanceMetric;
    if (c.mode === 'S' || c.mode === 'threshold')
        return 'S';
    if (c.mode === 'F' || c.mode === 'thresholdF')
        return 'F';
    if (c.mode === 'cropPareto')
        return c.cropMetric;
    return 'sum';
}
export function balanceValue(x, c) {
    if (c.mode === 'fairPareto' || c.maxV != null || c.balanceMetric === 'separate')
        return fairnessVariance(x);
    if (c.balanceMetric === 'objective' && c.mode === 'weighted')
        return variance(Array.from(x.sCrop, (s, i) => c.weight * s + (1 - c.weight) * x.fCrop[i]));
    return variance(cropVector(x, balanceMetric(c)));
}
export function objectiveVector(x, c) {
    if (c.mode === 'pareto')
        return [x.s, x.f];
    if (c.mode === 'fairPareto')
        return [x.s, x.f, -fairnessVariance(x)];
    if (c.mode === 'cropPareto') {
        const a = cropVector(x, c.cropMetric);
        return c.targets.map(i => a[i]);
    }
    return [];
}
export function scalar(x, c) {
    switch (c.mode) {
        case 'S':
        case 'threshold':
            return x.s;
        case 'F':
        case 'thresholdF':
            return x.f;
        case 'weighted':
            return c.weight * x.s + (1 - c.weight) * x.f;
        default:
            return x.s + x.f;
    }
}
export function feasible(x, c) {
    return (!c.requireAll || x.count.every(n => n > 0)) && (c.mode !== 'threshold' || x.f >= c.minF)
        && (c.mode !== 'thresholdF' || x.s >= c.minS)
        && (c.maxV == null || fairnessVariance(x) <= c.maxV + EPS);
}
function compareNumbers(a, b) {
    return greater(a, b) ? 1 : greater(b, a) ? -1 : 0;
}
// Positive means a is preferred. Balance is lexicographic: never trades away primary score.
export function compare(a, b, c) {
    if (!b)
        return 1;
    if (!a)
        return -1;
    let d;
    if (c.mode === 'threshold') {
        const af = a.f >= c.minF, bf = b.f >= c.minF;
        if (af !== bf)
            return af ? 1 : -1;
        if (!af && (d = compareNumbers(a.f, b.f)))
            return d;
    }
    if (c.mode === 'thresholdF') {
        const af = a.s >= c.minS, bf = b.s >= c.minS;
        if (af !== bf)
            return af ? 1 : -1;
        if (!af && (d = compareNumbers(a.s, b.s)))
            return d;
    }
    if ((d = compareNumbers(scalar(a, c), scalar(b, c))))
        return d;
    // For single-objective constrained modes, use the other score as the
    // secondary criterion so the recommended answer also lies on the S/F front.
    if (c.mode === 'threshold' && (d = compareNumbers(a.f, b.f))) {
        return d;
    }
    if (c.mode === 'thresholdF' && (d = compareNumbers(a.s, b.s))) {
        return d;
    }
    if ((c.balance || c.mode === 'fairPareto' || c.maxV != null) && (d = compareNumbers(balanceValue(b, c), balanceValue(a, c))))
        return d;
    if ((d = compareNumbers(a.s + a.f, b.s + b.f)))
        return d;
    return compareNumbers(a.s, b.s);
}
function dominates(a, b) {
    let strict = false;
    for (let i = 0; i < a.length; i++) {
        if (greater(b[i], a[i]))
            return false;
        if (greater(a[i], b[i]))
            strict = true;
    }
    return strict;
}
function same(a, b) {
    return a.length === b.length && a.every((v, i) => Math.abs(v - b[i]) < EPS);
}
export class Archive {
    constructor(config, limit = 320) {
        this.c = config;
        this.limit = limit;
        this.items = [];
        this.best = null;
        this.byShape = new Map();
        this.truncated = false;
        this.version = 0;
        this.envelope = new ScoreEnvelope();
    }
    get scorePareto() {
        return ['pareto', 'fairPareto', 'threshold', 'thresholdF'].includes(this.c.mode);
    }
    get multi() {
        return ['pareto', 'fairPareto', 'cropPareto'].includes(this.c.mode);
    }
    consider(t, shapeId) {
        const c = this.c;
        // Infeasible states may guide search but never enter any result archive.
        if (!feasible(t, c))
            return false;
        const prev = this.byShape.get(shapeId), betterShape = compare(t, prev, c) > 0, better = compare(t, this.best, c) > 0;
        const envelopeIndex = this.scorePareto ? this.envelope.candidateIndex(t) : -2;
        let vec = null, eq = -1, added = false;
        const bounded = c.mode === 'pareto' || c.mode === 'threshold' || c.mode === 'thresholdF';
        if (bounded) {
            // Under a fixed V cap, keep just the uncapped 2D envelope.
            // No 3D dominance scans or crowding-thinning are necessary.
            vec = [t.s, t.f];
        }
        else if (this.multi) {
            vec = objectiveVector(t, c);
            let blocked = false;
            for (let i = 0; i < this.items.length; i++) {
                const p = this.items[i];
                if (dominates(p.vec, vec)) {
                    blocked = true;
                    break;
                }
                if (same(p.vec, vec)) {
                    eq = i;
                    break;
                }
            }
            if (!blocked) {
                if (eq < 0)
                    added = true;
                else {
                    const old = this.items[eq];
                    added = c.balance ? (balanceValue(t, c) < balanceValue(old, c) - EPS || (Math.abs(balanceValue(t, c) - balanceValue(old, c)) < EPS && compare(t, old, c) > 0)) : compare(t, old, c) > 0;
                }
            }
        }
        if (!(betterShape || better || added || envelopeIndex >= -1))
            return false;
        const snap = typeof t.snapshot === 'function' ? t.snapshot() : { ...t, grid: [...t.grid], sCrop: [...t.sCrop], fCrop: [...t.fCrop], count: [...t.count] };
        snap.shapeId = shapeId;
        snap.variance = balanceValue(snap, c);
        snap.fairness = fairnessVariance(snap);
        snap.feasible = feasible(snap, c);
        snap.vec = vec;
        if (envelopeIndex >= -1) {
            this.envelope.add(snap, envelopeIndex);
            if (bounded && this.multi)
                this.items = this.envelope.points;
        }
        if (betterShape)
            this.byShape.set(shapeId, snap);
        if (better)
            this.best = snap;
        if (added) {
            if (eq >= 0)
                this.items[eq] = snap;
            else {
                this.items = this.items.filter(p => !dominates(vec, p.vec));
                this.items.push(snap);
            }
            if (this.items.length > this.limit)
                this.thin();
        }
        this.version++;
        return true;
    }
    thin() {
        // Keep extreme points and maximize objective-space crowding; archive is approximate.
        const a = this.items, n = a.length, d = a[0].vec.length, dist = new Float64Array(n);
        for (let j = 0; j < d; j++) {
            const ix = Array.from({ length: n }, (_, i) => i).sort((p, q) => a[p].vec[j] - a[q].vec[j]);
            const range = a[ix[n - 1]].vec[j] - a[ix[0]].vec[j];
            if (!range)
                continue;
            dist[ix[0]] = dist[ix[n - 1]] = Infinity;
            for (let i = 1; i < n - 1; i++)
                dist[ix[i]] += (a[ix[i + 1]].vec[j] - a[ix[i - 1]].vec[j]) / range;
        }
        let drop = 0;
        for (let i = 1; i < n; i++)
            if (dist[i] < dist[drop])
                drop = i;
        this.items.splice(drop, 1);
        this.truncated = true;
    }
    result() {
        const envelope = this.envelope.sorted();
        return {
            best: this.best,
            envelope,
            knee: findKnee(envelope),
            front: this.multi
                ? [...this.items].sort((a, b) =>
                    b.vec[0] - a.vec[0] || b.vec[1] - a.vec[1] || b.s + b.f - a.s - a.f)
                : [],
            byShape: [...this.byShape.values()].sort((a, b) => -compare(a, b, this.c)),
            truncated: this.truncated
        };
    }
}
function ensureAll(grid, k, rand) {
    const count = new Int32Array(k);
    for (const v of grid)
        count[v]++;
    for (let c = 0; c < k; c++)
        if (!count[c]) {
            const choices = [];
            for (let i = 0; i < grid.length; i++)
                if (count[grid[i]] > 1)
                    choices.push(i);
            if (!choices.length)
                break;
            const i = pick(choices, rand);
            count[grid[i]]--;
            grid[i] = c;
            count[c]++;
        }
    return grid;
}
export function seedGrid(model, c, variant, rand) {
    const k = c.k, off = Math.floor(rand() * k);
    let g;
    if (variant === 0)
        g = model.coords.map(([r, col]) => (r + col) % k);
    else if (variant === 1)
        g = model.coords.map(([r, col]) => (r + 2 * col) % k);
    else if (variant === 2)
        g = Array(model.n).fill(off);
    else if (variant === 3)
        g = model.coords.map(([r, col]) => col < model.cols / 2 ? off : (r + col) % k);
    else if (variant === 4)
        g = model.coords.map(([r, col]) => r + col < (model.rows + model.cols) / 2 ? off : (r + col) % k);
    else if (variant === 5)
        g = model.coords.map(([r, col]) => (r + col) % Math.min(k, 3));
    else if (variant === 7)
        g = model.coords.map(([r, col]) => ((r - col) % k + k) % k);
    else if (variant === 8)
        g = model.coords.map(([r, col]) => (2 * r + col) % k);
    else if (variant === 9)
        g = model.coords.map(([r, col]) => ((r - 2 * col) % k + k) % k);
    else if (variant === 10)
        g = model.coords.map(([r, col]) => (Math.floor(r / 2) + Math.floor(col / 2)) % k);
    else if (variant === 11)
        g = model.coords.map(([r, col]) => Math.floor(r * k / model.rows));
    else if (variant === 12)
        g = model.coords.map(([r, col]) => Math.floor(col * k / model.cols));
    else if (variant === 13)
        g = model.coords.map(([r, col]) => Math.floor((r + col) * k / (model.rows + model.cols - 1)));
    else
        g = Array.from({ length: model.n }, () => Math.floor(rand() * k));
    return c.requireAll ? ensureAll(g, k, rand) : g;
}
function goals(c, model) {
    const standard = () => ({ type: 'main' });
    if (c.mode === 'pareto')
        return [0, 1, .25, .5, .75, .1, .9, .375, .625].map(w => ({ type: 'weight', weights: [w, 1 - w] }));
    if (c.mode === 'fairPareto')
        return [
            [1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [.65, .25, .1], [.25, .65, .1],
            [.45, .45, .1], [.35, .35, .3], [.6, .1, .3], [.1, .6, .3], [.2, .2, .6],
            [.05, .75, .2], [.75, .05, .2]
        ].map(weights => ({ type: 'weight', weights }));
    if (c.mode === 'cropPareto') {
        const d = c.targets.length, arr = [];
        for (let j = 0; j < d; j++)
            arr.push({ type: 'weight', weights: Array.from({ length: d }, (_, i) => +(i === j)) });
        arr.push({ type: 'weight', weights: Array(d).fill(1 / d) });
        for (let j = 0; j < Math.min(d, 4); j++)
            arr.push({ type: 'weight', weights: Array.from({ length: d }, (_, i) => i === j ? .65 : .35 / (d - 1)) });
        return arr;
    }
    return [standard(), standard(), standard(), standard()];
}
function energy(t, c, g) {
    const searchVector = () => c.mode === 'fairPareto' ? searchObjectives(t, t.model, c.k) : objectiveVector(t, c);
    let s;
    if (g.type === 'weight') {
        const v = searchVector();
        s = v.reduce((sum, x, i) => sum + x * g.weights[i], 0);
    }
    else if (g.type === 'epsilon') {
        const v = searchVector();
        s = v[g.main];
        for (const [i, lim] of g.limits) {
            const limit = c.mode === 'fairPareto' ? searchLimit(lim, i, t.model, c.k) : lim;
            s -= g.penalty * Math.max(0, limit - v[i]);
        }
    }
    else if (c.mode === 'threshold')
        s = t.s - (t.model.capS + 1) * Math.max(0, c.minF - t.f);
    else if (c.mode === 'thresholdF')
        s = t.f - (t.model.capF + 1) * Math.max(0, c.minS - t.s);
    else
        s = scalar(t, c);
    if (c.requireAll) {
        let missing = 0;
        for (const n of t.count)
            if (!n)
                missing++;
        s -= missing * (t.model.capS + t.model.capF + 1) * 2;
    }
    if (c.maxV != null) {
        // Smooth constraint penalty for exploration; the archive enforces V exactly.
        const excess = Math.max(0, Math.sqrt(fairnessVariance(t)) - Math.sqrt(c.maxV));
        s -= (g.fairPenalty || 12) * excess;
    }
    // Small smooth bias guides annealing among ties; archive always uses strict lexicographic comparison.
    if (c.balance && c.mode !== 'fairPareto')
        s -= .099 * balanceValue(t, c) / Math.max(1, (t.model.capS + t.model.capF) ** 2);
    return s;
}
function mutate(t, rand, swapRate = .18) {
    const n = t.grid.length, k = t.k, i = Math.floor(rand() * n), a = t.grid[i];
    if (n > 1 && rand() < swapRate) {
        const j = Math.floor(rand() * n), b = t.grid[j];
        if (i === j || a === b)
            return [];
        t.set(i, b);
        t.set(j, a);
        return [[i, a], [j, b]];
    }
    const b = (a + 1 + Math.floor(rand() * (k - 1))) % k;
    t.set(i, b);
    return [[i, a]];
}
function revert(t, changes) {
    for (let i = changes.length - 1; i >= 0; i--)
        t.set(...changes[i]);
}
export function anneal(model, c, g, initial, steps, rand, archive, shapeId, temperature = 2.4) {
    const t = new Tracker(model, initial, c.k);
    let cur = energy(t, c, g), best = cur, bestGrid = Array.from(t.grid);
    archive.consider(t, shapeId);
    const cooling = Math.pow(.035 / temperature, 1 / Math.max(steps, 1));
    let temp = temperature;
    for (let i = 0; i < steps; i++) {
        const ch = mutate(t, rand);
        if (!ch.length) {
            temp *= cooling;
            continue;
        }
        const next = energy(t, c, g);
        if (next >= cur || rand() < Math.exp((next - cur) / temp)) {
            cur = next;
            if (next > best + EPS) {
                best = next;
                bestGrid = Array.from(t.grid);
            }
            if (i % 5 === 0 || next >= best - EPS)
                archive.consider(t, shapeId);
        }
        else
            revert(t, ch);
        temp *= cooling;
    }
    archive.consider(t, shapeId);
    archive.consider(new Tracker(model, bestGrid, c.k), shapeId);
    return bestGrid;
}
// Exact enumeration within a selected local block, not a globally exact solver.
export function optimizeBlock(t, c, g, indices, archive, shapeId) {
    let best = energy(t, c, g), bestValues = indices.map(i => t.grid[i]);
    const old = bestValues.slice();
    let changed = false;
    const dfs = (depth) => {
        if (depth === indices.length) {
            const v = energy(t, c, g);
            if (v > best + EPS) {
                best = v;
                bestValues = indices.map(i => t.grid[i]);
            }
            archive.consider(t, shapeId);
            return;
        }
        const i = indices[depth], start = t.grid[i];
        for (let color = 0; color < c.k; color++) {
            t.set(i, color);
            dfs(depth + 1);
        }
        t.set(i, start);
    };
    dfs(0);
    for (let j = 0; j < indices.length; j++) {
        if (bestValues[j] !== old[j])
            changed = true;
        t.set(indices[j], bestValues[j]);
    }
    archive.consider(t, shapeId);
    return changed;
}
function blockAt(model, rand, k) {
    const i = Math.floor(rand() * model.n), [r, c] = model.coords[i];
    let ids = [[r, c], [r + 1, c], [r, c + 1], [r + 1, c + 1]].map(p => model.map.get(p.join(','))).filter(x => x !== undefined);
    const max = k >= 6 ? 3 : 4;
    if (ids.length < 2)
        ids = [i, ...model.neighbors[i].slice(0, max - 1)];
    return ids.slice(0, max);
}
export function localSearch(model, c, g, initial, rand, archive, shapeId, blocks = 18) {
    const t = new Tracker(model, initial, c.k);
    archive.consider(t, shapeId);
    for (let pass = 0; pass < blocks; pass++) {
        // Occasionally perturb the incumbent and re-optimize a connected block.
        if (pass > 0 && pass % 7 === 0) {
            for (let j = 0; j < Math.max(1, Math.floor(model.n * .04)); j++)
                mutate(t, rand, .35);
        }
        optimizeBlock(t, c, g, blockAt(model, rand, c.k), archive, shapeId);
        // 1-flip exhaustive coordinate sweep around the block.
        if (pass % 4 === 0) {
            const start = Math.floor(rand() * model.n);
            for (let j = 0; j < model.n; j++)
                optimizeBlock(t, c, g, [(start + j) % model.n], archive, shapeId);
        }
    }
    return Array.from(t.grid);
}
function deepGoal(c, model, archive, round, rand) {
    if (!archive.multi)
        return { type: 'main' };
    const d = c.mode === 'fairPareto' ? 3 : c.mode === 'pareto' ? 2 : c.targets.length;
    if (round % 3 !== 0 && archive.items.length >= 2) {
        const main = round % d, other = (main + 1 + Math.floor(rand() * (d - 1))) % d;
        const a = [...archive.items].sort((x, y) => x.vec[other] - y.vec[other]);
        let lim;
        if (round % 3 === 1) {
            let gaps = [];
            for (let j = 1; j < a.length; j++)
                if (a[j].vec[other] > a[j - 1].vec[other] + 1)
                    gaps.push([a[j - 1].vec[other], a[j].vec[other]]);
            if (gaps.length) {
                const [l, h] = pick(gaps, rand);
                lim = (l + h) / 2;
                if (c.mode !== 'fairPareto' || other !== 2)
                    lim = Math.round(lim);
            }
            else
                lim = pick(a, rand).vec[other];
        }
        else
            lim = pick(a, rand).vec[other];
        const limits = [[other, lim]];
        if (c.mode === 'fairPareto' && round % 5 === 2) {
            const third = 3 - main - other;
            const anchor = pick(a, rand);
            limits.push([third, anchor.vec[third]]);
        }
        return { type: 'epsilon', main, limits, penalty: Math.max(3, Math.min(12, (model.capS + model.capF) / model.n)) };
    }
    const w = Array.from({ length: d }, () => -Math.log(Math.max(1e-10, rand()))), sum = w.reduce((s, x) => s + x, 0);
    return { type: 'weight', weights: w.map(x => x / sum) };
}
function seedFromArchive(model, c, archive, shapeId, rand, variant) {
    const candidates = [...archive.items, ...archive.envelope.points].filter(x => x.shapeId === shapeId);
    const prev = archive.byShape.get(shapeId);
    if (prev && rand() < .85) {
        const p = candidates.length && rand() < .7 ? pick(candidates, rand) : prev;
        const g = Array.from(p.grid);
        if (rand() < .65)
            for (let j = 0; j < Math.max(1, Math.floor(model.n * .06)); j++)
                g[Math.floor(rand() * model.n)] = Math.floor(rand() * c.k);
        return c.requireAll ? ensureAll(g, c.k, rand) : g;
    }
    return seedGrid(model, c, variant, rand);
}
const yieldLoop = () => new Promise(r => setTimeout(r, 0));
export async function solve(input, hooks = {}) {
    const c = normalizeConfig(input), rand = rng(c.seed), archive = new Archive(c), start = performance.now();
    let tries = 0, round = 0, last = 0;
    const send = (msg) => hooks.update?.(msg), stopped = () => hooks.stopped?.() === true;
    send({ type: 'status', phase: 'shapes', message: hooks.resume ? '載入快速探索結果…' : '採樣與 D4 去重農田形狀…' });
    const resume = hooks.resume;
    const shapes = resume ? resume.shapes : generateShapes(c, rand);
    if (!resume) {
        shapes.forEach((shape, index) => {
            shape.id = `shape-${index}`;
        });
    }
    const count = c.landMode === 'rect' ? 1 : c.candidates;
    const selected = resume ? shapes : selectCandidates(shapes, c,
        c.depth || c.reserveDepth ? Math.min(shapes.length, count * 2) : count);
    const quick = selected.slice(0, count);
    const models = new Map();
    const getModel = shape => {
        if (!models.has(shape.id))
            models.set(shape.id, buildModel(shape.coords, c.rule));
        return models.get(shape.id);
    };
    send({ type: 'shapes', shapes: selected, sampled: resume?.sampled ?? shapes.length, quickCount: quick.length });
    const publish = (phase, force = false, extra = {}) => {
        const now = performance.now();
        if (!force && now - last < 220)
            return;
        last = now;
        send({ type: 'results', phase, elapsed: (now - start) / 1000, tries, round, ...archive.result(), ...extra });
    };
    if (resume) {
        // Re-evaluate saved grids; never trust previously supplied scores.
        // Keep even infeasible grids as starting points for feasibility repair.
        for (const saved of resume.seeds || []) {
            const shape = selected.find(candidate => candidate.id === saved.shapeId);
            if (!shape || saved.grid.length !== shape.coords.length ||
                !saved.grid.every(value => Number.isInteger(value) && value >= 0 && value < c.k))
                continue;
            const model = getModel(shape);
            archive.consider(new Tracker(model, saved.grid, c.k), shape.id);
        }
        if (!models.size && selected.length)
            getModel(selected[0]);
        publish('deep', true, { doneShapes: models.size, deepElapsed: 0, deepBudget: c.depth });
    }
    for (let i = 0; !resume && i < quick.length; i++) {
        if (stopped())
            break;
        const shape = quick[i], model = buildModel(shape.coords, c.rule);
        models.set(shape.id, model);
        const gs = goals(c, model);
        // Always evaluate structured seeds, including the exact all-same bound when allowed.
        for (let v = 0; v < 14; v++)
            archive.consider(new Tracker(model, seedGrid(model, c, v, rand), c.k), shape.id);
        for (let j = 0; j < gs.length; j++) {
            if (stopped())
                break;
            const initial = j % 3 === 0 ? seedFromArchive(model, c, archive, shape.id, rand, j % 14) : seedGrid(model, c, j % 14, rand);
            anneal(model, c, gs[j], initial, Math.max(650, model.n * 24), rand, archive, shape.id);
            tries++;
            publish('quick', false, { doneShapes: i + 1, activeShape: shape.id });
            await yieldLoop();
        }
        publish('quick', true, { doneShapes: i + 1, activeShape: shape.id });
    }
    if (!resume)
        publish('quickDone', true, { doneShapes: models.size });
    if (!c.depth || stopped()) {
        publish('done', true, { doneShapes: models.size });
        return { config: c, shapes: selected, ...archive.result() };
    }
    const deepStart = performance.now(), deadline = deepStart + c.depth * 1000;
    while (!stopped() && performance.now() < deadline) {
        // Open more candidate shapes gradually; then cycle across all explored shapes.
        let shape;
        if (round % 3 === 0 && models.size < selected.length)
            shape = selected.find(s => !models.has(s.id));
        else {
            const a = selected.filter(s => models.has(s.id));
            shape = a[round % a.length];
        }
        let model = models.get(shape.id);
        if (!model) {
            model = buildModel(shape.coords, c.rule);
            models.set(shape.id, model);
            for (let v = 0; v < 14; v++)
                archive.consider(new Tracker(model, seedGrid(model, c, v, rand), c.k), shape.id);
        }
        const g = deepGoal(c, model, archive, round, rand);
        if (c.maxV != null)
            g.fairPenalty = [8, 16, 32, 64][round % 4];
        let initial = seedFromArchive(model, c, archive, shape.id, rand, round % 15);
        // When no feasible incumbent exists, try a previously explored grid
        // near the requested fairness cap rather than starting from scratch.
        if (resume && !archive.byShape.has(shape.id)) {
            const saved = (resume.seeds || []).filter(point => point.shapeId === shape.id)
                .sort((a, b) => {
                    const violation = point => Math.max(0, Math.sqrt(point.fairness) - Math.sqrt(c.maxV ?? Infinity))
                        + (c.mode === 'threshold' ? Math.max(0, c.minF - point.f) : 0)
                        + (c.mode === 'thresholdF' ? Math.max(0, c.minS - point.s) : 0);
                    return violation(a) - violation(b) || -compare(a, b, c);
                });
            if (saved.length && round % 3 !== 0)
                initial = Array.from(saved[round % Math.min(8, saved.length)].grid);
        }
        // Different optimization method: exact neighborhood enumeration + perturbation + coordinate descent.
        // A small annealing kick alternates with local search to leave local minima.
        const seed = round % 4 === 0 ? anneal(model, c, g, initial, Math.max(400, model.n * 12), rand, archive, shape.id, 1.7) : initial;
        localSearch(model, c, g, seed, rand, archive, shape.id, model.n > 120 ? 5 : 8);
        round++;
        tries++;
        publish('deep', false, { doneShapes: models.size, activeShape: shape.id, deepElapsed: (performance.now() - deepStart) / 1000, deepBudget: c.depth });
        await yieldLoop();
    }
    publish('done', true, { doneShapes: models.size, deepElapsed: (performance.now() - deepStart) / 1000, deepBudget: c.depth });
    return { config: c, shapes: selected, ...archive.result() };
}
