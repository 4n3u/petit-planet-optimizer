import { normalize, signature, rectangle, buildModel } from './model.js';
const dirs4 = [[0, 1], [0, -1], [1, 0], [-1, 0]], key = (r, c) => `${r},${c}`;
export function rng(seed = 1234567) {
    let x = seed >>> 0;
    return () => {
        x = (x + 0x6D2B79F5) >>> 0;
        let t = x;
        t = Math.imul(t ^ t >>> 15, t | 1);
        t ^= t + Math.imul(t ^ t >>> 7, t | 61);
        return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
}
function choose(a, rand) {
    return a[Math.floor(rand() * a.length)];
}
function connected(coords) {
    if (!coords.length)
        return false;
    const s = new Set(coords.map(p => key(...p))), seen = new Set([key(...coords[0])]), q = [coords[0]];
    for (let i = 0; i < q.length; i++) {
        const [r, c] = q[i];
        for (const [a, b] of dirs4) {
            const k = key(r + a, c + b);
            if (s.has(k) && !seen.has(k)) {
                seen.add(k);
                q.push([r + a, c + b]);
            }
        }
    }
    return seen.size === coords.length;
}
// Frontier cells have only four possible degrees. Maintain four buckets
// with O(1) insertion, promotion and swap-removal. Weighted selection is
// equivalent to choosing a degree bucket then a uniform cell in that bucket.
function grow(n, rand) {
    const coords = [[0, 0]], occupied = new Set(['0,0']);
    const bias = 1 + rand() * 4;
    const weights = Array.from({ length: 5 }, (_, degree) => Math.pow(degree, bias));
    const buckets = Array.from({ length: 5 }, () => []);
    const frontier = new Map();
    const remove = entry => {
        const bucket = buckets[entry.degree];
        const tail = bucket.pop();
        if (tail !== entry) {
            bucket[entry.index] = tail;
            tail.index = entry.index;
        }
    };
    const insert = entry => {
        const bucket = buckets[entry.degree];
        entry.index = bucket.length;
        bucket.push(entry);
    };
    const expand = ([r, c]) => {
        for (const [dr, dc] of dirs4) {
            const point = [r + dr, c + dc], id = key(...point);
            if (occupied.has(id)) {
                continue;
            }
            let entry = frontier.get(id);
            if (entry) {
                remove(entry);
                entry.degree++;
            }
            else {
                entry = { point, id, degree: 1, index: 0 };
                frontier.set(id, entry);
            }
            insert(entry);
        }
    };
    expand(coords[0]);
    while (coords.length < n) {
        let total = 0;
        for (let degree = 1; degree <= 4; degree++) {
            total += buckets[degree].length * weights[degree];
        }
        let u = rand() * total;
        let entry;
        for (let degree = 1; degree <= 4; degree++) {
            const bucket = buckets[degree];
            const mass = bucket.length * weights[degree];
            if (bucket.length && u < mass) {
                entry = bucket[Math.min(bucket.length - 1, Math.floor(u / weights[degree]))];
                break;
            }
            u -= mass;
        }
        // Guard against roundoff at the upper endpoint.
        if (!entry) {
            for (let degree = 4; degree >= 1; degree--) {
                if (buckets[degree].length) {
                    entry = buckets[degree][buckets[degree].length - 1];
                    break;
                }
            }
        }
        remove(entry);
        frontier.delete(entry.id);
        occupied.add(entry.id);
        coords.push(entry.point);
        expand(entry.point);
    }
    return coords;
}
function trim(m, n, N, rand, variant) {
    let a = rectangle(m, n);
    const cr = (m - 1) / 2, cc = (n - 1) / 2;
    while (a.length > N) {
        const set = new Set(a.map(p => key(...p)));
        const cand = a.map((p, i) => ({ p, i, d: dirs4.reduce((s, [dr, dc]) => s + set.has(key(p[0] + dr, p[1] + dc)), 0) })).filter(o => o.d < 4);
        for (const o of cand) {
            const [r, c] = o.p;
            const rad = Math.hypot((r - cr) / (m || 1), (c - cc) / (n || 1));
            o.w = variant === 0 ? rad * 12 - o.d * .35 + rand() * .22 : variant === 1 ? -o.d + rad + rand() * 1.6 : rad * 4 + rand() * 2.3 - o.d * .2;
        }
        cand.sort((a, b) => b.w - a.w);
        let done = false;
        for (const o of cand) {
            const b = a.filter((_, i) => i !== o.i);
            if (connected(b)) {
                a = b;
                done = true;
                break;
            }
        }
        if (!done)
            break;
    }
    return a;
}
function perturb(raw, rand) {
    let a = raw.slice();
    const set = new Set(a.map(p => key(...p)));
    const boundary = a.filter(([r, c]) => dirs4.some(([dr, dc]) => !set.has(key(r + dr, c + dc))));
    if (!boundary.length)
        return a;
    for (let t = 0; t < 8; t++) {
        const p = choose(boundary, rand), b = a.filter(x => x !== p);
        if (!connected(b))
            continue;
        const bs = new Set(b.map(x => key(...x))), front = new Map();
        for (const [r, c] of b)
            for (const [dr, dc] of dirs4) {
                const v = [r + dr, c + dc], k = key(...v);
                if (!bs.has(k))
                    front.set(k, v);
            }
        const choices = [...front.values()];
        if (choices.length) {
            b.push(choose(choices, rand));
            return b;
        }
    }
    return a;
}
function makeShape(coords, rule, id = signature(coords)) {
    const model = buildModel(coords, rule);
    const { n, rows, cols, capS, capF } = model;
    return { id, coords: model.coords, n, rows, cols, capS, capF, label: rows * cols === n ? `${rows}×${cols} 矩形` : `${rows}×${cols} 外框 · ${n} 格` };
}
export function generateShapes(config, rand = rng(config.seed)) {
    if (config.landMode === 'rect')
        return [makeShape(rectangle(config.rows, config.cols), config.rule)];
    const N = config.tiles, limit = config.samples, shapes = new Map();
    // Keep the parent pool sorted incrementally instead of sorting the
    // entire sampled population at every perturbation.
    const ranked = [];
    const add = raw => {
        if (raw.length !== N || !connected(raw))
            return;
        const s = signature(raw);
        if (!shapes.has(s)) {
            const shape = makeShape(raw, config.rule, s);
            shapes.set(s, shape);
            const score = shape.capS + shape.capF;
            let low = 0, high = ranked.length;
            while (low < high) {
                const mid = (low + high) >>> 1;
                if (ranked[mid].capS + ranked[mid].capF >= score) {
                    low = mid + 1;
                }
                else {
                    high = mid;
                }
            }
            ranked.splice(low, 0, shape);
        }
    };
    for (let m = 1; m * m <= N; m++)
        if (N % m === 0)
            add(rectangle(m, N / m));
    const side = Math.floor(Math.sqrt(N));
    const rem = N - side * side;
    if (rem === 1) {
        const core = rectangle(side, side);
        for (let c = 0; c < side; c++)
            add([...core, [-1, c]]);
    }
    const bounds = [];
    for (let m = Math.max(2, side - 3); m <= side + 3; m++)
        for (let n = m; n <= side + 5; n++)
            if (m * n >= N && m * n - N <= 2 * side + 5)
                bounds.push([m, n]);
    bounds.sort((a, b) => a[0] * a[1] - b[0] * b[1] || Math.abs(a[0] - a[1]) - Math.abs(b[0] - b[1]));
    for (const [m, n] of bounds) {
        for (let t = 0; t < 4 && shapes.size < limit; t++)
            add(trim(m, n, N, rand, t % 3));
    }
    // Compact disks at different offsets; ties randomized for boundary variants.
    for (const [cr, cc] of [[0, 0], [.5, 0], [.5, .5], [.25, .25]])
        for (let t = 0; t < 3 && shapes.size < limit; t++) {
            const points = [];
            for (let r = -side - 2; r <= side + 2; r++)
                for (let c = -side - 2; c <= side + 2; c++)
                    points.push({ p: [r, c], d: (r - cr) ** 2 + (c - cc) ** 2 + rand() * .03 });
            points.sort((a, b) => a.d - b.d);
            add(points.slice(0, N).map(o => o.p));
        }
    for (let t = 0; shapes.size < limit && t < limit * 15; t++) {
        let raw;
        if (t % 5 === 0 || !ranked.length)
            raw = grow(N, rand);
        else if (t % 3 === 0 && bounds.length) {
            const [m, n] = choose(bounds, rand);
            raw = trim(m, n, N, rand, t % 3);
        }
        else {
            const poolSize = Math.min(ranked.length, Math.max(5, Math.floor(ranked.length / 3)));
            raw = ranked[Math.floor(rand() * poolSize)].coords;
            for (let i = 0; i < 1 + t % 4; i++)
                raw = perturb(raw, rand);
        }
        add(raw);
    }
    return [...shapes.values()];
}
// A rectangle with equal-size rectangular crop blocks can be a much better
// low-variance seed than a shape with a slightly larger geometric capacity.
// Prefer compact rectangles, and prefer exact block tilings when available.
function rectangleBaseline(shapes, k) {
    const rectangles = shapes.filter(shape => shape.rows * shape.cols === shape.n);
    const canTile = shape => {
        for (let rowBlocks = 1; rowBlocks <= k; rowBlocks++) {
            if (k % rowBlocks === 0 && shape.rows % rowBlocks === 0 &&
                shape.cols % (k / rowBlocks) === 0) {
                return true;
            }
        }
        return false;
    };
    return rectangles.sort((a, b) =>
        Number(canTile(b)) - Number(canTile(a)) ||
        Math.abs(a.rows - a.cols) - Math.abs(b.rows - b.cols) ||
        b.capS + b.capF - a.capS - a.capF)[0];
}

export function selectCandidates(shapes, config, limit) {
    const by = (fn) => [...shapes].sort((a, b) => fn(b) - fn(a) || b.capS + b.capF - a.capS - a.capF || a.id.localeCompare(b.id));
    const S = by(x => x.capS), F = by(x => x.capF), sum = by(x => x.capS + x.capF), w = by(x => config.weight * x.capS + (1 - config.weight) * x.capF);
    let mode = config.mode;
    if (mode === 'cropPareto')
        mode = config.cropMetric === 'S' ? 'S' : config.cropMetric === 'F' ? 'F' : 'pareto';
    // Scan equal-S groups in decreasing capacity order. Retain all ties
    // at an undominated (capS, capF) pair, as in the original selector.
    const pareto = [];
    let maxF = -Infinity;
    for (let i = 0; i < S.length;) {
        let j = i + 1;
        while (j < S.length && S[j].capS === S[i].capS) {
            j++;
        }
        const groupMaxF = S[i].capF;
        if (groupMaxF > maxF) {
            for (let p = i; p < j && S[p].capF === groupMaxF; p++) {
                pareto.push(S[p]);
            }
        }
        maxF = Math.max(maxF, groupMaxF);
        i = j;
    }
    const all = [], seen = new Set();
    const add = a => {
        if (a && all.length < limit && !seen.has(a.id)) {
            all.push(a);
            seen.add(a.id);
        }
    };
    if (mode === 'S')
        add(S[0]);
    else if (mode === 'F')
        add(F[0]);
    else if (mode === 'sum')
        add(sum[0]);
    else if (mode === 'weighted')
        add(w[0]);
    else if (mode === 'threshold') {
        add(S[0]);
        add(F[0]);
    }
    else {
        add(S[0]);
        add(F[0]);
    }
    // Capacity alone is an unconstrained upper bound. Reserve a slot for a
    // compact rectangle rather than letting all slots be filled by irregular
    // high-capacity shapes. Keep the primary capacity endpoints first.
    add(rectangleBaseline(shapes, config.k));
    if (mode === 'S' || mode === 'F') {
        const q = mode === 'S' ? S : F;
        for (const a of q)
            add(a);
    }
    else {
        add(sum[0]);
        add(w[0]);
        for (const a of pareto)
            add(a);
        for (let i = 0; i < shapes.length && all.length < limit; i++) {
            add(S[i]);
            add(F[i]);
            add(sum[i]);
            add(w[i]);
        }
    }
    return all.slice(0, limit);
}
