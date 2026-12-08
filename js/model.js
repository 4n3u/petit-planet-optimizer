// Geometry, trigger rules and an incremental objective evaluator. No DOM dependencies.
export const DIRS = [[0, 1], [1, 0], [1, 1], [1, -1]];
const key = (r, c) => `${r},${c}`;
export function normalize(coords) {
    const a = Math.min(...coords.map(p => p[0])), b = Math.min(...coords.map(p => p[1]));
    return coords.map(([r, c]) => [r - a, c - b]).sort((p, q) => p[0] - q[0] || p[1] - q[1]);
}
export function signature(coords) {
    let best = null;
    for (let f = 0; f < 2; f++)
        for (let t = 0; t < 4; t++) {
            const v = normalize(coords.map(([r, c]) => {
                if (f)
                    r = -r;
                for (let i = 0; i < t; i++)
                    [r, c] = [c, -r];
                return [r, c];
            })).map(p => p.join(',')).join(';');
            if (best === null || v < best)
                best = v;
        }
    return best;
}
export function rectangle(m, n) {
    return Array.from({ length: m * n }, (_, i) => [Math.floor(i / n), i % n]);
}
export function buildModel(raw, rule = 'neighbor3x3') {
    const coords = normalize(raw), n = coords.length;
    const map = new Map(coords.map(([r, c], i) => [key(r, c), i]));
    const rows = 1 + Math.max(...coords.map(p => p[0])), cols = 1 + Math.max(...coords.map(p => p[1]));
    const neighbors = Array.from({ length: n }, () => []), edges = [], lines = [], incident = Array.from({ length: n }, () => []), owned = Array.from({ length: n }, () => []);
    for (let i = 0; i < n; i++) {
        const [r, c] = coords[i];
        for (let dr = -1; dr <= 1; dr++)
            for (let dc = -1; dc <= 1; dc++) {
                if (!dr && !dc)
                    continue;
                const j = map.get(key(r + dr, c + dc));
                if (j !== undefined) {
                    neighbors[i].push(j);
                    if (j > i)
                        edges.push([i, j]);
                }
            }
        for (const [dr, dc] of DIRS) {
            const j = map.get(key(r + dr, c + dc)), k = map.get(key(r + 2 * dr, c + 2 * dc));
            if (j === undefined || k === undefined)
                continue;
            const cells = [i, j, k], owners = [];
            if (rule === 'throughSelf')
                owners.push(...cells);
            else {
                const [mr, mc] = coords[j];
                for (let a = -1; a <= 1; a++)
                    for (let b = -1; b <= 1; b++) {
                        const p = map.get(key(mr + a, mc + b));
                        if (p !== undefined && cells.every(x => Math.abs(coords[x][0] - mr - a) <= 1 && Math.abs(coords[x][1] - mc - b) <= 1))
                            owners.push(p);
                    }
            }
            const id = lines.length;
            lines.push({ cells, owners });
            for (const x of cells)
                incident[x].push(id);
            for (const x of owners)
                owned[x].push(id);
        }
    }
    const capS = lines.reduce((s, l) => s + l.owners.length, 0), capF = 2 * edges.length;
    return { coords, n, rows, cols, map, rule, neighbors, edges, lines, incident, owned, capS, capF };
}
export function validLine(grid, { cells: [a, b, c] }) {
    return grid[a] !== grid[b] && grid[a] !== grid[c] && grid[b] !== grid[c];
}
export function variance(values) {
    const n = values.length;
    if (!n)
        return 0;
    let sum = 0, sq = 0;
    for (const x of values) {
        sum += x;
        sq += x * x;
    }
    return Math.max(0, (sq * n - sum * sum) / (n * n));
}
export function cropVector(x, metric = 'sum') {
    if (metric === 'S')
        return Array.from(x.sCrop);
    if (metric === 'F')
        return Array.from(x.fCrop);
    return Array.from(x.sCrop, (v, i) => v + x.fCrop[i]);
}
export class Tracker {
    constructor(model, grid, k) {
        this.model = model;
        this.k = k;
        this.grid = Uint8Array.from(grid);
        this.s = 0;
        this.f = 0;
        // Integer sufficient statistics for all variance metrics.
        this.sSquare = 0;
        this.fSquare = 0;
        this.cross = 0;
        this.missing = k;
        this.sCell = new Int32Array(model.n);
        this.fCell = new Int32Array(model.n);
        this.sCrop = new Int32Array(k);
        this.fCrop = new Int32Array(k);
        this.count = new Int32Array(k);
        this.lineValid = new Uint8Array(model.lines.length);
        for (const x of this.grid) {
            if (this.count[x]++ === 0) {
                this.missing--;
            }
        }
        model.lines.forEach((l, id) => {
            if (validLine(this.grid, l)) {
                this.lineValid[id] = 1;
                for (const p of l.owners)
                    this.addS(p, 1);
            }
        });
        for (const [a, b] of model.edges)
            if (this.grid[a] === this.grid[b]) {
                this.addF(a, 1);
                this.addF(b, 1);
            }
    }
    // Transfer crop-level score mass while maintaining exact second moments.
    // The cross moment also supports Var(S_i + F_i) and weighted objectives.
    adjustCropS(crop, delta) {
        this.sSquare += delta * (2 * this.sCrop[crop] + delta);
        this.cross += delta * this.fCrop[crop];
        this.sCrop[crop] += delta;
    }
    adjustCropF(crop, delta) {
        this.fSquare += delta * (2 * this.fCrop[crop] + delta);
        this.cross += delta * this.sCrop[crop];
        this.fCrop[crop] += delta;
    }
    get fairnessNumerator() {
        return this.k * (this.sSquare + this.fSquare) - this.s * this.s - this.f * this.f;
    }
    get fairness() {
        return this.fairnessNumerator / (this.k * this.k);
    }
    scoreVariance(weightS, weightF) {
        const k = this.k;
        const sum = weightS * this.s + weightF * this.f;
        const squares = weightS * weightS * this.sSquare + weightF * weightF * this.fSquare +
            2 * weightS * weightF * this.cross;
        return Math.max(0, (k * squares - sum * sum) / (k * k));
    }
    addS(i, d) {
        this.sCell[i] += d;
        this.adjustCropS(this.grid[i], d);
        this.s += d;
    }
    addF(i, d) {
        this.fCell[i] += d;
        this.adjustCropF(this.grid[i], d);
        this.f += d;
    }
    set(i, v) {
        const old = this.grid[i];
        if (old === v)
            return;
        if (--this.count[old] === 0) {
            this.missing++;
        }
        if (this.count[v]++ === 0) {
            this.missing--;
        }
        const s = this.sCell[i], f = this.fCell[i];
        if (s) {
            this.adjustCropS(old, -s);
            this.adjustCropS(v, s);
        }
        if (f) {
            this.adjustCropF(old, -f);
            this.adjustCropF(v, f);
        }
        this.grid[i] = v;
        for (const id of this.model.incident[i]) {
            const l = this.model.lines[id], b = +validLine(this.grid, l), d = b - this.lineValid[id];
            if (d) {
                this.lineValid[id] = b;
                for (const p of l.owners)
                    this.addS(p, d);
            }
        }
        for (const j of this.model.neighbors[i]) {
            const d = +(this.grid[j] === v) - +(this.grid[j] === old);
            if (d) {
                this.addF(i, d);
                this.addF(j, d);
            }
        }
    }
    allUsed() {
        return this.missing === 0;
    }
    snapshot() {
        return { grid: Array.from(this.grid), s: this.s, f: this.f, sCrop: Array.from(this.sCrop), fCrop: Array.from(this.fCrop), count: Array.from(this.count) };
    }
}
export function evaluate(model, grid, k) {
    return new Tracker(model, grid, k);
}
export function inspect(tracker, i) {
    return { lines: tracker.model.owned[i].filter(id => tracker.lineValid[id]).map(id => tracker.model.lines[id].cells), same: tracker.model.neighbors[i].filter(j => tracker.grid[i] === tracker.grid[j]) };
}
