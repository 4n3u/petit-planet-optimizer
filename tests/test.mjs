import assert from 'node:assert/strict';
import { rectangle, buildModel, signature, Tracker, variance, inspect } from '../js/model.js';
import { generateShapes, selectCandidates, rng } from '../js/shapes.js';
import { solve, Archive, normalizeConfig, compare, balanceValue, scalar, optimizeBlock, objectiveVector } from '../js/solver.js';
import { fairnessVariance, findKnee, dominates, searchObjectives, searchLimit } from '../js/pareto.js';
function naive(model, grid, k) {
    const sCell = Array(model.n).fill(0), fCell = Array(model.n).fill(0), sCrop = Array(k).fill(0), fCrop = Array(k).fill(0), count = Array(k).fill(0), dirs = [[0, 1], [1, 0], [1, 1], [1, -1]];
    for (let i = 0; i < model.n; i++) {
        const [r, c] = model.coords[i];
        count[grid[i]]++;
        for (let j = 0; j < model.n; j++)
            if (i !== j && Math.abs(model.coords[j][0] - r) <= 1 && Math.abs(model.coords[j][1] - c) <= 1 && grid[i] === grid[j])
                fCell[i]++;
        for (let a = 0; a < model.n; a++) {
            const [ar, ac] = model.coords[a];
            for (const [dr, dc] of dirs) {
                const b = model.map.get(`${ar + dr},${ac + dc}`), d = model.map.get(`${ar + 2 * dr},${ac + 2 * dc}`);
                if (b === undefined || d === undefined)
                    continue;
                const cells = [a, b, d];
                if (model.rule === 'throughSelf' ? !cells.includes(i) : !cells.every(x => Math.abs(model.coords[x][0] - r) <= 1 && Math.abs(model.coords[x][1] - c) <= 1))
                    continue;
                if (new Set(cells.map(x => grid[x])).size === 3)
                    sCell[i]++;
            }
        }
        sCrop[grid[i]] += sCell[i];
        fCrop[grid[i]] += fCell[i];
    }
    return { sCell, fCell, sCrop, fCrop, count, s: sCell.reduce((a, b) => a + b, 0), f: fCell.reduce((a, b) => a + b, 0) };
}
function check(t) {
    const x = naive(t.model, t.grid, t.k);
    for (const key of ['sCell', 'fCell', 'sCrop', 'fCrop', 'count'])
        assert.deepEqual(Array.from(t[key]), x[key], key);
    assert.equal(t.s, x.s);
    assert.equal(t.f, x.f);
}
const m = buildModel(rectangle(3, 3));
assert.equal(m.capS, 16);
assert.equal(m.capF, 40);
let t = new Tracker(m, Array(9).fill(0), 3);
assert.deepEqual(Array.from(t.fCell), [3, 5, 3, 5, 8, 5, 3, 5, 3]);
assert.equal(t.f, 40);
t.set(4, 1);
assert.equal(t.f, 24);
assert.deepEqual(Array.from(t.fCell), [2, 4, 2, 4, 0, 4, 2, 4, 2]);
check(t);
const latin = [0, 1, 2, 2, 0, 1, 1, 2, 0];
t = new Tracker(m, latin, 3);
assert.equal(t.s, 15);
assert.equal(t.f, 8);
assert.equal(new Tracker(buildModel(rectangle(3, 3), 'throughSelf'), latin, 3).s, 21);
assert.equal(inspect(t, 4).lines.length, 7);
for (let r = 1; r <= 7; r++)
    for (let c = 1; c <= 7; c++)
        assert.equal(buildModel(rectangle(r, c)).capF, 8 * r * c - 6 * r - 6 * c + 4);
assert.equal(signature([[0, 0], [1, 0], [1, 1]]), signature([[1, 1], [1, 2], [2, 2]]));
const rand = rng(77);
for (const rule of ['neighbor3x3', 'throughSelf']) {
    const model = buildModel(rectangle(5, 6).filter(([r, c]) => !(r === 0 && c === 1) && !(r === 3 && c === 3)), rule);
    const x = new Tracker(model, Array.from({ length: model.n }, () => Math.floor(rand() * 5)), 5);
    for (let i = 0; i < 250; i++) {
        const j = Math.floor(rand() * model.n), old = x.grid[j];
        x.set(j, Math.floor(rand() * 5));
        check(x);
        if (i % 3 === 0) {
            x.set(j, old);
            check(x);
        }
    }
}
const c = normalizeConfig({ landMode: 'auto', tiles: 50, k: 3, mode: 'pareto', samples: 60, candidates: 3, depth: 0, seed: 12345 });
const shapes = generateShapes(c);
assert.equal(new Set(shapes.map(x => x.id)).size, shapes.length);
assert(shapes.every(x => x.coords.length === 50));
const selected = selectCandidates(shapes, c, 6);
assert.equal(selected[0].capS, Math.max(...shapes.map(s => s.capS)));
assert(selected.some(x => x.capF === Math.max(...shapes.map(x => x.capF))));
const bc = normalizeConfig({ mode: 'sum', k: 3, balance: true });
const a = { s: 12, f: 6, sCrop: [4, 4, 4], fCrop: [2, 2, 2], count: [3, 3, 3] }, b = { s: 12, f: 6, sCrop: [12, 0, 0], fCrop: [6, 0, 0], count: [7, 1, 1] };
assert.equal(balanceValue(a, bc), 0);
assert.equal(variance([6, 6, 6]), 0);
assert(compare(a, b, bc) > 0);
assert(compare({ ...b, s: 13 }, a, bc) > 0);
const arch = new Archive(normalizeConfig({ mode: 'pareto', k: 3 }));
const tt = new Tracker(m, latin, 3);
arch.consider(tt, 'a');
arch.consider(new Tracker(m, Array(9).fill(0), 3), 'a');
optimizeBlock(tt, arch.c, { type: 'weight', weights: [.5, .5] }, [0, 1, 3, 4], arch, 'a');
check(tt);
function checkResult(res) {
    for (const s of [...res.front, ...res.byShape, res.best].filter(Boolean)) {
        const shape = res.shapes.find(x => x.id === s.shapeId);
        const t = new Tracker(buildModel(shape.coords, res.config.rule), s.grid, res.config.k);
        assert.equal(s.s, t.s);
        assert.equal(s.f, t.f);
        assert.deepEqual(s.sCrop, Array.from(t.sCrop));
        assert.deepEqual(s.fCrop, Array.from(t.fCrop));
        if (res.config.requireAll)
            assert(t.allUsed());
    }
    for (const a of res.front)
        for (const b of res.front)
            if (a !== b)
                assert(!(b.vec.every((x, i) => x >= a.vec[i]) && b.vec.some((x, i) => x > a.vec[i])));
}
for (const mode of ['S', 'F', 'sum', 'weighted', 'threshold', 'thresholdF', 'cropPareto', 'pareto', 'fairPareto']) {
    const res = await solve({ landMode: 'rect', rows: 3, cols: 3, k: 3, mode, targets: [0, 1, 2], requireAll: mode === 'cropPareto', balance: true, minF: 20, depth: 0, seed: 13 });
    checkResult(res);
    if (mode === 'F')
        assert.equal(res.best.f, 28); // Every crop must appear, unlike the old monoculture test.
    if (mode === 'threshold')
        assert(res.best.f >= 20);
    if (mode === 'thresholdF')
        assert(res.best.s >= res.config.minS);
}
let phases = [];
const res = await solve({ ...c, samples: 60, candidates: 3, depth: 1 }, { update: m => {
        if (m.type === 'results')
            phases.push(m.phase);
    } });
checkResult(res);
assert(phases.includes('quickDone') && phases.includes('deep') && phases.includes('done'));
console.log('All geometry, independent scoring, incremental update, objective, archive and progressive solver tests passed.');

// Fairness must not allow opposite imbalances to cancel one another.
const canceling = { s: 12, f: 12, sCrop: [12, 0], fCrop: [0, 12], count: [1, 1] };
assert.equal(variance([12, 12]), 0);
assert.equal(fairnessVariance(canceling), 72);
const fairConfig = normalizeConfig({ mode: 'fairPareto', k: 3 });
const balanced = { s: 12, f: 6, sCrop: [4, 4, 4], fCrop: [2, 2, 2] };
assert.deepEqual(objectiveVector(balanced, fairConfig), [12, 6, -0]);
const searchVector = searchObjectives(balanced, m, 3);
objectiveVector(balanced, fairConfig).forEach((value, dimension) => {
    assert.equal(searchLimit(value, dimension, m, 3), searchVector[dimension]);
});

// A known corner in the upper-right direction should be the recommendation;
// a straight front should not generate a spurious knee.
const sampleKnee = [{ s: 0, f: 100, fairness: 1 }, { s: 70, f: 70, fairness: 5 }, { s: 100, f: 0, fairness: 1 }];
assert.deepEqual(findKnee(sampleKnee).solution, sampleKnee[1]);
assert.equal(findKnee([{s: 0, f: 100}, {s: 50, f: 50}, {s: 100, f: 0}]), null);

// Verify 3D archive against exhaustive enumeration of the small 2x3 problem.
// The test intentionally includes score-dominated but fairer layouts.
const tinyModel = buildModel(rectangle(2, 3));
const exactArchive = new Archive(fairConfig, 10000);
const allVectors = new Map();
for (let encoded = 0; encoded < 3 ** tinyModel.n; encoded++) {
    let remaining = encoded;
    const grid = Array.from({length: tinyModel.n}, () => {
        const crop = remaining % 3;
        remaining = Math.floor(remaining / 3);
        return crop;
    });
    const tracker = new Tracker(tinyModel, grid, 3);
    if (!tracker.allUsed()) {
        continue;
    }
    const vector = objectiveVector(tracker, fairConfig);
    allVectors.set(vector.join(','), vector);
    exactArchive.consider(tracker, 'tiny');
}
const vectors = [...allVectors.values()];
const exactFront = vectors.filter(a => !vectors.some(b => dominates(b, a)));
const actualFront = exactArchive.result();
assert.deepEqual(new Set(actualFront.front.map(p => p.vec.join(','))), new Set(exactFront.map(v => v.join(','))));
for (const point of actualFront.envelope) {
    assert(!vectors.some(v => v[0] >= point.s && v[1] >= point.f && (v[0] > point.s || v[1] > point.f)));
    assert(!vectors.some(v => v[0] === point.s && v[1] === point.f && -v[2] < point.fairness - 1e-9));
}
assert(actualFront.front.some(point => actualFront.envelope.some(p => p.s >= point.s && p.f >= point.f && (p.s > point.s || p.f > point.f))));

// The user's screenshot settings: verify progressive output, exact rescoring,
// a valid envelope knee, and separate V metadata in the exported snapshots.
const fairRun = await solve({landMode: 'auto', tiles: 50, k: 7, mode: 'fairPareto',
    samples: 150, candidates: 5, depth: 1, seed: 12345, requireAll: true});
checkResult(fairRun);
assert(fairRun.knee);
assert(fairRun.envelope.some(point => point === fairRun.knee.solution));
for (const point of [...fairRun.front, ...fairRun.envelope]) {
    assert.equal(point.fairness, fairnessVariance(point));
    assert.equal(point.vec[2], -point.fairness);
    assert(point.count.every(count => count > 0));
}
console.log('Fairness, exact small-instance 3D archive, 2D envelope, knee and 50-tile regression tests passed.');

// Stage 1: quick exploration reserves the full shape list for continuation.
// Stage 2: filter the archive by a hard variance cap and continue from seeds.
const { previewFairness } = await import('../js/pareto.js');
const explorationConfig = { landMode: 'auto', tiles: 50, k: 7, mode: 'fairPareto',
    samples: 150, candidates: 5, depth: 0, reserveDepth: true, seed: 12345, requireAll: true };
const quickPhases = [];
const quick = await solve(explorationConfig, { update: message => {
    if (message.type === 'results')
        quickPhases.push(message.phase);
} });
assert(!quickPhases.includes('deep'));
assert(quick.shapes.length <= 10 && quick.shapes.length > 5);
const quickPool = [...quick.front, ...quick.envelope, ...quick.byShape, quick.best];
const cap = 12;
const preview = previewFairness(quickPool, cap);
assert(preview.best);
assert(preview.front.every(point => fairnessVariance(point) <= cap + 1e-9));
for (const point of preview.envelope) {
    assert(!preview.front.some(other => dominates([other.s, other.f], [point.s, point.f])));
}
const deepPhases = [];
const deep = await solve({ ...explorationConfig, mode: 'pareto', maxV: cap, depth: 2 }, {
    resume: { shapes: quick.shapes, seeds: quickPool, sampled: 150 },
    update: message => {
        if (message.type !== 'results')
            return;
        deepPhases.push(message.phase);
        for (const point of [...message.front, ...message.envelope, ...message.byShape, message.best].filter(Boolean)) {
            assert(fairnessVariance(point) <= cap + 1e-9, 'No infeasible point may be published');
            assert(point.feasible);
        }
    }
});
assert(deepPhases.includes('deep') && deepPhases.includes('done') && !deepPhases.includes('quick'));
assert.deepEqual(deep.shapes.map(shape => shape.id), quick.shapes.map(shape => shape.id));
checkResult(deep);
assert.deepEqual(new Set(deep.front.map(point => `${point.s},${point.f}`)),
    new Set(deep.envelope.map(point => `${point.s},${point.f}`)));
for (const old of preview.envelope) {
    assert(deep.envelope.some(point => point.s >= old.s && point.f >= old.f), 'Deep pass cannot discard a feasible quick frontier point without improvement');
}
// Test empty and very strict caps, and compare with brute force on a tiny grid.
assert.equal(previewFairness([canceling], 0).best, null);
const tinyBounded = new Archive(normalizeConfig({ mode: 'pareto', k: 3, maxV: 2 }), 1);
const tinyVectors = [];
for (let encoded = 0; encoded < 3 ** tinyModel.n; encoded++) {
    let remaining = encoded;
    const grid = Array.from({ length: tinyModel.n }, () => {
        const crop = remaining % 3;
        remaining = Math.floor(remaining / 3);
        return crop;
    });
    const tracker = new Tracker(tinyModel, grid, 3);
    tinyBounded.consider(tracker, 'tiny');
    if (tracker.allUsed() && fairnessVariance(tracker) <= 2 + 1e-9)
        tinyVectors.push([tracker.s, tracker.f]);
}
const tinyExpected = tinyVectors.filter(a => !tinyVectors.some(b => dominates(b, a)));
assert.deepEqual(new Set(tinyBounded.result().front.map(point => point.vec.join(','))), new Set(tinyExpected.map(vec => vec.join(','))));
console.log(`V <= ${cap}: quick preview ${preview.envelope.length} solutions, deep ${deep.envelope.length} solutions.`);
console.log('Hard-cap 2D archive, preview filtering, exhaustive small instance and resumed deep search tests passed.');

// V3.3: the final objective and both constraints must be independently adjustable.
const { explorationKey, previewObjectives } = await import('../js/preview.js');
const { feasible } = await import('../js/solver.js');
const { inferRepositoryUrl } = await import('../js/config.js');
assert.equal(inferRepositoryUrl({hostname: 'alice.github.io', pathname: '/farm/index.html'}), 'https://github.com/alice/farm');
assert.equal(inferRepositoryUrl({hostname: 'alice.github.io', pathname: '/'}), 'https://github.com/alice/alice.github.io');
assert.equal(inferRepositoryUrl({hostname: 'localhost', pathname: '/'}), '');
const fixed = normalizeConfig({ mode: 'pareto', rule: 'throughSelf', requireAll: false });
assert.equal(fixed.rule, 'neighbor3x3');
assert.equal(fixed.requireAll, true);
assert.throws(() => normalizeConfig({landMode: 'rect', rows: 1, cols: 2, k: 3}), /農田格數/);
const tinyLayouts = [];
for (let encoded = 0; encoded < 3 ** tinyModel.n; encoded++) {
    let remaining = encoded;
    const grid = Array.from({length: tinyModel.n}, () => {
        const color = remaining % 3;
        remaining = Math.floor(remaining / 3);
        return color;
    });
    const tracker = new Tracker(tinyModel, grid, 3);
    const snapshot = tracker.snapshot();
    snapshot.shapeId = 'tiny';
    snapshot.fairness = fairnessVariance(snapshot);
    tinyLayouts.push(snapshot);
}
for (const mode of ['pareto', 'threshold', 'thresholdF']) {
    const c = normalizeConfig({...fixed, mode, minF: 4, minS: 2, maxV: 4, balance: true, balanceMetric: 'separate'});
    assert.equal(explorationKey(c), explorationKey(fixed));
    const exact = tinyLayouts.filter(point => point.count.every(n => n > 0) && point.fairness <= 4 + 1e-9 &&
        (mode !== 'threshold' || point.f >= 4) && (mode !== 'thresholdF' || point.s >= 2));
    const archive = new Archive(c);
    for (const point of tinyLayouts) {
        archive.consider(point, 'tiny');
    }
    const expected = exact.sort((a,b) => -compare(a,b,c));
    const preview = previewObjectives(tinyLayouts,c);
    assert.equal(preview.front.length, expected.length);
    assert(preview.front.every(point => feasible(point,c)));
    assert.equal(!!preview.best, !!expected.length);
    if (expected.length) {
        assert.equal(scalar(preview.best,c), scalar(expected[0],c));
        assert.equal(compare(archive.best, expected[0], c), 0);
    }
    const expectedEnvelope = exact.filter(a => !exact.some(b => dominates([b.s,b.f], [a.s,a.f])));
    assert.deepEqual(new Set(archive.result().envelope.map(p=>`${p.s},${p.f}`)),
        new Set(expectedEnvelope.map(p=>`${p.s},${p.f}`)));
}
for (const mode of ['threshold', 'thresholdF']) {
    const constrainedConfig = {...explorationConfig, mode, minF: 70, minS: 130, maxV: 12,
        balance: true, balanceMetric: 'separate', depth: 1};
    const normalized = normalizeConfig(constrainedConfig);
    const before = previewObjectives(quickPool, normalized);
    const after = await solve(constrainedConfig, {
        resume: {shapes: quick.shapes, seeds: quickPool, sampled: 150},
        update: message => {
            if (message.type === 'results') {
                for (const point of [...message.front, ...message.envelope, ...message.byShape, message.best].filter(Boolean)) {
                    assert(feasible(point, normalized));
                    assert(point.feasible);
                }
            }
        }
    });
    assert(after.best);
    assert(!before.best || compare(after.best,before.best,normalized)>=0);
    assert(after.envelope.some(p => p.s === after.best.s && p.f === after.best.f));
    console.log(`${mode}: S ${after.best.s}, F ${after.best.f}, V ${after.best.fairness.toFixed(2)}`);
}
const impossible = normalizeConfig({...fixed, mode: 'thresholdF', minS: 2000, maxV: 0});
assert.equal(previewObjectives(tinyLayouts, impossible).best, null);

// Support up to 17 crop types while enforcing the tile >= k constraint.
assert.equal(normalizeConfig({ k: 17, tiles: 50 }).k, 17);
assert.equal(normalizeConfig({ k: 99, tiles: 50 }).k, 17);
assert.throws(() => normalizeConfig({ k: 17, tiles: 16 }), /農田格數/);
const seventeenRes = await solve({ landMode: 'rect', rows: 6, cols: 6, k: 17, mode: 'pareto', depth: 1, seed: 12345 });
checkResult(seventeenRes);
assert(seventeenRes.best && seventeenRes.best.count.length === 17 && seventeenRes.best.count.every(n => n > 0));
console.log('V3.3 forced crop usage, both constrained modes, shared hard V cap, objective-independent preview, 17-crop support and repo URL tests passed.');
