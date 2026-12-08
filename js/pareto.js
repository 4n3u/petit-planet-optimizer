// Penalize inequality in the two trigger types separately. Unlike Var(S_i+F_i),
// a surplus of one type cannot cancel a deficit in the other type.
export function fairnessVariance(solution) {
    const numerator = solution.fairnessNumerator;
    if (typeof numerator === 'number') {
        return numerator / (solution.k * solution.k);
    }
    // Plain snapshots may be received from an older build. Recompute their
    // variance from the crop totals rather than relying on cached metadata.
    const k = solution.sCrop.length;
    if (!k) {
        return 0;
    }
    let sumS = 0, sumF = 0, squares = 0;
    for (let i = 0; i < k; i++) {
        const s = solution.sCrop[i], f = solution.fCrop[i];
        sumS += s;
        sumF += f;
        squares += s * s + f * f;
    }
    return Math.max(0, (k * squares - sumS * sumS - sumF * sumF) / (k * k));
}
export function dominates(left, right, epsilon = 1e-9) {
    let strictlyBetter = false;
    for (let index = 0; index < left.length; index++) {
        if (left[index] < right[index] - epsilon)
            return false;
        if (left[index] > right[index] + epsilon)
            strictlyBetter = true;
    }
    return strictlyBetter;
}
// This separate archive preserves the S/F envelope even if the 3D archive is
// downsampled. For equal S/F, keep the solution with the lowest fairness V.
export class ScoreEnvelope {
    constructor() {
        // Increasing S, strictly decreasing F. Keep the array sorted on insert.
        this.points = [];
        this.revision = 0;
    }
    lowerS(s) {
        let low = 0, high = this.points.length;
        while (low < high) {
            const mid = (low + high) >>> 1;
            if (this.points[mid].s < s) {
                low = mid + 1;
            }
            else {
                high = mid;
            }
        }
        return low;
    }
    lowerF(f) {
        let low = 0, high = this.points.length;
        while (low < high) {
            const mid = (low + high) >>> 1;
            if (this.points[mid].f > f) {
                low = mid + 1;
            }
            else {
                high = mid;
            }
        }
        return low;
    }
    candidateIndex(solution) {
        const index = this.lowerS(solution.s);
        const other = this.points[index];
        if (other && other.f >= solution.f) {
            if (other.s === solution.s && other.f === solution.f &&
                fairnessVariance(solution) < other.fairness - 1e-9) {
                return index;
            }
            return -2;
        }
        return -1;
    }
    add(snapshot, index) {
        if (index < -1) {
            return;
        }
        if (index >= 0) {
            this.points[index] = snapshot;
        }
        else {
            // Dominated points are a single contiguous range. Binary search
            // for its bounds; insertion/deletion still costs O(A) array moves.
            const end = this.lowerS(snapshot.s);
            const right = end + Number(this.points[end]?.s === snapshot.s);
            const left = Math.min(right, this.lowerF(snapshot.f));
            this.points.splice(left, right - left, snapshot);
        }
        this.revision++;
    }
    sorted() {
        return this.points.slice();
    }
}
// Estimate a global knee using the largest outward distance from the chord
// between both ends of the nondominated envelope, with axes normalized to [0,1].
// This avoids mistaking a gap between sampled points or the 3D projection for
// a knee. The threshold is heuristic, not a statistical confidence measure.
export function findKnee(points, minDistance = 0.025) {
    if (points.length < 3)
        return null;
    const sorted = [...points].sort((a, b) => a.s - b.s || b.f - a.f);
    const left = sorted[0];
    const right = sorted[sorted.length - 1];
    const rangeS = right.s - left.s;
    const rangeF = left.f - right.f;
    if (rangeS <= 0 || rangeF <= 0)
        return null;
    let best = null;
    let distance = minDistance;
    for (const point of sorted.slice(1, -1)) {
        const x = (point.s - left.s) / rangeS;
        const y = (point.f - right.f) / rangeF;
        const outward = (x + y - 1) / Math.SQRT2;
        if (outward > distance + 1e-9 ||
            (best && Math.abs(outward - distance) <= 1e-9 && point.fairness < best.fairness)) {
            best = point;
            distance = outward;
        }
    }
    return best ? { solution: best, distance } : null;
}
// Fixed scale for a given plot and k, used only by search (never by dominance).
// The fairness reference corresponds to one squared mean-score per crop in
// each trigger type. A logarithm is used to make smaller V improvements visible
// to the annealer even when early layouts are very unbalanced.
export function searchObjectives(solution, model, k) {
    const scale = Math.max(1, model.capS, model.capF);
    const reference = Math.max(1, (model.capS ** 2 + model.capF ** 2) / (k * k));
    return [
        solution.s * scale / Math.max(1, model.capS),
        solution.f * scale / Math.max(1, model.capF),
        -scale * Math.log1p(10 * fairnessVariance(solution) / reference)
    ];
}
export function searchLimit(value, dimension, model, k) {
    const scale = Math.max(1, model.capS, model.capF);
    if (dimension === 0)
        return value * scale / Math.max(1, model.capS);
    if (dimension === 1)
        return value * scale / Math.max(1, model.capF);
    const reference = Math.max(1, (model.capS ** 2 + model.capF ** 2) / (k * k));
    return -scale * Math.log1p(10 * Math.max(0, -value) / reference);
}

// Preview a hard fairness cap using previously evaluated layouts only.
// Rebuild the S/F envelope after filtering, because an unconstrained winner
// may be infeasible while a score-dominated, fairer layout is still useful.
export function previewFairness(points, maxV) {
    const eligible = points.filter(point => fairnessVariance(point) <= maxV + 1e-9);
    const sorted = [...eligible].sort((a, b) => b.s - a.s || b.f - a.f ||
        fairnessVariance(a) - fairnessVariance(b));
    const envelope = [];
    let bestF = -Infinity;
    for (const point of sorted) {
        if (point.f > bestF) {
            envelope.push(point);
            bestF = point.f;
        }
    }
    envelope.reverse();
    const best = [...envelope].sort((a, b) => b.s + b.f - a.s - a.f ||
        fairnessVariance(a) - fairnessVariance(b))[0] || null;
    const byShape = new Map();
    for (const point of eligible) {
        const old = byShape.get(point.shapeId);
        if (!old || point.s + point.f > old.s + old.f ||
            (point.s + point.f === old.s + old.f && point.fairness < old.fairness)) {
            byShape.set(point.shapeId, point);
        }
    }
    return { front: eligible, envelope, knee: findKnee(envelope), best,
        byShape: [...byShape.values()].sort((a, b) => b.s + b.f - a.s - a.f) };
}
