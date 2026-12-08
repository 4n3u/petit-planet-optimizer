// Scheduling is independent of the SA step counter. Each epoch visits every
// candidate shape once in randomized order, so objective and shape periods
// cannot accidentally lock together.
export class ShapeSchedule {
    constructor(shapes, random) {
        this.shapes = shapes;
        this.random = random;
        this.queue = [];
    }

    next() {
        if (!this.queue.length) {
            this.queue = this.shapes.slice();
            for (let i = this.queue.length - 1; i > 0; i--) {
                const j = Math.floor(this.random() * (i + 1));
                [this.queue[i], this.queue[j]] = [this.queue[j], this.queue[i]];
            }
        }
        return this.queue.pop();
    }
}

// Prefer gaps that have room for a strictly intermediate integer score pair.
// F is always even. The priority is normalized gap length, reduced when
// repeated attempts have failed. Endpoint and random-weight searches remain
// necessary: the true frontier can extend beyond the sampled one.
export class GapScheduler {
    constructor(random) {
        this.random = random;
        this.attempts = new Map();
        this.turn = 0;
    }

    choose(points, shapeId) {
        this.turn++;
        const random = this.random;
        if (points.length < 2 || this.turn % 7 === 0) {
            const w = this.turn % 14 === 0 ? 0 : this.turn % 7 === 0 ? 1 : random();
            return { type: 'weight', weights: [w, 1 - w] };
        }
        if (this.turn % 5 === 0) {
            const w = random();
            return { type: 'weight', weights: [w, 1 - w] };
        }
        const first = points[0], last = points[points.length - 1];
        const rangeS = Math.max(1, last.s - first.s);
        const rangeF = Math.max(2, first.f - last.f);
        const gaps = [];
        for (let i = 1; i < points.length; i++) {
            const left = points[i - 1], right = points[i];
            const ds = right.s - left.s, df = left.f - right.f;
            // No strictly interior integer pair if either axis has only one
            // discrete step. Remaining weight passes can still improve ends.
            if (ds < 2 || df < 4) {
                continue;
            }
            const key = `${left.s}:${left.f}/${right.s}:${right.f}`;
            const attempted = this.attempts.get(key) || 0;
            const nearby = left.shapeId === shapeId || right.shapeId === shapeId;
            const priority = Math.hypot(ds / rangeS, df / rangeF) *
                (nearby ? 1.35 : 1) / (1 + attempted * .65);
            gaps.push({ left, right, key, priority });
        }
        if (!gaps.length) {
            const w = random();
            return { type: 'weight', weights: [w, 1 - w] };
        }
        gaps.sort((a, b) => b.priority - a.priority);
        // Mix best-priority and randomized top choices to avoid repeatedly
        // assigning all shapes to the same gap before a cycle finishes.
        const gap = random() < .65 ? gaps[0] : gaps[Math.floor(random() * Math.min(5, gaps.length))];
        const { left, right, key } = gap;
        this.attempts.set(key, (this.attempts.get(key) || 0) + 1);
        if (this.attempts.size > 4096) {
            const active = new Set(gaps.map(item => item.key));
            for (const old of this.attempts.keys()) {
                if (!active.has(old)) {
                    this.attempts.delete(old);
                }
            }
        }
        const main = random() < .5 ? 0 : 1;
        const targetS = Math.max(left.s + 1, Math.min(right.s - 1, Math.round((left.s + right.s) / 2)));
        const targetF = Math.max(right.f + 2, Math.min(left.f - 2, 2 * Math.round((left.f + right.f) / 4)));
        return {
            type: 'epsilon', main,
            limits: main === 0 ? [[1, targetF], [0, left.s + 1]] : [[0, targetS], [1, right.f + 2]],
            penalty: 4,
            targetS, targetF, gapKey: key
        };
    }
}

// A small, bounded set of working trajectories per shape. Scores are binned
// so slightly shifted targets can reuse a useful unfinished configuration.
export function goalBucket(goal, model) {
    if (goal.gapKey) {
        const bin = Math.min(9, Math.floor(10 * goal.targetS / Math.max(1, model.capS)));
        return `gap:${goal.main}:${bin}`;
    }
    if (goal.type === 'weight') {
        return `weight:${Math.min(9, Math.floor(goal.weights[0] * 10))}`;
    }
    return 'main';
}

export function chooseStartingPoint(points, goal, model, random) {
    if (!points.length) {
        return null;
    }
    if (goal.gapKey) {
        let best = null, distance = Infinity;
        for (const point of points) {
            const d = Math.abs(point.s - goal.targetS) / Math.max(1, model.capS) +
                Math.abs(point.f - goal.targetF) / Math.max(1, model.capF);
            if (d < distance) {
                best = point;
                distance = d;
            }
        }
        return best;
    }
    if (goal.type === 'weight' && goal.weights.length === 2 && random() < .7) {
        const [wS, wF] = goal.weights;
        let best = points[0];
        for (const point of points) {
            if (wS * point.s + wF * point.f > wS * best.s + wF * best.f) {
                best = point;
            }
        }
        return best;
    }
    return points[Math.floor(random() * points.length)];
}
