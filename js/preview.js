import { compare, feasible } from './solver.js';
import { previewFairness } from './pareto.js';

// Geometry changes invalidate the exploration pool. Objective and constraint
// changes do not: every saved layout can be re-evaluated for any final mode.
export function explorationKey(config) {
    const { landMode, rows, cols, tiles, k, samples, candidates, seed } = config;
    return JSON.stringify({ landMode, rows: landMode === 'rect' ? rows : null,
        cols: landMode === 'rect' ? cols : null, tiles: landMode === 'auto' ? tiles : null,
        k, samples, candidates, seed });
}

export function previewObjectives(points, config) {
    const eligible = points.filter(point => feasible(point, config));
    const preview = previewFairness(eligible, config.maxV ?? Infinity);
    const ranked = [...eligible].sort((a, b) => -compare(a, b, config));
    const byShape = new Map();
    for (const point of ranked) {
        if (!byShape.has(point.shapeId)) {
            byShape.set(point.shapeId, point);
        }
    }
    return { ...preview, best: ranked[0] || null, byShape: [...byShape.values()] };
}
