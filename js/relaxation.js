// The search may temporarily violate the requested fairness constraint.
// All relaxation amplitudes below are measured in standard-deviation units
// (sqrt(V)); the result archive always uses the original variance bound.
const STAGES = [
    { name: 'explore', slack: 1, penalty: 2, temperature: 3.4 },
    { name: 'bridge', slack: 0.55, penalty: 4, temperature: 2.4 },
    { name: 'tighten', slack: 0.20, penalty: 8, temperature: 1.7 },
    { name: 'repair', slack: 0, penalty: 24, temperature: 1.2 }
];

export class RelaxationState {
    constructor() {
        this.stage = 0;
        this.cycle = 0;
        this.stagnantCycles = 0;
        this.improved = false;
        this.grid = null;
        this.goal = null;
    }

    settings(model, config) {
        const stage = STAGES[this.stage];
        // Scale the initial slack with the characteristic score per crop.
        // Repeated unsuccessful cycles increase the exploration amplitude.
        const scale = Math.hypot(model.capS, model.capF) / config.k;
        const base = Math.max(1.5, Math.min(4, 0.045 * scale));
        const amplitude = Math.min(Math.max(6, base * 3), base * (1 + 0.55 * this.stagnantCycles));
        return {
            name: stage.name,
            fairSlack: stage.slack * amplitude,
            fairPenalty: stage.penalty,
            temperature: stage.temperature
        };
    }

    advance(grid, improved) {
        // Copy even an infeasible layout: the next stage must be able to
        // continue its trajectory rather than restart from a feasible seed.
        this.grid = Array.from(grid);
        this.improved ||= improved;
        this.stage++;
        if (this.stage === STAGES.length) {
            this.stage = 0;
            this.cycle++;
            this.stagnantCycles = this.improved ? 0 : Math.min(8, this.stagnantCycles + 1);
            this.improved = false;
            this.goal = null;
        }
    }
}
