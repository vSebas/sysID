import numpy as np
from scipy.optimize import OptimizeResult, least_squares


def optimize(residual, initial, bounds, options, x_scale=1.0):
    method = options.get("optimizer", "least_squares")
    budget = options.get("max_evaluations", 100)
    initial = np.asarray(initial, dtype=float)
    lower, upper = np.asarray(bounds, dtype=float)
    evaluated = {}

    def evaluate(values):
        key = tuple(values)
        if key not in evaluated:
            errors = np.asarray(residual(values), dtype=float).ravel()
            if errors.size == 0 or not np.isfinite(errors).all():
                raise ValueError("The objective must return finite, nonempty residuals.")
            evaluated[key] = errors.copy()
        return evaluated[key]

    def cost(values):
        errors = evaluate(values)
        return float(errors @ errors)

    evaluate(initial)
    success = False
    message = "Parameter evaluation budget reached."

    if method == "least_squares":
        # Move exact-bound starts slightly inward; retain the original as a candidate.
        start = np.where(initial == lower, lower + 1e-4 * (upper - lower), initial)
        start = np.where(initial == upper, upper - 1e-4 * (upper - lower), start)
        result = least_squares(
            evaluate, start, bounds=(lower, upper),
            jac="3-point", x_scale=x_scale,
            max_nfev=budget,
        )
    else:
        cem = options.get("cem", {})
        population_size = cem.get("population_size", 16)
        elite_count = cem.get("elite_count", 4)
        rng = np.random.default_rng(options.get("seed", 0))
        width = upper - lower
        # CEM searches normalized [0, 1] coordinates, initially covering the full bounds.
        mean = np.full(initial.size, 0.5)
        std = np.full(initial.size, 0.5)
        while len(evaluated) < budget:
            best = min(evaluated, key=cost)
            count = min(population_size - 1, budget - len(evaluated))
            samples = np.clip(rng.normal(mean, std, (count, initial.size)), 0, 1)
            candidates = np.clip(np.vstack((best, lower + samples * width)), lower, upper)
            costs = [cost(candidate) for candidate in candidates]
            elite = candidates[np.argsort(costs, kind="stable")[:elite_count]]
            elite = (elite - lower) / width
            # Smooth updates to prevent immediate collapse.
            mean = 0.3 * mean + 0.7 * elite.mean(axis=0)
            std = np.maximum(1e-6, 0.3 * std + 0.7 * elite.std(axis=0))
            if np.max(std) <= 1e-3:
                success = True
                message = "CEM search spread below 0.1% of parameter ranges."
                break

        best = min(evaluated, key=cost)
        result = OptimizeResult(
            x=np.array(best), fun=evaluated[best], cost=0.5 * cost(best),
            success=success, message=message,
        )

    # Preserve SciPy's accepted solution and its matching termination diagnostics.
    result.method = method
    result.nfev = len(evaluated)  # includes finite-difference probes
    result.history_x = np.array(list(evaluated))
    result.history_cost = np.array([0.5 * cost(values) for values in evaluated])
    return result
