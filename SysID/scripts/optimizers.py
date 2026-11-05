import numpy as np
from scipy.optimize import OptimizeResult, least_squares
from cma import CMAEvolutionStrategy
from skopt import gp_minimize

class _EvaluationLimit(Exception):
    pass

def optimize(residual, initial, bounds, options, *, evaluate_batch=None):
    """Bounds limit each parameter. Optional CEM evaluate_batch preserves candidate order."""
    method = options.get("optimizer", "least_squares")
    budget = options.get("max_evaluations", 100)
    initial = np.asarray(initial, dtype=float)
    lower, upper = np.asarray(bounds, dtype=float)
    evaluated = {}
    settings = options.get(method, {})
    result = None
    if evaluate_batch is not None and method != "cem":
        raise ValueError("Batch evaluation currently supports CEM only.")

    def remember(key, errors):
        errors = np.asarray(errors, dtype=float).ravel()
        if errors.size == 0 or not np.isfinite(errors).all():
            raise ValueError("The objective must return finite, nonempty residuals.")
        evaluated[key] = errors.copy()

    def evaluate(values):
        values = np.asarray(values, dtype=float)
        key = tuple(values)
        if key not in evaluated:
            if (options.get("strict_budget", False) or method == "cma_es") and len(evaluated) >= budget:
                raise _EvaluationLimit
            errors = residual(values) if evaluate_batch is None else list(evaluate_batch([values]))[0]
            remember(key, errors)
        return evaluated[key]

    def cost(values):
        errors = evaluate(values)
        return 0.5 * float(errors @ errors)

    evaluate(initial)
    success = False
    message = "Parameter evaluation budget reached."

    if method == "least_squares":
        # move initial guesses slightly away from the bounds to avoid singular Jacobians
        start = np.where(initial == lower, lower + 1e-4 * (upper - lower), initial)
        start = np.where(initial == upper, upper - 1e-4 * (upper - lower), start)
        # central difference, trf algorithm defaults
        try:
            result = least_squares(evaluate, start, bounds=(lower, upper), jac="3-point",
                                   diff_step=settings.get("diff_step"), max_nfev=budget)
        except _EvaluationLimit:
            pass  # Return the best evaluated point, including Jacobian probes.

    elif method == "cem":
        population_size = settings.get("population_size", 64)
        elite_fraction = settings.get("elite_fraction", .25)
        if population_size < 4 or not 0 < elite_fraction <= .5:
            raise ValueError("CEM needs population_size >= 4 and 0 < elite_fraction <= 0.5.")
        elite_count = max(2, int(np.ceil(population_size * elite_fraction)))

        rng = np.random.default_rng(options.get("seed", 0))
        width = upper - lower   # to normalize the search space to [0, 1]
        # A 1D covariance is [[variance]]; multiple parameters also learn correlations.
        if "initial_std" in settings:
            # Optional warm start: std is a fraction of each parameter's bounds width.
            std = float(settings["initial_std"])
            if not np.isfinite(std) or std <= 0:
                raise ValueError("CEM initial_std must be positive and finite.")
            mean = np.clip((initial - lower) / width, 0, 1)
            covariance = std ** 2 * np.eye(initial.size)
            # Some parameters (e.g. friction) have only bounds, while state
            # corrections have an observation-derived local starting point.
            for index in settings.get("global_indices", []):
                mean[index] = .5
                covariance[index, index] = .25
        else:
            mean = np.full(initial.size, 0.5)
            covariance = 0.25 * np.eye(initial.size)
        # Keep variance positive even when elites coincide or are collinear.
        regularization = 1e-12 * np.eye(initial.size)

        # distribution starts at the middle of bounds with a standard deviation that covers the entire range
        while len(evaluated) < budget:
            best = min(evaluated, key=cost) # get the best evaluated parameter vector based on the cost function
            count = min(population_size - 1, budget - len(evaluated)) # number of new samples to generate

            samples = np.clip(rng.multivariate_normal(mean, covariance, size=count), 0, 1)

            # combine the best evaluated parameter vector with the new samples to form the candidate set, and clip them to the bounds
            candidates = np.clip(np.vstack((best, lower + samples * width)), lower, upper)
            if evaluate_batch is not None:
                # Deduplicate before dispatch; insert results in serial candidate order.
                missing = list(dict.fromkeys(tuple(candidate) for candidate in candidates if tuple(candidate) not in evaluated))
                if missing:
                    if len(evaluated) + len(missing) > budget:
                        raise _EvaluationLimit
                    errors = list(evaluate_batch([np.array(key) for key in missing]))
                    if len(errors) != len(missing):
                        raise ValueError("Batch evaluator returned the wrong number of residuals.")
                    for key, error in zip(missing, errors):
                        remember(key, error)
            costs = [cost(candidate) for candidate in candidates]
            elite = candidates[np.argsort(costs, kind="stable")[:elite_count]] # select the top "elite_count" candidates based on their costs
            elite = (elite - lower) / width # normalize
            mean = elite.mean(axis=0)
            centered = elite - mean
            covariance = centered.T @ centered / len(elite) + regularization

            if np.max(np.sqrt(np.diag(covariance))) <= 1e-3:
                success = True
                message = "CEM search spread below 0.1% of parameter ranges."
                break

    elif method == "bo":
        if budget > 1:
            gp_minimize(
                cost, list(zip(lower, upper)),
                x0=[initial.tolist()], y0=[cost(initial)],
                n_calls=budget - 1, n_initial_points=min(settings.get("n_initial_points", 10), budget - 1),
                acq_func=settings.get("acq_func", "EI"),
                  noise=1e-10,
                random_state=options.get("seed", 0),
            )

    elif method == "cma_es":
        width = upper - lower
        rng = np.random.default_rng(options.get("seed", 0))
        cma_options = {
            "bounds": [0., 1.], "verbose": -9,
            "seed": np.nan, "randn": lambda *shape: rng.standard_normal(shape),
        }
        if "population_size" in settings:
            cma_options["popsize"] = settings["population_size"]
        if initial.size == 1:
            # Avoid pycma's 1D bounded std-limit initialization bug; bounds still apply.
            cma_options["maxstd"] = np.inf
        search = CMAEvolutionStrategy((initial - lower) / width, settings.get("sigma0", .3), cma_options)
        try:
            while not search.stop():
                candidates = search.ask()
                costs = [cost(lower + np.asarray(candidate) * width) for candidate in candidates]
                search.tell(candidates, costs)
            success = True
            message = f"CMA-ES stopped: {dict(search.stop())}"
        except _EvaluationLimit:
            pass

    else:
        raise ValueError("Choose least_squares, cem, bo or cma_es.")

    if method != "least_squares" or result is None:
        best = min(evaluated, key=cost)
        result = OptimizeResult(
            x=np.array(best), fun=evaluated[best], cost=cost(best),
            success=success, message=message,
        )

    result.method = method
    result.nfev = len(evaluated)  # includes finite-difference probes
    result.history_x = np.array(list(evaluated))
    result.history_cost = np.array([cost(values) for values in evaluated])
    return result
