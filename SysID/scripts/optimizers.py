import numpy as np
from scipy.optimize import OptimizeResult, least_squares, differential_evolution
from cma import CMAEvolutionStrategy
from skopt import gp_minimize

class _EvaluationLimit(Exception):
    pass

def _refine_cem(residual, initial, bounds, options, evaluate_batch):
    """CEM followed by local least squares, sharing one physical-evaluation budget. With evaluate_batch the finite-difference
    Jacobian probes of the least_squares refinement are evaluated as one ordered, deduplicated batch (same candidates and result as serial)."""
    method = options["optimizer"]
    budget = options.get("max_evaluations", 100)
    local_budget = options.get("refinement", {}).get("max_evaluations", 500)
    if type(local_budget) is not int or not 1 <= local_budget < budget:
        raise ValueError("refinement.max_evaluations must be between 1 and max_evaluations - 1.")
    lower, upper = np.asarray(bounds, dtype=float)
    width = upper - lower
    evaluated = {}
    limit = budget
    if budget-local_budget < options.get("cem", {}).get("population_size", 64):
        raise ValueError("The CEM stage must have at least one population of evaluations.")

    def store(key, errors):
        errors = np.asarray(errors, dtype=float).ravel()
        if not errors.size or not np.isfinite(errors).all():
            raise ValueError("The objective must return finite, nonempty residuals.")
        evaluated[key] = errors.copy()

    def evaluate(values):
        key = tuple(np.asarray(values, dtype=float))
        if key not in evaluated:
            if len(evaluated) >= limit:
                raise _EvaluationLimit
            store(key, residual(np.array(key)))
        return evaluated[key]

    def batch(candidates):
        errors = list(evaluate_batch(candidates))
        if len(errors) != len(candidates):
            raise ValueError("Batch evaluator returned the wrong number of residuals.")
        for values, error in zip(candidates, errors):
            store(tuple(np.asarray(values, dtype=float)), error)
        return errors

    def evaluate_many(points):
        """Ordered batch through the shared cache: deduplicate, dispatch only the first `limit - cached` new keys (the same
        candidates the serial loop would reach before its limit), cache them, then raise if any point was left unevaluated."""
        keys = [tuple(np.asarray(values, dtype=float)) for values in points]
        missing = list(dict.fromkeys(key for key in keys if key not in evaluated))
        dispatch = missing[:max(0, limit - len(evaluated))]
        if dispatch:
            batch([np.array(key) for key in dispatch])
        if len(missing) > len(dispatch):
            raise _EvaluationLimit

    global_options = dict(options, optimizer="cem", max_evaluations=budget-local_budget)
    global_result = optimize(evaluate, initial, bounds, global_options,
                             evaluate_batch=batch if evaluate_batch is not None else None)
    global_evaluations = len(evaluated)
    limit = global_evaluations + local_budget
    start = (global_result.x - lower) / width
    settings = options.get("dfols" if method == "cem_dfols" else "least_squares", {})
    message, success = "Local evaluation budget reached.", False

    def physical(values):
        return lower + np.asarray(values, dtype=float) * width

    def normalized(values):
        return evaluate(physical(values))

    try:
        if method == "cem_dfols":
            import dfols
            local = dfols.solve(normalized, start, bounds=(np.zeros(len(start)), np.ones(len(start))),
                maxfun=local_budget+1, rhobeg=settings.get("rhobeg", .05),
                rhoend=settings.get("rhoend", 1e-4), objfun_has_noise=False, do_logging=False)
            message, success = local.msg, local.flag == 0
        else:
            # Absolute probes in the unit box; one-sided differences near a bound.
            step = float(settings.get("absolute_step", .001))
            if not 0 < step < .5:
                raise ValueError("least_squares.absolute_step must be between 0 and 0.5.")
            def jacobian(values):
                probes = []
                for i in range(len(values)):
                    left, right = values.copy(), values.copy()
                    left[i] = values[i]-step if values[i] >= step else values[i]
                    right[i] = values[i]+step if values[i] <= 1-step else values[i]
                    probes.append((right, left))
                if evaluate_batch is not None:
                    # Probe order right_i, left_i matches the serial loop, so the budget cut-off selects the same candidates.
                    evaluate_many([physical(p) for pair in probes for p in pair])
                return np.column_stack([(normalized(right)-normalized(left))/(right[i]-left[i]) for i, (right, left) in enumerate(probes)])
            local = least_squares(normalized, start, bounds=(0., 1.), jac=jacobian,
                                  max_nfev=local_budget+1)
            message, success = local.message, local.success
    except _EvaluationLimit:
        pass

    # Retain the best observed point, so refinement cannot worsen the CEM incumbent.
    keys = list(evaluated)
    costs = np.array([.5 * float(error @ error) for error in evaluated.values()])
    best = keys[int(np.argmin(costs))]
    return OptimizeResult(x=np.array(best), fun=evaluated[best], cost=float(costs.min()),
        method=method, nfev=len(evaluated), history_x=np.array(keys), history_cost=costs,
        success=success, message=str(message),
        refinement=dict(method="dfols" if method == "cem_dfols" else "least_squares",
            cem_evaluations=global_evaluations, local_evaluations=len(evaluated)-global_evaluations,
            cem_cost=float(global_result.cost), final_cost=float(costs.min())),
        population_size=global_result.population_size)

def optimize(residual, initial, bounds, options, *, evaluate_batch=None, feasible=None):
    """Bounds limit each parameter. Optional population batches preserve candidate order. `feasible` (eki only): optional cheap boolean admissibility query of a
    physical candidate vector; it selects the constrained EKI variant of optimizer_extensions (feasibility-aware first ensemble, backtracked updates, explicit
    stall / failure reasons, report in result.constrained). None (default) leaves every method, including eki, exactly as before."""
    method = options.get("optimizer", "least_squares")
    if feasible is not None and method != "eki":
        raise ValueError("A feasibility callback is supported by the eki optimizer only.")
    if method in ("cem_dfols", "cem_least_squares"):
        return _refine_cem(residual, initial, bounds, options, evaluate_batch)
    budget = options.get("max_evaluations", 100)
    initial = np.asarray(initial, dtype=float)
    lower, upper = np.asarray(bounds, dtype=float)
    evaluated = {}
    settings = options.get(method, {})
    result = None
    population_size = None
    ensemble_trace = []
    constrained_report = {}
    evaluation_limit = budget
    if evaluate_batch is not None and method not in ("cem", "cma_es", "differential_evolution", "bads", "mads", "eki"):
        raise ValueError("Unsupported batch optimizer.")

    def remember(key, errors):
        errors = np.asarray(errors, dtype=float).ravel()
        if errors.size == 0 or not np.isfinite(errors).all():
            raise ValueError("The objective must return finite, nonempty residuals.")
        evaluated[key] = errors.copy()

    def evaluate(values):
        values = np.asarray(values, dtype=float)
        key = tuple(values)
        if key not in evaluated:
            if (options.get("strict_budget", False) or method in ("cma_es", "differential_evolution", "bads", "mads", "eki")) and len(evaluated) >= budget:
                raise _EvaluationLimit
            errors = residual(values) if evaluate_batch is None else list(evaluate_batch([values]))[0]
            remember(key, errors)
        return evaluated[key]

    def cost(values):
        errors = evaluate(values)
        return 0.5 * float(errors @ errors)

    def population_cost(candidates):
        # Ordered batches share the same cache and hard physical-evaluation cap.
        keys = [tuple(np.asarray(values, dtype=float)) for values in candidates]
        missing = list(dict.fromkeys(key for key in keys if key not in evaluated))
        remaining = evaluation_limit-len(evaluated)
        dispatch = missing[:remaining]
        if dispatch:
            errors = (list(evaluate_batch([np.array(key) for key in dispatch])) if evaluate_batch is not None
                      else [residual(np.array(key)) for key in dispatch])
            if len(errors) != len(dispatch):
                raise ValueError("Batch evaluator returned the wrong number of residuals.")
            for key,error in zip(dispatch,errors):
                remember(key,error)
        if len(missing) > remaining:
            raise _EvaluationLimit
        return [cost(key) for key in keys]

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
        start = (initial-lower)/width
        sigma = settings.get("sigma0", .3)
        if settings.get("global_indices"):
            # Match observation-local state spread with broad friction exploration.
            scales = np.ones(initial.size)
            for index in settings["global_indices"]:
                start[index] = .5
                scales[index] = .5/sigma
            cma_options.update(CMA_stds=scales.tolist(), maxstd=np.inf)
        search = CMAEvolutionStrategy(start, sigma, cma_options)
        population_size = search.popsize
        try:
            while not search.stop():
                candidates = search.ask()
                costs = population_cost([lower + np.asarray(candidate) * width for candidate in candidates])
                search.tell(candidates, costs)
            success = True
            message = f"CMA-ES stopped: {dict(search.stop())}"
        except _EvaluationLimit:
            pass

    elif method == "differential_evolution":
        rng = np.random.default_rng(options.get("seed",0))
        population_size = settings.get("population_size",max(5,10*initial.size))
        if type(population_size) is not int or population_size < 5:
            raise ValueError("Differential evolution needs population_size >= 5.")
        phase_budget=settings.get("restart_evaluations",budget)
        if type(phase_budget) is not int or phase_budget<population_size:
            raise ValueError("DE restart_evaluations must fit one population")
        while len(evaluated)<budget:
            center=np.array(min(evaluated,key=cost))
            evaluation_limit=min(budget,len(evaluated)+phase_budget)
            if "initial_std" in settings:
                unit = np.clip(rng.normal((center-lower)/(upper-lower),
                               settings["initial_std"],size=(population_size,initial.size)),0,1)
                for index in settings.get("global_indices",[]):
                    unit[:,index] = rng.uniform(0,1,population_size)
            else:
                unit = rng.uniform(0,1,(population_size,initial.size))
            population = lower+unit*(upper-lower)
            def map_cost(function,candidates):
                return population_cost(list(candidates))
            try:
                search = differential_evolution(cost,list(zip(lower,upper)),
                    init=population,x0=center,rng=rng,polish=False,updating="deferred",workers=map_cost,
                    strategy=settings.get("strategy","best1bin"),
                    mutation=settings.get("mutation",(.5,1.)),recombination=settings.get("recombination",.7),
                    maxiter=int(np.ceil(phase_budget/population_size)))
                success,message = search.success,search.message
            except _EvaluationLimit:
                pass
            if phase_budget==budget:break

    elif method in ("bads","mads","eki"):
        from optimizer_extensions import search
        if method=="eki":population_size=settings.get("ensemble_size",32)
        try:
            success,message=search(method,initial,lower,upper,options,cost,evaluate,population_cost,_EvaluationLimit,trace=ensemble_trace,feasible=feasible,report=constrained_report)
        except _EvaluationLimit:
            pass

    else:
        raise ValueError("Choose a supported optimizer: least_squares, cem, bo, cma_es, differential_evolution, bads, mads or eki.")

    if method != "least_squares" or result is None:
        best = min(evaluated, key=cost)
        result = OptimizeResult(
            x=np.array(best), fun=evaluated[best], cost=cost(best),
            success=success, message=message,
        )

    if population_size is not None:
        result.population_size = int(population_size)
    if ensemble_trace:
        result.ensemble_trace = ensemble_trace
    if constrained_report:
        result.constrained = constrained_report
    result.method = method
    result.nfev = len(evaluated)  # includes finite-difference probes
    result.history_x = np.array(list(evaluated))
    result.history_cost = np.array([cost(values) for values in evaluated])
    return result
