"""The two bounded optimizers of the friction fits, sharing one objective and one evaluation budget: CEM (cross-entropy method) and EKI
(deterministic ensemble Kalman inversion). `residual` returns the whitened residual vector of a parameter vector; the cost is half its squared
norm. Every evaluated point is cached, and the result is the best evaluated point."""
import numpy as np
from scipy.optimize import OptimizeResult


class _EvaluationLimit(Exception):
    pass


def eki_step(unit,errors,step):
    """Deterministic EKI, identity covariance for already-whitened residuals.

    Ensemble-space solve is equivalent to C_ur (I/step + C_rr)^-1 r.
    This is an optimization update, without an added parameter-prior penalty.
    """
    scale=np.sqrt(len(unit)-1)
    A=(unit-unit.mean(axis=0))/scale
    B=(errors-errors.mean(axis=0))/scale
    weights=np.linalg.solve(np.eye(len(unit))+step*(B@B.T),B@errors.T)
    return unit-step*(A.T@weights).T


def data_misfit_step(errors):
    """Iglesias-Yang DMC step, continued for optimization (no T=1 stop).

    Already-whitened residuals; numerical floors only, no parameter prior.
    """
    costs=.5*np.einsum('ij,ij->i',errors,errors)
    floor=np.finfo(float).eps
    return max(errors.shape[1]/(2*max(float(costs.mean()),floor)),
               np.sqrt(errors.shape[1]/(2*max(float(costs.var(ddof=1)),floor))))


def eki_search(initial,lower,upper,options,cost,evaluate,population_cost,trace):
    """The EKI iterations in the unit box of the bounds: first ensemble = clipped normal around the start (initial_std), uniform on the
    global_indices (the friction), member 0 = the start; step = the data-misfit step (adaptive) or the fixed `step`. A member whose residual
    is the rejection vector (all 1e6: an invalid start state) takes the best member's place in the first ensemble and keeps its previous
    point afterwards. Returns (success, message); the evaluation budget ends it through the cache's exception."""
    settings=options.get('eki',{})
    budget=options['max_evaluations'];seed=options.get('seed',0)
    width=upper-lower;start=np.clip((initial-lower)/width,0,1)
    rng=np.random.default_rng(seed);count=settings.get('ensemble_size',32)
    if count<=len(initial):raise ValueError('EKI ensemble must exceed the parameter dimension')
    unit=np.clip(rng.normal(start,settings.get('initial_std',.05),size=(count,len(start))),0,1)
    for index in settings.get('global_indices',[0]):unit[:,index]=rng.uniform(0,1,count)
    unit[0]=start
    previous_unit=previous_errors=None
    for _ in range(budget):
        physical=lower+unit*width
        costs=population_cost(physical)
        errors=np.array([evaluate(x) for x in physical])
        rejected=np.all(errors==1e6,axis=1)
        if rejected.any():
            if previous_unit is None:
                good=int(np.argmin(costs));unit[rejected]=unit[good];errors[rejected]=errors[good]
            else:
                unit[rejected]=previous_unit[rejected];errors[rejected]=previous_errors[rejected]
        cost(lower+unit.mean(axis=0)*width)
        previous_unit,previous_errors=unit.copy(),errors.copy()
        step=data_misfit_step(errors) if settings.get('adaptive',False) else settings.get('step',1.)
        trace.append(dict(step=float(step),mean_cost=float(np.mean(.5*np.sum(errors**2,axis=1))),
            median_state_std=float(np.median(unit.std(axis=0))),rejected=int(rejected.sum())))
        proposed=np.clip(eki_step(unit,errors,step),0,1)
        if np.max(abs(proposed-unit))<1e-10:
            return True,'Projected deterministic EKI update below tolerance'
        unit=proposed
    return False,'EKI iteration/evaluation limit'


def optimize(residual, initial, bounds, options, *, evaluate_batch=None):
    """options.optimizer: cem or eki, with its settings under the same key; max_evaluations is the shared budget of physical evaluations.
    Bounds limit each parameter. Optional population batches (evaluate_batch) preserve candidate order."""
    method = options.get("optimizer")
    if method not in ("cem", "eki"):
        raise ValueError("Choose a supported optimizer: cem or eki.")
    budget = options.get("max_evaluations", 100)
    initial = np.asarray(initial, dtype=float)
    lower, upper = np.asarray(bounds, dtype=float)
    evaluated = {}
    settings = options.get(method, {})
    population_size = None
    ensemble_trace = []

    def remember(key, errors):
        errors = np.asarray(errors, dtype=float).ravel()
        if errors.size == 0 or not np.isfinite(errors).all():
            raise ValueError("The objective must return finite, nonempty residuals.")
        evaluated[key] = errors.copy()

    def evaluate(values):
        values = np.asarray(values, dtype=float)
        key = tuple(values)
        if key not in evaluated:
            if (options.get("strict_budget", False) or method == "eki") and len(evaluated) >= budget:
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
        remaining = budget-len(evaluated)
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

    if method == "cem":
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

    else:
        population_size = settings.get("ensemble_size", 32)
        try:
            success, message = eki_search(initial, lower, upper, options, cost, evaluate, population_cost, ensemble_trace)
        except _EvaluationLimit:
            pass

    best = min(evaluated, key=cost)
    result = OptimizeResult(x=np.array(best), fun=evaluated[best], cost=cost(best), success=success, message=message)
    result.population_size = int(population_size)
    if ensemble_trace:
        result.ensemble_trace = ensemble_trace
    result.method = method
    result.nfev = len(evaluated)
    result.history_x = np.array(list(evaluated))
    result.history_cost = np.array([cost(values) for values in evaluated])
    return result
