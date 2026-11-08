"""Additional bounded optimizers sharing optimizers.py's objective and budget cache."""
import numpy as np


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


def search(method,initial,lower,upper,options,cost,evaluate,population_cost,limit_exception,trace=None):
    settings=options.get(method,{})
    budget=options['max_evaluations'];seed=options.get('seed',0)
    width=upper-lower;start=np.clip((initial-lower)/width,0,1)
    if method=='bads':
        from pybads import BADS
        span=settings.get('plausible_span',.1)
        plb=np.maximum(0,start-span);pub=np.minimum(1,start+span)
        for index in settings.get('global_indices',[0]):plb[index],pub[index]=0,1
        state=np.random.get_state()
        try:
            solver=BADS(lambda x:cost(lower+np.asarray(x)*width),start,np.zeros(len(start)),np.ones(len(start)),plb,pub,
                options=dict(display='off',random_seed=seed,max_fun_evals=budget,
                    uncertainty_handling=False,uncertain_incumbent=False))
            result=solver.optimize()
            return bool(result.get('success',False)),str(result.get('message','BADS finished'))
        finally:np.random.set_state(state)
    if method=='mads':
        import PyNomad
        failures=[]
        def blackbox(point):
            try:
                unit=np.array([float(point.get_coord(i)) for i in range(len(start))])
                point.setBBO(str(cost(lower+unit*width)).encode('utf-8'))
                return 1
            except limit_exception:return 0
            except BaseException as error:
                failures.append(error);return 0
        parameters=[f'DIMENSION {len(start)}','BB_OUTPUT_TYPE OBJ',f'MAX_BB_EVAL {budget}',
            f'MAX_EVAL {2*budget+100}','DISPLAY_DEGREE 0',f'SEED {seed}',
            f'INITIAL_FRAME_SIZE * {settings.get("initial_frame",.05)}','DIRECTION_TYPE ORTHO 2N']
        result=PyNomad.optimize(blackbox,start.tolist(),[0.]*len(start),[1.]*len(start),parameters)
        if failures:raise failures[0]
        return False,f'NOMAD completed: {result.get("run_flag", "evaluation/mesh limit")}'
    if method=='eki':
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
            # joint_release_residual uses this exact finite rejection vector for invalid starts.
            rejected=np.all(errors==1e6,axis=1)
            if rejected.any():
                if previous_unit is None:
                    good=int(np.argmin(costs));unit[rejected]=unit[good];errors[rejected]=errors[good]
                else:
                    unit[rejected]=previous_unit[rejected];errors[rejected]=previous_errors[rejected]
            cost(lower+unit.mean(axis=0)*width)
            previous_unit,previous_errors=unit.copy(),errors.copy()
            step=data_misfit_step(errors) if settings.get('adaptive',False) else settings.get('step',1.)
            if trace is not None:
                trace.append(dict(step=float(step),mean_cost=float(np.mean(.5*np.sum(errors**2,axis=1))),
                    median_state_std=float(np.median(unit.std(axis=0))),rejected=int(rejected.sum())))
            proposed=np.clip(eki_step(unit,errors,step),0,1)
            if np.max(abs(proposed-unit))<1e-10:
                return True,'Projected deterministic EKI update below tolerance'
            unit=proposed
        return False,'EKI iteration/evaluation limit'
    raise ValueError(f'Unknown extension: {method}')
