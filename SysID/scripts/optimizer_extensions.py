"""Additional bounded optimizers sharing optimizers.py's objective and budget cache."""
import time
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


CONSTRAINED_DEFAULTS=dict(initial_attempts=40,backtrack_halvings=6,max_feasibility_queries=50000)   # eki.constrained numeric settings (explicit in the config, resolved copy in the report)


def scaled_rank(unit):
    """Numerical rank of the scaled deviation matrix A = (U - mean) / sqrt(N - 1) whose row space carries the ensemble-space update (SVD, numpy's default
    tolerance), with the extreme singular values. A count of admissible members is not a rank: duplicates and collinear members do not add rank."""
    A=(unit-unit.mean(axis=0))/np.sqrt(len(unit)-1);s=np.linalg.svd(A,compute_uv=False)
    tol=s.max()*max(A.shape)*np.finfo(float).eps if s.size and s.max()>0 else 0.
    return dict(rank=int(np.sum(s>tol)),singular_max=float(s.max()) if s.size else 0.,singular_min=float(s.min()) if s.size else 0.)


def constrained_eki(initial,lower,upper,settings,seed,budget,cost,evaluate,population_cost,feasible,limit_exception,trace,report):
    """Constrained (feasibility-aware) deterministic EKI: the same whitened residual, bounds, DMC step and ensemble-space update as the default `eki` path,
    plus a cheap boolean feasibility query of the ACTUAL physical candidate vector (the client's rollout-free rejection rules: finite bounds, support coverage,
    start clearance of every record) consulted before any residual evaluation. First ensemble: the default proposal (clipped normal around the start, uniform
    global coordinates, member 0 = the start) with every infeasible member re-drawn from the same proposal (deterministic RNG, at most initial_attempts x
    ensemble_size draws in total, no copies of other members); a member whose rollout is rejected despite a feasible query is re-drawn too; the numerical
    rank of the scaled deviation matrix must equal the parameter count, otherwise the construction is an explicit failure (no best-member padding, no rank
    claim). Updates: the EKI proposal of every member is backtracked by halvings (at most backtrack_halvings) toward that member's previous feasible point
    until the query accepts it; with no feasible point on the segment the member stays (its cached residual, no new rollout). The ensemble mean is evaluated
    only when feasible. Stops: the shared evaluation budget (raised by the cache), update below tolerance, constraint stall (no member moved: the
    deterministic update would repeat forever), feasibility query cap. A constrained optimization heuristic, not posterior inference; no truth enters."""
    opts=dict(CONSTRAINED_DEFAULTS,**(settings.get('constrained') or {}))
    attempts=int(opts['initial_attempts']);halvings=int(opts['backtrack_halvings']);cap=int(opts['max_feasibility_queries'])
    if attempts<1 or halvings<1 or cap<1:raise ValueError('eki.constrained needs initial_attempts, backtrack_halvings and max_feasibility_queries >= 1')
    count=int(settings.get('ensemble_size',32));n=len(initial)
    if count<=n:raise ValueError('EKI ensemble must exceed the parameter dimension')
    rng=np.random.default_rng(seed);width=upper-lower;start=np.clip((initial-lower)/width,0,1);std=float(settings.get('initial_std',.05));gi=list(settings.get('global_indices',[0]))
    physical=lambda u:lower+u*width
    rejected_vector=lambda e:bool(np.all(e==1e6))
    queries=[0,0.];seen=set()
    report.update(variant='constrained EKI optimization (feasibility-aware, bounded, deterministic)',settings=dict(ensemble_size=count,initial_std=std,global_indices=gi,**{k:int(opts[k]) for k in CONSTRAINED_DEFAULTS}),status='running',ensemble=None)
    def ok(u):
        t0=time.perf_counter();queries[0]+=1
        try:return bool(feasible(physical(u)))
        finally:queries[1]+=time.perf_counter()-t0
    def draw():
        u=np.clip(rng.normal(start,std,size=n),0,1)
        for index in gi:u[index]=rng.uniform(0,1)
        return u
    def duplicate(u,rows):return any(np.array_equal(u,r) for r in rows)
    def ensemble_errors(unit):
        phys=[physical(u) for u in unit];new=sum(1 for x in phys if tuple(x) not in seen)
        population_cost(phys);seen.update(tuple(x) for x in phys)
        return np.array([evaluate(x) for x in phys]),new
    def finish(status,success,message):
        report.update(status=status,message=message,iterations=len(trace),feasibility_queries=int(queries[0]),feasibility_seconds=float(queries[1]));return success,message
    try:
        # --- first ensemble: the default draw (same stream as the default path), infeasible members re-drawn from the same proposal
        unit=np.clip(rng.normal(start,std,size=(count,n)),0,1)
        for index in gi:unit[:,index]=rng.uniform(0,1,count)
        unit[0]=start
        feas=np.array([ok(u) for u in unit]);legacy_feasible=int(feas.sum());draws=0;max_draws=attempts*count
        for i in np.flatnonzero(~feas):
            while draws<max_draws and queries[0]<cap:
                u=draw();draws+=1
                if ok(u) and not duplicate(u,unit[feas]):unit[i]=u;feas[i]=True;break
        ens=dict(size=count,parameters=n,start_feasible=bool(feas[0]) and np.array_equal(unit[0],start),default_proposal_feasible=legacy_feasible,resampled_members=int(count-legacy_feasible),draws=int(draws),max_draws=int(max_draws),rollout_rejected_redraws=0)
        report['ensemble']=ens
        if not feas.all():return finish('query_cap' if queries[0]>=cap else 'ensemble_failed',False,f'constrained EKI: only {int(feas.sum())}/{count} feasible first-ensemble members after {draws} draws ({queries[0]} feasibility queries{", query cap reached" if queries[0]>=cap else ""}); no best-member padding, no fit')
        errors,new=ensemble_errors(unit);rej=np.array([rejected_vector(e) for e in errors])
        while rej.any() and draws<max_draws and queries[0]<cap:
            for i in np.flatnonzero(rej):
                while draws<max_draws and queries[0]<cap:
                    u=draw();draws+=1
                    if ok(u) and not duplicate(u,unit):unit[i]=u;ens['rollout_rejected_redraws']+=1;break
            errors,more=ensemble_errors(unit);new+=more;rej=np.array([rejected_vector(e) for e in errors])
        ens.update(draws=int(draws))
        if rej.any():return finish('query_cap' if queries[0]>=cap else 'ensemble_failed',False,f'constrained EKI: {int(rej.sum())}/{count} first-ensemble members still rollout-rejected after {draws} draws ({queries[0]} feasibility queries{", query cap reached" if queries[0]>=cap else ""}); no fit')
        rk=scaled_rank(unit);ens.update(rk,full_rank=bool(rk['rank']==n))
        if rk['rank']<n:return finish('ensemble_failed',False,f"constrained EKI: first ensemble has numerical rank {rk['rank']} < {n} parameters; no fit")
        previous_unit=previous_errors=None
        for _ in range(budget):
            if previous_unit is not None:
                errors,new=ensemble_errors(unit);rej=np.array([rejected_vector(e) for e in errors])
                if rej.any():unit[rej]=previous_unit[rej];errors[rej]=previous_errors[rej]   # feasible query, failed rollout: the member keeps its previous cached point
            mean_u=unit.mean(axis=0);mean_ok=ok(mean_u)
            if mean_ok:
                key=tuple(physical(mean_u));new+=key not in seen;cost(physical(mean_u));seen.add(key)
            previous_unit,previous_errors=unit.copy(),errors.copy()
            step=data_misfit_step(errors) if settings.get('adaptive',False) else settings.get('step',1.)
            costs=.5*np.einsum('ij,ij->i',errors,errors);rk=scaled_rank(unit)
            proposed=np.clip(eki_step(unit,errors,step),0,1);accepted=unit.copy();backtracked=held=0
            for i in range(count):
                d=proposed[i]-unit[i]
                if not d.any():continue
                alpha=1.
                for k in range(halvings+1):
                    if ok(unit[i]+alpha*d):accepted[i]=unit[i]+alpha*d;backtracked+=k>0;break
                    alpha*=.5
                else:held+=1
            moved=int(np.sum(np.any(accepted!=unit,axis=1)))
            trace.append(dict(step=float(step),mean_cost=float(costs.mean()),median_state_std=float(np.median(unit.std(axis=0))),rejected=int(rej.sum()),new_evaluations=int(new),ensemble_min_cost=float(costs.min()),
                rank=rk['rank'],backtracked=int(backtracked),held=int(held),moved=moved,mean_feasible=bool(mean_ok),feasibility_queries=int(queries[0]),feasibility_seconds=float(queries[1])))
            if queries[0]>=cap:return finish('query_cap',False,f'constrained EKI stopped: feasibility query cap {cap} reached after {len(trace)} iterations')
            if moved==0 and held>0:return finish('constraint_stall',False,f'constrained EKI stalled: no member could move toward a feasible point ({held} held, mean {"feasible" if mean_ok else "infeasible"}) after {len(trace)} iterations; the deterministic update would repeat')
            if np.max(abs(accepted-unit))<1e-10:return finish('update_tolerance',True,'Projected deterministic constrained EKI update below tolerance'+(f' ({held} members held)' if held else ''))
            unit=accepted
        return finish('iteration_limit',False,'EKI iteration/evaluation limit')
    except limit_exception:
        finish('budget',False,'Parameter evaluation budget reached.');raise


def search(method,initial,lower,upper,options,cost,evaluate,population_cost,limit_exception,trace=None,feasible=None,report=None):
    settings=options.get(method,{})
    budget=options['max_evaluations'];seed=options.get('seed',0)
    width=upper-lower;start=np.clip((initial-lower)/width,0,1)
    if feasible is not None:
        if method!='eki':raise ValueError('A feasibility callback is supported by the eki method only')
        return constrained_eki(initial,lower,upper,settings,seed,budget,cost,evaluate,population_cost,feasible,limit_exception,[] if trace is None else trace,{} if report is None else report)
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
