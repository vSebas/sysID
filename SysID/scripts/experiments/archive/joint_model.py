"""Local joint refinement of friction and release state using the existing pose loss."""
from dataclasses import replace
import numpy as np
from scipy.optimize import least_squares, OptimizeResult
from scipy.spatial.transform import Rotation
from cube_sysid import residual
from task import orientation_error


def corrected_trial(trial, state, delta):
    """Corrections: world position, world rotation vector, linear and angular velocity."""
    rotation = Rotation.from_rotvec(delta[3:6]) * Rotation.from_euler("xyz", state["initial_orientation_deg"], degrees=True)
    return replace(trial,
        initial_position=(np.asarray(state["initial_position"])+delta[:3]).tolist(),
        initial_orientation_deg=rotation.as_euler("xyz",degrees=True).tolist(),
        initial_linear_velocity=(np.asarray(state["initial_linear_velocity"])+delta[6:9]).tolist(),
        initial_angular_velocity=(np.asarray(state["initial_angular_velocity"])+delta[9:12]).tolist())


def central_jacobian(fun, values, steps, lower, upper):
    columns = []
    for j, step in enumerate(steps):
        left, right = values.copy(), values.copy()
        left[j], right[j] = max(lower[j],values[j]-step), min(upper[j],values[j]+step)
        columns.append((fun(right)-fun(left))/(right[j]-left[j]))
    return np.column_stack(columns)


def release_basis(train, state, frames):
    """Square root of local flight-state covariance; used for scaling, not a prior."""
    times = train["times"][:frames]
    def flight_errors(delta):
        trial = corrected_trial(train["trial"], state, delta)
        q, v = trial.initial_state()
        positions = q[:3]+times[:,None]*v[:3]+.5*times[:,None]**2*[0,0,trial.gravity_z]
        rotations = Rotation.from_rotvec(times[:,None]*v[3:])*Rotation.from_quat(q[3:])
        return np.column_stack(((positions-train["positions"][:frames])/train["sigma"],
            orientation_error(rotations.as_quat(),train["orientations"][:frames])/train["sigma_orientation"])).ravel()
    jac = central_jacobian(flight_errors,np.zeros(12),np.full(12,1e-6),np.full(12,-np.inf),np.full(12,np.inf))
    _, singular, vt = np.linalg.svd(jac,full_matrices=False)
    if len(singular)!=12 or singular[-1] <= 1e-10*singular[0]:
        raise ValueError("Airborne poses do not locally identify the release state.")
    return vt.T/singular  # L @ L.T approximates inverse information.


class _BudgetReached(Exception):
    pass


def refine_joint(train, state, basis, initial_friction, mass, bounds, simulate, options, initial_values=None):
    """13 unknowns; every noisy pose appears once in the ordinary weighted pose loss.

    Local covariance supplies a coordinate system and finite search box, not an
    extra residual. Fixed absolute Jacobian steps also work at zero corrections.
    """
    radius = float(options.get("state_radius_sigma",4.))
    budget = int(options.get("evaluations_per_start",300))
    lower, upper = np.r_[bounds[0],np.full(12,-radius)], np.r_[bounds[1],np.full(12,radius)]
    if radius<=0 or budget<1 or not bounds[0]<bounds[1]:
        raise ValueError("Use positive search radius/budget and ordered friction bounds.")
    start = np.r_[np.clip(initial_friction,bounds[0],bounds[1]),np.zeros(12)]
    if initial_values is not None:
        start = np.clip(np.asarray(initial_values,dtype=float),lower,upper)
        if start.shape != (13,) or not np.isfinite(start).all():
            raise ValueError("Joint initial_values must be a finite 13-vector.")
    def joint_residual(values):
        candidate = dict(train,trial=corrected_trial(train["trial"],state,basis@values[1:]))
        return residual([mass,values[0]],candidate,{},simulate)
    if options.get("optimizer") == "continuation":
        return refine_continuation(train,state,basis,initial_friction,mass,bounds,simulate,options,initial_values)
    if options.get("optimizer", "least_squares") == "cma_es":
        from optimizers import optimize
        return optimize(joint_residual,start,np.vstack((lower,upper)),dict(
            optimizer="cma_es",max_evaluations=budget,strict_budget=True,
            seed=options.get("seed",0),cma_es=options.get("cma_es",{})))
    if options.get("optimizer", "least_squares") != "least_squares":
        raise ValueError("Joint optimizer must be least_squares or cma_es.")
    steps = np.r_[options.get("friction_fd_step",.001),np.full(12,options.get("state_fd_step_sigma",.05))]
    if np.any(steps<=0):
        raise ValueError("Finite-difference steps must be positive.")
    cache = {}
    def evaluate(values):
        key = tuple(values)
        if key not in cache:
            if len(cache)>=budget:
                raise _BudgetReached
            errors = joint_residual(values)
            if not np.isfinite(errors).all():
                raise ValueError("Nonfinite joint residual.")
            cache[key]=errors
        return cache[key]
    evaluate(start)
    success, message = False, "Distinct rollout budget reached (including Jacobian probes)."
    try:
        result = least_squares(evaluate,start,bounds=(lower,upper),method="trf",
            jac=lambda x: central_jacobian(evaluate,x,steps,lower,upper),
            x_scale=np.r_[.05,np.ones(12)],max_nfev=budget)
        success,message = bool(result.success),str(result.message)
    except _BudgetReached:
        pass
    history = np.array(list(cache))
    costs = np.array([.5*float(r@r) for r in cache.values()])
    best = int(costs.argmin())
    return OptimizeResult(x=history[best],fun=cache[tuple(history[best])],cost=costs[best],
        nfev=len(cache),success=success,message=message,history_x=history,history_cost=costs,
        method="joint_least_squares")


def refine_continuation(train,state,basis,initial_friction,mass,bounds,simulate,options,initial_values=None):
    """Grow the fitting window; final stage uses every original observation once."""
    from release_state import airborne_frames
    count=airborne_frames(train)
    if count==len(train["times"]):
        raise ValueError("No observed floor approach; friction needs contact excitation.")
    end=float(train["times"][-1])
    ends=sorted(set(min(end,float(value)) for value in
        [train["times"][count]+.1,train["times"][count]+.25,1.,end]))
    values=np.r_[initial_friction,np.zeros(12)] if initial_values is None else initial_values
    stages=[];stage_values=[];total=0
    for i,cutoff in enumerate(ends):
        keep=train["times"]<=cutoff+1e-10
        times=train["times"][keep]
        duration=float(np.ceil((times[-1]-1e-10)/train["trial"].dt)*train["trial"].dt)
        short=dict(train,times=times,positions=train["positions"][keep],orientations=train["orientations"][keep],
                   trial=replace(train["trial"],duration=duration))
        final=i==len(ends)-1
        stage_options=dict(options,optimizer="least_squares",
            evaluations_per_start=options.get("final_evaluations",240) if final else options.get("stage_evaluations",120))
        if final:
            stage_options.update(friction_fd_step=options.get("final_friction_fd_step",.0001),
                                 state_fd_step_sigma=options.get("final_state_fd_step_sigma",.005))
        result=refine_joint(short,state,basis,values[0],mass,bounds,simulate,stage_options,initial_values=values)
        values=result.x;total+=result.nfev;stage_values.append(values.copy())
        stages.append(dict(end_s=float(times[-1]),poses=len(times),friction=float(values[0]),
            cost=float(result.cost),rollouts=result.nfev,success=bool(result.success),message=str(result.message)))
        print(f"  Horizon {times[-1]:.3f}s: friction={values[0]:.6f}, cost={result.cost:.3f}, rollouts={result.nfev}",flush=True)
    result.nfev=total
    result.method="horizon_continuation"
    result.stages=stages
    result.stage_parameters=np.array(stage_values)
    return result
