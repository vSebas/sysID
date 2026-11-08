"""Ordered SIMPLE population evaluation for friction and per-toss initial states."""
import os
# Spawned candidate workers inherit one thread per numerical library.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import multiprocessing as mp
import time
import numpy as np
from cube_sysid import residual
from models import cube_simple

class _PoseResidual:
    def __init__(self, config, trains, release_models=None):
        self.config, self.trains, self.release_models = config, trains, release_models
        self.caches = [{} for _ in trains]

    def __call__(self, task):
        count, values = task
        calls = 0
        def simulate(trial, parameters):
            nonlocal calls
            calls += 1
            return cube_simple.rollout(trial, parameters, self.config)
        if self.release_models is not None:
            from release_state import joint_release_residual
            errors = joint_release_residual(values, self.trains[:count], self.release_models[:count],
                self.caches[:count], simulate, self.config["object"]["mass"])
        else:
            errors = np.concatenate([residual([self.config["object"]["mass"],float(values[0])], train, cache, simulate)
                for train,cache in zip(self.trains[:count],self.caches[:count])])
        return errors, calls

def _initialize(config, trains, initial, ready, release_models):
    global _evaluator
    _evaluator = _PoseResidual(config, trains, release_models)
    # Prepare every worker, including its first-toss incumbent cache, before timing updates.
    _,calls = _evaluator((1,initial))
    ready.put((os.getpid(),calls))

def _evaluate(task):
    return _evaluator(task)

def _replay(task):
    from release_state import corrected_release,state_from_trial
    from task import observe_poses
    count,values=task;items=[]
    for i,train in enumerate(_evaluator.trains[:count]):
        trial=train["trial"]
        if _evaluator.release_models is not None:
            trial=corrected_release(trial,_evaluator.release_models[i],values[1+12*i:1+12*(i+1)])
        if trial is None:raise ValueError("Cannot replay an invalid release state")
        trajectory=cube_simple.rollout(trial,[_evaluator.config["object"]["mass"],float(values[0])],_evaluator.config)
        items.append(dict(poses=observe_poses(trajectory,train["times"],"simple"),state=state_from_trial(trial)))
    return items

class CEMEvaluator:
    """Set trial_count for each cumulative update; reuse the pool across updates.

    Use residual for serial optimize(), or pass batch as evaluate_batch with workers > 1.
    Each worker simulates its candidate serially and keeps separate per-trial caches.
    """
    def __init__(self, config, trains, workers=1, initial_friction=.15, release_models=None):
        if type(workers) is not int or workers < 1 or config["simulator"] != "simple" or not trains:
            raise ValueError("Use at least one worker and SIMPLE observations")
        self.config,self.trains,self.workers = config,trains,workers
        self.release_models = release_models
        if release_models is not None and len(release_models) != len(trains):
            raise ValueError("One release model is required for every training toss")
        self.initial = np.r_[initial_friction, np.zeros(12*len(trains))] if release_models is not None else np.array([initial_friction])
        self.trial_count=len(trains);self.rollouts=0;self.pool=None

    def __enter__(self):
        started=time.perf_counter()
        if self.workers==1:
            self.local=_PoseResidual(self.config,self.trains,self.release_models)
            _,self.preparation_rollouts=self.local((1,self.initial))
            self.worker_pids=[os.getpid()]
        else:
            context=mp.get_context("spawn");self.ready=context.Queue()
            self.pool=context.Pool(self.workers,initializer=_initialize,
                initargs=(self.config,self.trains,self.initial,self.ready,self.release_models))
            try:
                prepared=[self.ready.get(timeout=120) for _ in range(self.workers)]
            except BaseException:
                self.pool.terminate();self.pool.join();self.ready.close();raise
            self.worker_pids=[p for p,_ in prepared]
            self.preparation_rollouts=sum(c for _,c in prepared)
        self.startup_seconds=time.perf_counter()-started
        return self

    def batch(self, candidates):
        tasks=[(self.trial_count,np.asarray(value,dtype=float)) for value in candidates]
        results=self.pool.map(_evaluate,tasks,chunksize=1) if self.pool else [self.local(task) for task in tasks]
        self.rollouts+=sum(calls for _,calls in results)
        return [errors for errors,_ in results]

    def replay(self,candidates):
        """Return simulated poses/states using the same worker context as fitting."""
        tasks=[(self.trial_count,np.asarray(x,dtype=float)) for x in candidates]
        if self.pool:
            result=self.pool.map(_replay,tasks,chunksize=1)
        else:
            global _evaluator
            _evaluator=self.local
            result=[_replay(task) for task in tasks]
        self.rollouts+=len(tasks)*self.trial_count
        return result

    def residual(self, values):
        return self.batch([values])[0]

    def __exit__(self, exc_type, exc, traceback):
        if self.pool:
            self.pool.terminate() if exc_type else self.pool.close()
            self.pool.join();self.ready.close()
