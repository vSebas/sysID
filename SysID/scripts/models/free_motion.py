"""Numerical free-motion methods; native SIMPLE handles contact steps.

This is a single-free-body prototype, not a replacement SIMPLE contact integrator.
Accelerations come from Pinocchio ABA. No analytic motion is inserted.
"""
import numpy as np
import pinocchio as pin
from scipy.optimize import root

METHODS = ("rk2", "rk4", "implicit_midpoint")


class FreeMotionIntegrator:
    def __init__(self, model, simulator, method):
        if model.nq != 7 or model.nv != 6 or model.njoints != 2:
            raise ValueError("Prototype supports one free rigid body only.")
        if method not in METHODS:
            raise ValueError(f"Choose one of {METHODS}.")
        self.model, self.simulator, self.method = model, simulator, method
        self.data = model.createData()  # Do not overwrite SIMPLE's contact/dynamics data.
        self.statistics = dict(free_steps=0, native_contact_steps=0, rhs_evaluations=0)

    def __getattr__(self, name):
        return getattr(self.simulator, name)

    def rhs(self, state, wrench_world):
        self.statistics["rhs_evaluations"] += 1
        q, v = state[:7].copy(), state[7:]
        raw_quaternion = q[3:7].copy()
        q[3:7] /= np.linalg.norm(q[3:7])
        quaternion = pin.Quaternion(q[3:7])
        rotation = quaternion.toRotationMatrix()
        tau = np.r_[rotation.T @ wrench_world[:3], rotation.T @ wrench_world[3:]]
        acceleration = pin.aba(self.model, self.data, q, v, tau).copy()
        # Body angular velocity: q_dot = 1/2 * q (Hamilton product) [omega, 0].
        # The RK state carries quaternion kinematics, not Euler-angle increments.
        vector, scalar, omega = raw_quaternion[:3], raw_quaternion[3], v[3:]
        quaternion_rate = .5 * np.r_[scalar * omega + np.cross(vector, omega), -vector @ omega]
        return np.r_[rotation @ v[:3], quaternion_rate, acceleration]

    def smooth_step(self, q, v, tau, dt):
        rotation = pin.Quaternion(q[3:7]).toRotationMatrix()
        wrench_world = np.r_[rotation @ tau[:3], rotation @ tau[3:]]
        y = np.r_[q, v]
        f = lambda value: self.rhs(value, wrench_world)
        k1 = f(y)
        if self.method == "rk2":
            result = y + dt * f(y + .5 * dt * k1)
        elif self.method == "rk4":
            k2 = f(y + .5 * dt * k1)
            k3 = f(y + .5 * dt * k2)
            k4 = f(y + dt * k3)
            result = y + dt / 6 * (k1 + 2*k2 + 2*k3 + k4)
        else:
            residual = lambda candidate: candidate - y - dt * f(.5 * (y + candidate))
            solution = root(residual, y + dt * k1, method="hybr", options={"xtol":1e-10,"maxfev":100})
            if np.linalg.norm(residual(solution.x), ord=np.inf) > 1e-9:
                raise RuntimeError(f"Implicit midpoint failed: {solution.message}")
            result = solution.x
        if not np.isfinite(result).all():
            raise RuntimeError("Nonfinite integration state.")
        result[3:7] /= np.linalg.norm(result[3:7])
        return result[:7].copy(), result[7:].copy()

    def step(self, q, v, tau, dt):
        # Native collision detection and contact solve are always executed first.
        self.simulator.step(q, v, tau, dt)
        if self.simulator.constraints_problem.getNumberOfContacts():
            self.qnew, self.vnew = self.simulator.qnew.copy(), self.simulator.vnew.copy()
            self.statistics["native_contact_steps"] += 1
        else:
            self.qnew, self.vnew = self.smooth_step(q, v, tau, dt)
            self.statistics["free_steps"] += 1
