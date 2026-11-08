"""Evaluate optional numerical free-motion methods without changing production SIMPLE."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from contact_benchmarks import simulate, metrics
from integration_methods import FreeMotionIntegrator
from task import Trial

LABELS = {"native":"SIMPLE native", "rk2":"RK2 free / native contact", "rk4":"RK4 free / native contact",
          "implicit_midpoint":"Implicit midpoint free / native contact"}
OUTPUT = HERE / "results/integration_methods"


def factory(method, dimensions=None, mass=1.):
    def create(model, simulator):
        if dimensions is not None:
            # Geometry is irrelevant here: the asymmetric-inertia test stays airborne.
            inertia=pin.Inertia.FromBox(mass,*dimensions)
            model.inertias[1]=inertia
            simulator.model.inertias[1]=inertia
        return simulator if method=="native" else FreeMotionIntegrator(model,simulator,method)
    return create


def write_csv(path, rows):
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=sorted(set().union(*rows)))
        writer.writeheader();writer.writerows(rows)


def flight(config, contact_config):
    rows,traces=[],{}
    for method in config["methods"]:
        for spin in config["spins_rad_s"]:
            for dt in config["timesteps"]:
                trial=Trial(motion="toss",side=contact_config["side"],duration=config["free_duration"],dt=dt,
                            gravity_z=contact_config["gravity_z"],initial_position=(0,0,5),initial_orientation_deg=(0,0,0),
                            initial_linear_velocity=(1,0,1),initial_angular_velocity=(0,spin,0))
                a=simulate("simple",trial,contact_config["mass"],.5,contact_config,stepper_factory=factory(method))
                assert not a["contacts"].any()
                t=a["t"]
                position=np.array(trial.initial_position)+t[:,None]*trial.initial_linear_velocity+.5*t[:,None]**2*[0,0,trial.gravity_z]
                velocity=np.array(trial.initial_linear_velocity)+t[:,None]*[0,0,trial.gravity_z]
                error=np.linalg.norm(a["p"]-position,axis=1)*1000
                angle=np.rad2deg((Rotation.from_rotvec(t[:,None]*trial.initial_angular_velocity).inv()*a["rotation"]).magnitude())
                rows.append(dict(method=method,spin_rad_s=spin,timestep_s=dt,max_position_error_mm=float(error.max()),
                                 max_velocity_error_m_s=float(np.linalg.norm(a["v"]-velocity,axis=1).max()),
                                 max_orientation_error_deg=float(angle.max()),step_loop_seconds=a["seconds"],**a["integration_stats"]))
                if dt==max(config["timesteps"]): traces[method,spin]=(t,error)
        print(f"Free flight complete: {method}",flush=True)
    return rows,traces


def contacts(config, contact_config):
    rows,traces=[],{}
    for case,spec in contact_config["cases"].items():
        for method in config["methods"]:
            for dt in config["timesteps"]:
                values={k:v for k,v in spec.items() if k!="friction"}
                trial=Trial(motion="toss",side=contact_config["side"],dt=dt,gravity_z=contact_config["gravity_z"],
                            initial_orientation_deg=values.pop("initial_orientation_deg",[0,0,0]),
                            initial_linear_velocity=values.pop("initial_linear_velocity",[0,0,0]),
                            initial_angular_velocity=values.pop("initial_angular_velocity",[0,0,0]),**values)
                a=simulate("simple",trial,contact_config["mass"],spec.get("friction",contact_config["friction"]),contact_config,
                           stepper_factory=factory(method))
                row=metrics(a,trial,case,method,contact_config["mass"],spec.get("friction",contact_config["friction"]))
                row.update(a["integration_stats"])
                rows.append(row)
                if dt==max(config["timesteps"]): traces[case,method]=a
        print(f"Contact transitions complete: {case}",flush=True)
    return rows,traces


def asymmetric(config, contact_config):
    rows,traces=[],{}
    mass=contact_config["mass"]
    inertia=np.asarray(pin.Inertia.FromBox(mass,*config["asymmetric_dimensions"]).inertia)
    for method in config["methods"]:
        for dt in config["timesteps"]:
            trial=Trial(motion="toss",duration=config["free_duration"],dt=dt,initial_position=(0,0,5),
                        initial_orientation_deg=(25,30,15),initial_linear_velocity=(1,.3,.5),
                        initial_angular_velocity=config["asymmetric_spin_world"])
            a=simulate("simple",trial,mass,.5,contact_config,stepper_factory=factory(method,config["asymmetric_dimensions"],mass))
            assert not a["contacts"].any()
            omega_body=a["rotation"].inv().apply(a["angular"])
            momentum=a["rotation"].apply(omega_body@inertia.T)
            rotational_energy=.5*np.einsum("ni,ij,nj->n",omega_body,inertia,omega_body)
            momentum_error=np.linalg.norm(momentum-momentum[0],axis=1)/np.linalg.norm(momentum[0])
            energy_error=np.abs(rotational_energy-rotational_energy[0])/rotational_energy[0]
            t=a["t"]
            expected=np.array(trial.initial_position)+t[:,None]*trial.initial_linear_velocity+.5*t[:,None]**2*[0,0,trial.gravity_z]
            error=1000*np.linalg.norm(a["p"]-expected,axis=1)
            row=dict(method=method,timestep_s=dt,max_position_error_mm=float(error.max()),
                     max_relative_angular_momentum_error=float(momentum_error.max()),
                     max_relative_rotational_energy_error=float(energy_error.max()),step_loop_seconds=a["seconds"])
            rows.append(row)
            if dt==max(config["timesteps"]): traces[method]=(t,error,momentum_error,energy_error)
        print(f"Nonspherical inertia complete: {method}",flush=True)
    return rows,traces



def substepping(config, contact_config, free_rows):
    rows=[dict(r) for r in free_rows if r["spin_rad_s"]==50]
    for dt in config.get("extra_native_timesteps",[]):
        trial=Trial(motion="toss",duration=config["free_duration"],dt=dt,initial_position=(0,0,5),
                    initial_orientation_deg=(0,0,0),initial_linear_velocity=(1,0,1),initial_angular_velocity=(0,50,0))
        a=simulate("simple",trial,contact_config["mass"],.5,contact_config)
        t=a["t"]
        expected=np.array([0,0,5])+t[:,None]*[1,0,1]+.5*t[:,None]**2*[0,0,trial.gravity_z]
        rows.append(dict(method="native",spin_rad_s=50,timestep_s=dt,
                         max_position_error_mm=float(1000*np.linalg.norm(a["p"]-expected,axis=1).max()),step_loop_seconds=a["seconds"]))
    write_csv(OUTPUT/"accuracy_cost.csv",rows)
    fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
    for method in config["methods"]:
        data=sorted([r for r in rows if r["method"]==method],key=lambda r:r["step_loop_seconds"])
        ax.loglog([r["step_loop_seconds"] for r in data],[r["max_position_error_mm"] for r in data],"o-",label=LABELS[method])
    ax.set(xlabel="Recorded step-loop wall time [s]",ylabel="Maximum position error [mm]",
           title="50 rad/s, 0.4 s flight | prototype overhead included")
    ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(OUTPUT/"accuracy_cost.png",dpi=150);plt.close(fig)


def plot(config, free_rows, free_traces, contact_traces, asymmetric_traces):
    spins=config["spins_rad_s"]
    fig,axes=plt.subplots(2,len(spins),figsize=(5*len(spins),7),squeeze=False,constrained_layout=True)
    for j,spin in enumerate(spins):
        for method in config["methods"]:
            t,error=free_traces[method,spin]
            axes[0,j].plot(t,error,label=LABELS[method])
            data=sorted([r for r in free_rows if r["method"]==method and r["spin_rad_s"]==spin],key=lambda r:r["timestep_s"])
            axes[1,j].loglog([1000*r["timestep_s"] for r in data],[r["max_position_error_mm"] for r in data],"o-",label=LABELS[method])
        axes[0,j].set_yscale("symlog",linthresh=1e-5)
        axes[0,j].set(title=f"Spin: {spin:g} rad/s",xlabel="Time [s]",ylabel="Position error [mm]")
        axes[1,j].set(xlabel="Timestep [ms]",ylabel="Maximum position error [mm]")
        for ax in axes[:,j]: ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7)
    fig.suptitle("Numerical free-motion methods | analytic solution is a reference only")
    fig.savefig(OUTPUT/"free_flight.png",dpi=150);plt.close(fig)

    cases=list(dict.fromkeys(k[0] for k in contact_traces))
    fig,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
    for case,ax in zip(cases,axes.flat):
        for method in config["methods"]:
            a=contact_traces[case,method]
            ax.plot(a["t"],a["energy"]-a["energy"][0],label=LABELS[method])
        ax.axhline(0,color="black",linestyle="--")
        ax.set(title=case,xlabel="Time [s]",ylabel="Kinetic + gravitational energy change [J]");ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7)
    fig.suptitle("Contact transitions | all methods use native SIMPLE on active-contact steps")
    fig.savefig(OUTPUT/"contact_energy.png",dpi=150);plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    for method,(t,position,momentum,energy) in asymmetric_traces.items():
        for ax,value in zip(axes,(position,momentum,energy)): ax.plot(t,value,label=LABELS[method])
    for ax,title in zip(axes,("COM position error [mm]","Relative angular momentum error","Relative rotational energy error")):
        ax.set(title=title,xlabel="Time [s]",yscale="symlog");ax.set_yscale("symlog",linthresh=1e-10);ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.suptitle("Torque-free nonspherical inertia | no constant-spin assumption or analytic rotation update")
    fig.savefig(OUTPUT/"asymmetric_body.png",dpi=150);plt.close(fig)


def main():
    config=yaml.safe_load((HERE/"integrators.yaml").read_text())
    contact_config=yaml.safe_load((HERE/"contacts.yaml").read_text())
    OUTPUT.mkdir(parents=True,exist_ok=True)
    free_rows,free_traces=flight(config,contact_config)
    write_csv(OUTPUT/"free_flight.csv",free_rows)
    contact_rows,contact_traces=contacts(config,contact_config)
    write_csv(OUTPUT/"contacts.csv",contact_rows)
    substepping(config,contact_config,free_rows)
    asymmetric_rows,asymmetric_traces=asymmetric(config,contact_config)
    write_csv(OUTPUT/"asymmetric_body.csv",asymmetric_rows)
    (OUTPUT/"config.yaml").write_text(yaml.safe_dump(dict(integrators=config,contact_cases=contact_config),sort_keys=False))
    plot(config,free_rows,free_traces,contact_traces,asymmetric_traces)
    metadata=dict(scope="Single-free-body numerical free-motion prototype. Active-contact steps remain native SIMPLE; not a global RK4 contact integrator.",
                  implicit_method="Nonlinear implicit midpoint, not MuJoCo implicitfast.",
                  source_sha256={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in ("integration_methods.py","integrator_experiments.py","contact_benchmarks.py","../SysID/scripts/models/free_motion.py")})
    (OUTPUT/"metadata.json").write_text(json.dumps(metadata,indent=2))
    for r in free_rows:
        if r["spin_rad_s"]==50 and r["timestep_s"]==.001: print(r,flush=True)
    print(f"Saved {len(free_rows)} flight, {len(contact_rows)} contact and {len(asymmetric_rows)} nonspherical cases to {OUTPUT}",flush=True)


if __name__=="__main__": main()
