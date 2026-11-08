"""Make two clear comparisons from saved benchmark metrics; no simulations rerun."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
LABELS = {
    "native": "SIMPLE native",
    "rk4": "SIMPLE improved (RK4 flight / native contact)",
    "mujoco_implicitfast": "MuJoCo (implicitfast / Newton)",
    "mujoco_rk4": "MuJoCo (RK4 / Newton, integrator reference)",
}
COLORS = {"native": "#777777", "rk4": "#159447", "mujoco_implicitfast": "#2166AC", "mujoco_rk4": "#984EA3"}
GROUPS = {
    "1 - NATIVE SIMPLE VS MUJOCO": ("native", "mujoco_implicitfast"),
    "2 - IMPROVED SIMPLE VS MUJOCO": ("native", "rk4", "mujoco_implicitfast", "mujoco_rk4"),
}


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def selected(rows, method, **values):
    return [r for r in rows if r["method"] == method and all(
        np.isclose(float(r[key]), value) for key, value in values.items())]


def curves(ax, rows, methods, value, **filters):
    for method in methods:
        data = sorted(selected(rows, method, **filters), key=lambda r: float(r["timestep_s"]))
        ax.plot([1000 * float(r["timestep_s"]) for r in data],
                [float(r[value]) for r in data], marker="o",
                linestyle="--" if method == "native" else ":" if method == "mujoco_rk4" else "-",
                color=COLORS[method], label=LABELS[method])
    ax.set_xlabel("Timestep [ms]")
    ax.set_xscale("log")
    ticks = sorted({1000 * float(r["timestep_s"]) for r in rows})
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{tick:g}" for tick in ticks]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(alpha=.2)


def main():
    free = read(RESULTS / "summary.csv")
    contacts = read(RESULTS / "contacts/summary.csv")
    improved_free = read(RESULTS / "integration_methods/free_flight.csv")
    improved_contacts = read(RESULTS / "integration_methods/contacts.csv")
    # Check that the two saved studies share the native baseline before merging.
    for original, later, keys, metric in (
        (free, improved_free, ("spin_rad_s", "timestep_s"), "max_position_error_mm"),
        (contacts, improved_contacts, ("case", "timestep_s"), "max_penetration_mm"),
    ):
        source_method = "simple_native" if original is free else "simple"
        baseline = {tuple(r[k] for k in keys): r for r in original if r["method"] == source_method}
        for row in later:
            if row["method"] == "native":
                previous = baseline[tuple(row[k] for k in keys)]
                if not np.isclose(float(previous[metric]), float(row[metric]), rtol=1e-10, atol=1e-10):
                    raise ValueError("Saved studies do not share a matching native baseline.")
        for row in original:
            if row["method"] == source_method:
                row["method"] = "native"
    free += [r for r in improved_free if r["method"] == "rk4"]
    contacts += [r for r in improved_contacts if r["method"] == "rk4"]
    # Only compare timesteps present in every displayed method.
    common_steps = set.intersection(*(
        {float(r["timestep_s"]) for r in free if r["method"] == m} for m in LABELS))
    free = [r for r in free if float(r["timestep_s"]) in common_steps]
    contacts = [r for r in contacts if float(r["timestep_s"]) in common_steps]
    spins = sorted({float(r["spin_rad_s"]) for r in free})
    cases = list(yaml.safe_load((HERE / "contacts.yaml").read_text())["cases"])
    names = {case: case.replace("_", " ").capitalize() for case in cases}
    for folder, methods in GROUPS.items():
        output = RESULTS / folder
        output.mkdir(exist_ok=True)
        title = "Native SIMPLE vs MuJoCo" if folder.startswith("1") else "Improved SIMPLE vs MuJoCo"
        fig, axes = plt.subplots(1, len(spins), figsize=(13, 4.5), constrained_layout=True)
        for ax, spin in zip(np.atleast_1d(axes), spins):
            curves(ax, free, methods, "max_position_error_mm", spin_rad_s=spin)
            ax.set(title=f"Spin: {spin:g} rad/s", ylabel="Maximum position error [mm]", yscale="log")
        handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=1, fontsize=9)
        fig.suptitle(title + " | free flight, 0.4 s | analytic reference; near-zero values are roundoff")
        fig.savefig(output / "free_flight.png", dpi=160)
        plt.close(fig)

        fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
        for ax, case in zip(axes.flat, cases):
            curves(ax, [r for r in contacts if r["case"] == case], methods, "max_penetration_mm")
            ax.set(title=names[case], ylabel="Maximum penetration [mm]")
        fig.legend(handles, labels, loc="outside lower center", ncol=1, fontsize=9)
        fig.suptitle(title + " | contact penetration (rigid vs compliant models)")
        fig.savefig(output / "contacts.png", dpi=160)
        plt.close(fig)

        dt = max(common_steps)
        fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
        x, width = np.arange(len(cases)), .8 / len(methods)
        for index, method in enumerate(methods):
            values = [float(selected([r for r in contacts if r["case"] == case], method,
                                    timestep_s=dt)[0]["max_energy_above_initial_J"]) for case in cases]
            ax.bar(x + (index - (len(methods)-1)/2) * width, values, width,
                   color=COLORS[method], label=LABELS[method])
        ax.set_xticks(x, [names[c] for c in cases])
        ax.set(ylabel="Maximum energy above initial [J]", yscale="symlog")
        ax.set_yscale("symlog", linthresh=1e-5)
        ax.grid(axis="y", alpha=.2)
        ax.legend(fontsize=9)
        ax.set_title(title + f" | energy diagnostic, dt = {1000*dt:g} ms")
        fig.savefig(output / "contact_energy.png", dpi=160)
        plt.close(fig)
        for name, rows in (("free_flight.csv", free), ("contacts.csv", contacts)):
            rows = [r for r in rows if r["method"] in methods]
            with (output / name).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
                writer.writeheader()
                writer.writerows(rows)
        (output / "README.md").write_text(
            f"# {title}\n\n" + "\n".join(f"- {LABELS[m]}" for m in methods) +
            "\n\nMatched saved benchmark cases and shared timesteps: 1, 0.5, 0.25 ms. No simulation was rerun. "
            "Native SIMPLE baselines were checked for agreement before merging.\n\n"
            "The main MuJoCo baseline uses Newton, implicitfast, elliptic friction, 100 iterations, tolerance 1e-10, "
            "and the 20 ms contact time constant. These are our explicit settings, not all factory defaults. "
            "The improved comparison also shows MuJoCo RK4 with the same Newton/contact settings, isolating the integrator change. SIMPLE uses its existing ADMM contact solver in both variants. Improved SIMPLE only changes free-motion integration.\n\n"
            "free_flight.png: translation error against independent analytic motion. "
            "contacts.png: geometric penetration; MuJoCo is compliant and SIMPLE uses rigid contacts, so this is not a physical-accuracy ranking. "
            "contact_energy.png: kinetic plus gravitational energy gain, omitting stored compliant energy; the zero-friction anomaly remains visible. "
            "Toss trajectories after impacts can be sensitive to small contact differences.\n\n"
            "The original detailed plots (positions, velocities and forces) remain in results/ and results/contacts/. "
            "MuJoCo RK4 and stiffer-contact sensitivity cases remain there as additional comparisons.\n")
        print(output, flush=True)


if __name__ == "__main__":
    main()
