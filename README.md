# SIMPLE in Docker on WSL2

Unofficial Linux amd64 environment for Simple-Robotics/Simple with MeshCat browser visualization.

## Verification status

The corrected dependency set was installed in a temporary container: NumPy, EigenPy, Coal, and hppfcl imports passed, and the legacy hpp-fcl CMake configuration and headers were present. Source review checked all 39 Pinocchio headers directly included by SIMPLE, its ADMM solver call signature, contact helpers/types, and CMake options. The core image built successfully and its import check passed. The unmodified bundled four-bar demo completed a short simulation in a temporary container. Visualization packages and automatic interactive-shell activation are verified in the current image.

Current pin4 HEAD has incompatible API changes relative to SIMPLE's May 2025 source. The Dockerfile now pins a Pinocchio snapshot from SIMPLE's release day and compatible dependencies. The previous source patches have been removed.

## Build and use

Run from this folder in Ubuntu / WSL2 with Docker Desktop WSL integration enabled:

    just build
    just run

The run command:
- Opens an interactive shell in the simple Conda environment.
- Starts MeshCat and publishes http://localhost:7000/static/.
- Mounts this project directory at /workspace, so scripts and outputs there persist.
- Starts in /opt/src/Simple for the bundled examples.
- Removes the temporary container when you exit.

Inside the container, run the original four-bar example:

    python sandbox/four_bar_linkage.py --display --horizon 1000

Open http://localhost:7000/static/ in your Windows browser and press Enter in the terminal when prompted. Ctrl+C stops playback; exit closes the container. Do not start a second MeshCat server: just run already starts it. Its log is /tmp/meshcat.log.

For your own scripts, use paths such as /workspace/my_experiment.py. Files saved elsewhere inside the container are temporary.

There is no separate work command: its persistent-files behavior is included in run. The clean command removes the image. Use just --list for commands; SIMPLE_IMAGE optionally changes the image name.

## Versions

- SIMPLE: 03d4784ed87b2b4986c74564d20ef5544b30936d.
- Pinocchio fork: 9092009db663d465398b22baef92fee2b869c4a6 from pin4, dated May 26, 2025.
- Python 3.11; GCC 13.4; CMake 3.31.8; Eigen 3.4.0.
- EigenPy 3.10.3; Coal 3.0.1 plus hpp-fcl 3.0.1 compatibility; Boost / Boost.Python 1.86.0.
- NumPy 2.2.6; urdfdom 4.0.1.
- Base image pinned by digest; submodules use the commits recorded upstream.

The full resolved Conda package list and source revisions are recorded inside the image under /opt/simple-build/. These diagnostic records do not lock every transitive package build.

Historical Pinocchio uses the separate hpp-fcl=3.0.1 compatibility package for Coal, which supplies legacy headers, the CMake configuration, and the hppfcl Python module. An early check verifies both before compilation.

## Cache and troubleshooting

Ordinary builds reuse completed layers. Visualization dependencies are installed after compilation, so adding or updating them preserves the Pinocchio and SIMPLE compilation layers when those caches are available. Source or core dependency changes invalidate the affected later layers. Do not use --no-cache for an ordinary retry.

The build uses two compiler processes. Reduce ARG BUILD_JOBS=2 to 1 if compilation runs out of memory.

The image provides the public forward simulator. MeshCat, Matplotlib, and typed-argument-parser (the tap import) are installed in the image. The run recipe starts the visualization server; no runtime package installation is needed. The nonpublic differentiable implementation and optional external robot assets are not included.

## References

- [SIMPLE source](https://github.com/Simple-Robotics/Simple)
- [Maintainer build guidance](https://github.com/Simple-Robotics/Simple/issues/3)
- [Pinned Pinocchio source](https://github.com/Simple-Robotics/pinocchio/tree/9092009db663d465398b22baef92fee2b869c4a6)
- [Later incompatible header reorganization](https://github.com/Simple-Robotics/pinocchio/commit/9affa767e30fe5d844dbff76dc5ccfe9297c3b1f)

