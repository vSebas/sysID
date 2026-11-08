# Unofficial, research-oriented Docker build for Simple-Robotics/Simple.
# Target: Linux amd64 via Docker Desktop + WSL2 on Windows.
FROM condaforge/miniforge3@sha256:f752860f77bd417aa4db35be3d2e906fdb740fb80f40755ed651fff9e8873aad
SHELL ["/bin/bash", "-e", "-o", "pipefail", "-c"]
RUN apt-get update && \
    apt-get install -y --no-install-recommends git ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Version set checked with conda create --dry-run. Keep one Boost/Python ABI.
# Do not install conda's pinocchio: SIMPLE requires the fork below.
RUN conda create -y -n simple --override-channels --strict-channel-priority -c conda-forge \
    python=3.11 cmake=3.31.8 ninja=1.13.2 gxx_linux-64=13.4 pkg-config=0.29.2 \
    eigen=3.4.0 eigenpy=3.10.3 coal=3.0.1 hpp-fcl=3.0.1 \
    libboost-devel=1.86.0 libboost-python-devel=1.86.0 \
    urdfdom=4.0.1 urdfdom_headers=1.1.2 console_bridge=1.0.2 \
    numpy=2.2.6 pip && \
    conda clean -afy
ENV CONDA_PREFIX=/opt/conda/envs/simple
ENV PATH=/opt/conda/envs/simple/bin:${PATH}
ENV CMAKE_PREFIX_PATH=/opt/conda/envs/simple
ENV LD_LIBRARY_PATH=/opt/conda/envs/simple/lib

# conda-forge ships legacy Python/C++ compatibility files in hpp-fcl separately.
RUN python -c 'import sys, eigenpy, coal, hppfcl; assert sys.prefix == "/opt/conda/envs/simple", sys.prefix' && \
    test -f "$CONDA_PREFIX/lib/cmake/hpp-fcl/hpp-fclConfig.cmake"

RUN apt-get update && \
    apt-get install -y --no-install-recommends binutils && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /opt/src
# Release-day Pinocchio snapshot with SIMPLE's dt/preconditioner solver API.
ARG PINOCCHIO_COMMIT=9092009db663d465398b22baef92fee2b869c4a6

RUN git init -q pinocchio && \
    git -C pinocchio remote add origin https://github.com/Simple-Robotics/pinocchio.git && \
    git -C pinocchio fetch --depth 1 origin "$PINOCCHIO_COMMIT" && \
    git -C pinocchio checkout --detach FETCH_HEAD && \
    test "$(git -C pinocchio rev-parse HEAD)" = "$PINOCCHIO_COMMIT" && \
    git -C pinocchio submodule update --init --depth 1 cmake

# Detect the incompatible newer contact API before spending time compiling.
RUN test -f pinocchio/include/pinocchio/algorithm/delassus-operator-base.hpp && \
    test -f pinocchio/include/pinocchio/algorithm/contact-info.hpp && \
    test -f pinocchio/include/pinocchio/utils/reference.hpp && \
    grep -q 'const Scalar dt,' pinocchio/include/pinocchio/algorithm/admm-solver.hpp && \
    grep -q 'preconditioner = boost::none' pinocchio/include/pinocchio/algorithm/admm-solver.hpp && \
    mkdir -p /opt/simple-build && \
    conda list -n simple --explicit > /opt/simple-build/conda-linux-64.explicit && \
    printf 'pinocchio %s\n' "$PINOCCHIO_COMMIT" \
      > /opt/simple-build/source-revisions.txt

ARG BUILD_JOBS=2

# The pinned jrl-cmakemodules probes `CMAKE_LINKER -v` to select shared-library
# flags; make the linker explicit so that probe does not receive an empty result.
# This is a workaround for the CMake configure error in shared-library.cmake.
RUN /usr/bin/ld -v

# Compile and install the fork before compiling SIMPLE.
RUN source /opt/conda/etc/profile.d/conda.sh && conda activate simple && \
    cmake -S /opt/src/pinocchio -B /opt/src/pinocchio/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_STANDARD=17 \
      -DCMAKE_LINKER=/usr/bin/ld \
      -DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX" \
      -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" \
      -DPYTHON_EXECUTABLE="$CONDA_PREFIX/bin/python" \
      -DBUILD_WITH_COLLISION_SUPPORT=ON \
      -DBUILD_WITH_URDF_SUPPORT=ON \
      -DBUILD_PYTHON_INTERFACE=ON \
      -DBUILD_TESTING=OFF \
      -DBUILD_BENCHMARK=OFF \
      -DBUILD_UTILS=OFF \
      -DINSTALL_DOCUMENTATION=OFF && \
    cmake --build /opt/src/pinocchio/build --parallel "$BUILD_JOBS" && \
    cmake --install /opt/src/pinocchio/build

RUN python -c 'import pinocchio as pin; assert pin.__file__.startswith("/opt/conda/envs/simple/"), pin.__file__; print("Pinocchio:", pin.__file__)' && \
    test -f "$CONDA_PREFIX/include/pinocchio/algorithm/delassus-operator-base.hpp"

# Fetch SIMPLE after Pinocchio is installed so SIMPLE changes preserve its cache.
ARG SIMPLE_COMMIT=03d4784ed87b2b4986c74564d20ef5544b30936d

RUN git init -q Simple && \
    git -C Simple remote add origin https://github.com/Simple-Robotics/Simple.git && \
    git -C Simple fetch --depth 1 origin "$SIMPLE_COMMIT" && \
    git -C Simple checkout --detach FETCH_HEAD && \
    test "$(git -C Simple rev-parse HEAD)" = "$SIMPLE_COMMIT" && \
    git -C Simple submodule update --init --depth 1 cmake && \
    printf 'simple %s\n' "$SIMPLE_COMMIT" >> /opt/simple-build/source-revisions.txt

# The pinned sources and Boost 1.86 need no source patches.
RUN source /opt/conda/etc/profile.d/conda.sh && conda activate simple && \
    cmake -S /opt/src/Simple -B /opt/src/Simple/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_STANDARD=17 \
      -DCMAKE_LINKER=/usr/bin/ld \
      -DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX" \
      -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" \
      -DPYTHON_EXECUTABLE="$CONDA_PREFIX/bin/python" \
      -DBUILD_PYTHON_INTERFACE=ON \
      -DSIMPLE_USE_DIFFCOAL=OFF \
      -DBUILD_TESTING=OFF \
      -DBUILD_BENCHMARK=OFF \
      -DINSTALL_DOCUMENTATION=OFF && \
    cmake --build /opt/src/Simple/build --parallel "$BUILD_JOBS" && \
    cmake --install /opt/src/Simple/build
    
WORKDIR /opt/src/Simple
# Load the bindings and exercise construction plus one forward simulation step.
RUN python -c 'import numpy as np, pinocchio as pin, simple; assert simple.__file__.startswith("/opt/conda/envs/simple/"), simple.__file__; model = pin.buildSampleModelManipulator(); geom = pin.buildSampleGeometryModelManipulator(model); sim = simple.Simulator(model, geom); sim.step(pin.neutral(model), np.zeros(model.nv), np.zeros(model.nv), 0.001); assert np.isfinite(sim.qnew).all() and np.isfinite(sim.vnew).all(); print("SIMPLE forward-step smoke check passed:", simple.__file__)'
# Python runtime dependencies belong in the image, after compiled layers.
RUN python -m pip install --no-cache-dir --only-binary=:all: meshcat matplotlib typed-argument-parser PyYAML mujoco==3.16.0 scikit-optimize==0.10.2 scikit-learn==1.5.2 cma==4.5.0 DFO-LS==1.6.5 pybads==1.5.1 PyNomadBBO==4.6.0 emcee==3.1.6 h5py==3.14.0 && \
    python -c 'import numpy as np, pinocchio, simple, meshcat, matplotlib, tap, mujoco, skopt, cma, dfols, pybads, PyNomad, emcee, h5py; from pinocchio.visualize import MeshcatVisualizer; assert np.__version__ == "2.2.6", np.__version__; print("Visualization imports passed")' && \
    python -m pip freeze > /opt/simple-build/python-packages.txt

# Miniforge's interactive bash startup activates base; select SIMPLE afterward.
RUN printf '\n# Default environment for interactive SIMPLE sessions.\nsource /opt/conda/etc/profile.d/conda.sh\nconda activate simple\n' >> /root/.bashrc

EXPOSE 7000
WORKDIR /workspace/SysID/scripts
CMD ["/bin/bash"]
