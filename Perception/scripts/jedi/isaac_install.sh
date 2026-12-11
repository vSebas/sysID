#!/bin/bash
export UV_CACHE_DIR=/data/franka/sebasmp/uv_cache UV_PYTHON_INSTALL_DIR=/data/franka/sebasmp/uv_python TMPDIR=/data/franka/sebasmp/tmp
cd /data/franka/sebasmp
~/.local/bin/uv venv isaac_env --python 3.11
~/.local/bin/uv pip install --python isaac_env/bin/python "isaacsim[all,extscache]==5.1.0" mujoco --extra-index-url https://pypi.nvidia.com
echo "EXIT $?"
du -sh isaac_env
