# SIMPLE development in WSL2 / Docker.
image := env_var_or_default("SIMPLE_IMAGE", "simple-robotics")

# List commands
default:
    @just --list

# Build the image
build:
    docker build --progress=plain -t "{{image}}" .

# Open SIMPLE with MeshCat; project files persist at /workspace
run:
    @echo "MeshCat: http://localhost:7000/static/ | Project: /workspace"
    docker run --rm -it -p 127.0.0.1:7000:7000 -v "{{justfile_directory()}}:/workspace" "{{image}}" bash -ic 'meshcat-server --zmq-url tcp://127.0.0.1:6000 >/tmp/meshcat.log 2>&1 & exec bash -i'

# Remove the image
clean:
    docker image rm "{{image}}"
