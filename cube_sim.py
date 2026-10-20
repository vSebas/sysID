import time

import meshcat
import numpy as np
import pinocchio as pin
import coal
import simple
from pinocchio.visualize import MeshcatVisualizer

side = 0.10  # metres
mass = 1.0   # kg

model = pin.Model()
geometry = pin.GeometryModel()
# A body needs both. Its collision shape determines where it touches other objects; its mass and inertia determine how it responds.

joint_index = 0

# A free-flying body: three translation and three rotation degrees of freedom.
joint = model.addJoint(
    joint_index, pin.JointModelFreeFlyer(), pin.SE3.Identity(), "cube_joint"
)

# Uniform solid cube, with its centre of mass at the joint origin.
# This attaches a rigid body’s inertial properties to the joint.
model.appendBodyToJoint(
    joint,
    pin.Inertia.FromBox(mass, side, side, side),
    pin.SE3.Identity(),
)

cube = pin.GeometryObject(
    "cube", joint, pin.SE3.Identity(),
    coal.Box(side, side, side) # creates the collision shape. Its arguments are full side lengths, not half-extents
)
cube_id = geometry.addGeometryObject(cube)

# Stationary floor at z = 0, attached to the world joint.
# - Normal: upward, [0, 0, 1].
# - Plane offset: zero.
# - Solid region: below the plane.
floor = pin.GeometryObject(
    "floor",
    0,
    pin.SE3.Identity(),
    coal.Halfspace(np.array([0.0, 0.0, 1.0]), 0.0),
)
floor_id = geometry.addGeometryObject(floor)

# Explicitly enable collision checks between cube and floor
geometry.addCollisionPair(pin.CollisionPair(cube_id, floor_id))

# Visual geometry, what meshcat display
# The visible floor is:
# coal.Box(2.0, 2.0, 0.02)
# Its centre is at z = -0.01, so its top surface lies at z = 0.
# The physical floor remains infinite. This two-metre square is simply its visible representation.

visual_geometry = pin.GeometryModel()
cube.meshColor = np.array([0.95, 0.35, 0.10, 1.0])
visual_geometry.addGeometryObject(cube)
floor_visual = pin.GeometryObject(
    "floor", 0, pin.SE3(np.eye(3), np.array([0.0, 0.0, -0.01])),
    coal.Box(2.0, 2.0, 0.02),
)
floor_visual.meshColor = np.array([0.65, 0.68, 0.72, 1.0])
visual_geometry.addGeometryObject(floor_visual)

# connect to MeshCat server
viewer = meshcat.Visualizer(zmq_url="tcp://127.0.0.1:6000")
viewer.delete()
visualizer = MeshcatVisualizer(model, pin.GeometryModel(), visual_geometry)
visualizer.initViewer(viewer=viewer, open=False, loadModel=True)
# Use the standard MeshCat camera interface supported by this image.
viewer["/Cameras/default/rotated/<object>"].set_property("zoom", 3.0)

# Creating the simulator
sim = simple.Simulator(model, geometry)
# This allows up to four contact points for the cube–floor pair. Multiple contact points help represent contact across a flat face.
sim.constraints_problem.setMaxNumberOfContactsPerCollisionPair(4)

# Initial state and applied forces
"""
The neutral configuration has zero translation and identity orientation. Setting q[2] = 0.5 places the cube centre 50 cm above the floor. Its bottom initially sits at 45 cm.
v = np.zeros(model.nv)
tau = np.zeros(model.nv)
model.nv is six:
v = [linear velocity, angular velocity]
The cube initially has no motion. Pinocchio expresses free-flyer velocities in the body’s local frame.
tau contains generalized applied forces—three force and three torque components here. Zero means no explicitly applied force or torque. Gravity and contact forces still act. Pinocchio’s default model includes downward gravity.
"""

# q = [x, y, z, quaternion_x, quaternion_y, quaternion_z, quaternion_w]
q = pin.neutral(model)
q[2] = 0.5  # cube centre starts 50 cm above the floor
v = np.zeros(model.nv)
tau = np.zeros(model.nv)  # no applied generalized forces
tau[0] = 2
# tau[3] = 0.3

visualizer.display(q)
trajectory = [q.copy()]

dt = 0.001
for _ in range(2000):  # two simulated seconds
    sim.step(q, v, tau, dt)
    q = sim.qnew.copy()
    v = sim.vnew.copy()
    trajectory.append(q.copy())

print("Final cube position:", q[:3])

# Simulate at 1 kHz and display the recorded trajectory at approximately 60 fps.
fps = 60.0
stride = max(1, round(1.0 / (fps * dt)))
frame_steps = list(range(0, len(trajectory), stride))
if frame_steps[-1] != len(trajectory) - 1:
    frame_steps.append(len(trajectory) - 1)

print("MeshCat: http://localhost:7000/static/")
try:
    input("Open MeshCat, then press Enter to replay (Ctrl+C to stop). ")
    print("Playing cube drop in a loop.", flush=True)
    while True:
        started = time.perf_counter()
        for step in frame_steps:
            delay = started + step * dt - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            visualizer.display(trajectory[step])
        time.sleep(0.5)
except KeyboardInterrupt:
    print("\nStopped playback.")
