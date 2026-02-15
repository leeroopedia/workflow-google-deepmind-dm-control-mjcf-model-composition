#!/usr/bin/env python3
"""Minimal example: create a model, attach a sub-model, and simulate.

This is the simplest possible demonstration of MJCF model composition.
"""

from dm_control import mjcf

# 1. Create a parent model with a body and attachment site
parent = mjcf.RootElement(model="parent")
parent.option.gravity = [0, 0, -9.81]
parent.worldbody.add("geom", name="floor", type="plane", size=[1, 1, 0.1])
box = parent.worldbody.add("body", name="box", pos=[0, 0, 0.5])
box.add("geom", name="box_geom", type="box", size=[0.1, 0.1, 0.1])
box.add("joint", name="box_free", type="free")
box.add("site", name="top", pos=[0, 0, 0.1])

# 2. Create a child model (a sphere on a hinge)
child = mjcf.RootElement(model="pendulum")
ball = child.worldbody.add("body", name="ball", pos=[0, 0, -0.2])
ball.add("geom", name="ball_geom", type="sphere", size=[0.05], rgba=[1, 0, 0, 1])
ball.add("joint", name="swing", type="hinge", axis=[0, 1, 0])

# 3. Attach child to parent at the "top" site
site = parent.find("site", "top")
attachment_frame = site.attach(child)

# 4. Compile and simulate
physics = mjcf.Physics.from_mjcf_model(parent)
print(f"Model compiled: {physics.model.nbody} bodies, {physics.model.njnt} joints")

for step in range(500):
    physics.step()

print(f"Simulated 500 steps, final time = {physics.data.time:.3f}s")

# 5. Print the composed XML
print("\n--- Composed MJCF ---")
print(parent.to_xml_string(precision=3))
