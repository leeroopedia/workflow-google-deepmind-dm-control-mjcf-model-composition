#!/usr/bin/env python3
"""Compose multiple models into a complex scene.

Demonstrates advanced composition: attaching multiple child models to
different sites on a parent, using copies for repeated sub-models, and
building a multi-body scene from reusable components.

Usage:
    python scripts/multi_model_composition.py
    python scripts/multi_model_composition.py --n-arms 4
    python scripts/multi_model_composition.py --export-dir output/scene
    python scripts/multi_model_composition.py --help
"""

import argparse
import copy
import logging
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dm_control import mjcf

from src.builders.model_builder import ModelBuilder
from src.builders.structure_builder import StructureBuilder
from src.composition.composer import ModelComposer
from src.composition.modifier import ModelModifier
from src.export.exporter import ModelExporter
from src.utils.inspection import inspect_model, print_model_tree
from src.utils.physics_compiler import PhysicsCompiler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def build_platform(n_arms: int) -> mjcf.RootElement:
    """Build a platform with attachment sites arranged in a circle.

    Args:
        n_arms: Number of attachment sites to place around the platform.

    Returns:
        RootElement for the platform with named sites.
    """
    model = ModelBuilder.create_empty("platform")
    model.option.gravity = [0, 0, -9.81]

    sb = StructureBuilder(model)

    # Ground plane
    model.worldbody.add("geom", name="floor", type="plane",
                        size=[3, 3, 0.1], rgba=[0.3, 0.3, 0.3, 1])

    # Central platform body
    platform = sb.add_body("platform_base", pos=[0, 0, 0.5])
    sb.add_geom(platform, "platform_geom", type="cylinder",
                size=[0.5, 0.05], rgba=[0.5, 0.5, 0.5, 1])

    # Add attachment sites around the perimeter
    radius = 0.4
    for i in range(n_arms):
        angle = 2 * math.pi * i / n_arms
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        sb.add_site(
            platform,
            name=f"mount_{i}",
            pos=[x, y, 0.05],
            size=[0.015],
            rgba=[1, 0, 0, 0.5],
        )

    logger.info("Built platform with %d mount sites", n_arms)
    return model


def build_simple_arm(name: str = "arm") -> mjcf.RootElement:
    """Build a simple 2-link arm for attachment to a platform.

    Args:
        name: Model name.

    Returns:
        RootElement for the arm.
    """
    model = ModelBuilder.create_empty(name)
    sb = StructureBuilder(model)

    chain = [
        {
            "name": "upper",
            "pos": [0, 0, 0],
            "geom": {"type": "capsule", "size": [0.02, 0.1], "rgba": [0.2, 0.6, 0.9, 1]},
            "joint": {"type": "hinge", "axis": [0, 1, 0], "range": [-1.0, 1.0]},
        },
        {
            "name": "lower",
            "pos": [0, 0, 0.2],
            "geom": {"type": "capsule", "size": [0.015, 0.08], "rgba": [0.9, 0.6, 0.2, 1]},
            "joint": {"type": "hinge", "axis": [1, 0, 0], "range": [-1.5, 0.5]},
            "site": {"name": "tip", "pos": [0, 0, 0.08], "size": [0.01]},
        },
    ]
    sb.build_kinematic_chain(chain)

    # Add actuators
    for link_name in ["upper", "lower"]:
        joint = model.find("joint", f"{link_name}_joint")
        sb.add_actuator(f"{link_name}_motor", joint, type="motor", gear=[1])

    return model


def run(args: argparse.Namespace) -> None:
    """Build a multi-arm platform scene."""
    n_arms = args.n_arms

    # Step 1: Build component models
    logger.info("Building platform with %d arms", n_arms)
    platform = build_platform(n_arms)
    arm_template = build_simple_arm("arm")

    print(f"--- Platform ({n_arms} mount sites) ---")
    print_model_tree(platform)
    print("\n--- Arm template ---")
    print_model_tree(arm_template)

    # Step 2: Attach arm copies to each mount site
    composer = ModelComposer(platform)
    colors = [
        [0.9, 0.2, 0.2, 1],
        [0.2, 0.9, 0.2, 1],
        [0.2, 0.2, 0.9, 1],
        [0.9, 0.9, 0.2, 1],
        [0.9, 0.2, 0.9, 1],
        [0.2, 0.9, 0.9, 1],
    ]

    for i in range(n_arms):
        arm_copy = copy.copy(arm_template)
        arm_copy.model = f"arm_{i}"

        # Give each arm a distinct color
        color = colors[i % len(colors)]
        for geom in arm_copy.find_all("geom"):
            geom.rgba = color

        composer.attach(arm_copy, f"mount_{i}")

    print("\n--- Composed scene ---")
    print_model_tree(platform)

    info = inspect_model(platform)
    print(f"\nScene totals: {len(info['bodies'])} bodies, "
          f"{len(info['joints'])} joints, "
          f"{len(info['actuators'])} actuators")

    # Step 3: Compile and simulate
    physics = PhysicsCompiler.compile(platform)
    state = PhysicsCompiler.get_state_summary(physics)
    print(f"\nPhysics: nq={state['nq']}, nv={state['nv']}, "
          f"nu={state['nu']}, nbody={state['nbody']}")

    PhysicsCompiler.step(physics, n_steps=200)
    print(f"Simulated 200 steps, time = {physics.data.time:.4f}s")

    # Step 4: Export
    if args.export_dir:
        exporter = ModelExporter(platform)
        xml_path = exporter.to_directory(args.export_dir)
        print(f"\nExported composed scene to: {xml_path.parent}")

    logger.info("Multi-model composition complete!")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--n-arms", type=int, default=4,
                        help="Number of arms to place around the platform (default: 4)")
    parser.add_argument("--export-dir", type=str, default=None,
                        help="Output directory for export")

    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
