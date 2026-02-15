#!/usr/bin/env python3
"""Compose multiple MJCF models into a single physics simulation.

Demonstrates the full MJCF Model Composition workflow:
  1. Create arm and gripper models from scratch
  2. Build kinematic structure for each
  3. Attach gripper to arm via site-based composition
  4. Modify attributes of the composed model
  5. Compile to a MuJoCo Physics simulation
  6. Export the composed model

Usage:
    python scripts/compose_models.py
    python scripts/compose_models.py --export-dir output --export-format zip
    python scripts/compose_models.py --n-links 5 --link-length 0.25
    python scripts/compose_models.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.builders.model_builder import ModelBuilder
from src.builders.structure_builder import StructureBuilder
from src.composition.composer import ModelComposer
from src.composition.modifier import ModelModifier
from src.export.exporter import ModelExporter
from src.utils.inspection import inspect_model, print_model_tree, print_xml
from src.utils.physics_compiler import PhysicsCompiler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def build_arm_model(
    name: str = "arm",
    n_links: int = 3,
    link_length: float = 0.3,
    link_radius: float = 0.04,
    joint_damping: float = 0.5,
) -> "mjcf.RootElement":
    """Build a simple articulated arm model from scratch.

    Creates a kinematic chain of cylindrical links connected by hinge joints,
    with an attachment site at the end effector.

    Args:
        name: Model name.
        n_links: Number of links in the arm.
        link_length: Length of each link in meters.
        link_radius: Radius of each link in meters.
        joint_damping: Damping coefficient for each joint.

    Returns:
        A RootElement representing the arm model.
    """
    from dm_control import mjcf

    model = ModelBuilder.create_empty(name)

    # Configure simulation defaults
    model.option.gravity = [0, 0, -9.81]
    model.option.timestep = 0.002

    # Add a ground plane
    model.worldbody.add("geom", name="ground", type="plane",
                        size=[1, 1, 0.1], rgba=[0.4, 0.4, 0.4, 1])

    # Build kinematic chain
    sb = StructureBuilder(model)
    chain_spec = []
    for i in range(n_links):
        link = {
            "name": f"link_{i}",
            "pos": [0, 0, link_length] if i > 0 else [0, 0, 0.1],
            "geom": {
                "type": "capsule",
                "size": [link_radius, link_length / 2],
                "rgba": [0.2, 0.4 + 0.2 * (i / max(n_links - 1, 1)), 0.8, 1],
            },
            "joint": {
                "type": "hinge",
                "axis": [0, 1, 0] if i % 2 == 0 else [1, 0, 0],
                "range": [-1.57, 1.57],
                "damping": joint_damping,
            },
        }
        # Add attachment site on the last link
        if i == n_links - 1:
            link["site"] = {
                "name": "end_effector",
                "pos": [0, 0, link_length / 2],
                "size": [0.01],
            }
        chain_spec.append(link)

    bodies = sb.build_kinematic_chain(chain_spec)

    # Add motor actuators for each joint
    for i, body in enumerate(bodies):
        joint = model.find("joint", f"link_{i}_joint")
        sb.add_actuator(f"motor_{i}", joint, type="motor", gear=[1])

    logger.info("Built arm model '%s' with %d links", name, n_links)
    return model


def build_gripper_model(
    name: str = "gripper",
    finger_length: float = 0.1,
    finger_radius: float = 0.02,
    finger_range: tuple = (-0.05, 0.05),
) -> "mjcf.RootElement":
    """Build a simple two-finger parallel gripper model.

    Creates a gripper with two fingers that slide open and closed,
    suitable for attachment to a robot arm.

    Args:
        name: Model name.
        finger_length: Length of each finger.
        finger_radius: Radius of each finger.
        finger_range: Slide joint range [min, max] in meters.

    Returns:
        A RootElement representing the gripper model.
    """
    from dm_control import mjcf

    model = ModelBuilder.create_empty(name)
    sb = StructureBuilder(model)

    # Gripper base
    base = sb.add_body("gripper_base", pos=[0, 0, 0])
    sb.add_geom(base, "base_geom", type="box",
                size=[0.03, 0.02, 0.01], rgba=[0.6, 0.6, 0.6, 1])

    # Left finger
    left = sb.add_body("left_finger", parent=base, pos=[-0.02, 0, -0.01])
    sb.add_geom(left, "left_finger_geom", type="capsule",
                size=[finger_radius, finger_length / 2],
                rgba=[0.8, 0.2, 0.2, 1])
    left_joint = sb.add_joint(left, "left_slide", type="slide",
                              axis=[1, 0, 0], range=list(finger_range))

    # Right finger
    right = sb.add_body("right_finger", parent=base, pos=[0.02, 0, -0.01])
    sb.add_geom(right, "right_finger_geom", type="capsule",
                size=[finger_radius, finger_length / 2],
                rgba=[0.8, 0.2, 0.2, 1])
    right_joint = sb.add_joint(right, "right_slide", type="slide",
                               axis=[1, 0, 0], range=list(finger_range))

    # Add actuators for finger control
    sb.add_actuator("left_finger_motor", left_joint, type="position")
    sb.add_actuator("right_finger_motor", right_joint, type="position")

    logger.info("Built gripper model '%s'", name)
    return model


def run_workflow(args: argparse.Namespace) -> None:
    """Execute the full MJCF Model Composition workflow."""
    # Step 1: Create models
    logger.info("=" * 60)
    logger.info("Step 1: Creating MJCF models")
    logger.info("=" * 60)

    arm = build_arm_model(
        n_links=args.n_links,
        link_length=args.link_length,
        link_radius=args.link_radius,
        joint_damping=args.joint_damping,
    )
    gripper = build_gripper_model(
        finger_length=args.finger_length,
        finger_radius=args.finger_radius,
    )

    print("\n--- Arm model structure ---")
    print_model_tree(arm)
    print("\n--- Gripper model structure ---")
    print_model_tree(gripper)

    # Step 2: Inspect models before composition
    logger.info("=" * 60)
    logger.info("Step 2: Inspecting individual models")
    logger.info("=" * 60)

    arm_info = inspect_model(arm)
    gripper_info = inspect_model(gripper)

    print(f"\nArm:     {len(arm_info['bodies'])} bodies, "
          f"{len(arm_info['joints'])} joints, "
          f"{len(arm_info['actuators'])} actuators")
    print(f"Gripper: {len(gripper_info['bodies'])} bodies, "
          f"{len(gripper_info['joints'])} joints, "
          f"{len(gripper_info['actuators'])} actuators")

    # Step 3: Compose models
    logger.info("=" * 60)
    logger.info("Step 3: Composing arm + gripper via site attachment")
    logger.info("=" * 60)

    composer = ModelComposer(arm)
    frame = composer.attach(gripper, f"link_{args.n_links - 1}_site")

    print("\n--- Composed model structure ---")
    print_model_tree(arm)

    composed_info = inspect_model(arm)
    print(f"\nComposed: {len(composed_info['bodies'])} bodies, "
          f"{len(composed_info['joints'])} joints, "
          f"{len(composed_info['actuators'])} actuators")

    # Step 4: Modify the composed model
    logger.info("=" * 60)
    logger.info("Step 4: Modifying composed model")
    logger.info("=" * 60)

    modifier = ModelModifier(arm)
    modifier.set_gravity([0, 0, -9.81])
    modifier.set_timestep(0.002)

    # Step 5: Compile to physics
    logger.info("=" * 60)
    logger.info("Step 5: Compiling to MuJoCo Physics")
    logger.info("=" * 60)

    physics = PhysicsCompiler.compile(arm)
    state = PhysicsCompiler.get_state_summary(physics)
    print(f"\nPhysics compiled: {state['nbody']} bodies, "
          f"{state['ngeom']} geoms, {state['njnt']} joints, "
          f"{state['nu']} actuators, nq={state['nq']}, nv={state['nv']}")

    # Run a few simulation steps
    PhysicsCompiler.step(physics, n_steps=100)
    print(f"Simulated 100 steps, time = {physics.data.time:.4f}s")

    # Step 6: Export
    logger.info("=" * 60)
    logger.info("Step 6: Exporting composed model")
    logger.info("=" * 60)

    if args.export_dir:
        exporter = ModelExporter(arm)

        if args.export_format == "xml":
            xml_str = exporter.to_xml_string(precision=args.precision)
            out_path = Path(args.export_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            xml_file = out_path / f"{arm.model}.xml"
            xml_file.write_text(xml_str)
            print(f"\nExported XML to: {xml_file}")

        elif args.export_format == "zip":
            zip_path = exporter.to_zip(args.export_dir, precision=args.precision)
            print(f"\nExported zip to: {zip_path}")

        else:  # directory
            xml_path = exporter.to_directory(args.export_dir, precision=args.precision)
            print(f"\nExported to directory: {xml_path.parent}")

    # Print final XML for inspection
    if args.print_xml:
        print("\n--- Final MJCF XML ---")
        print(print_xml(arm, precision=args.precision))

    logger.info("Workflow completed successfully!")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Arm parameters
    parser.add_argument("--n-links", type=int, default=3,
                        help="Number of arm links (default: 3)")
    parser.add_argument("--link-length", type=float, default=0.3,
                        help="Length of each arm link in meters (default: 0.3)")
    parser.add_argument("--link-radius", type=float, default=0.04,
                        help="Radius of each arm link in meters (default: 0.04)")
    parser.add_argument("--joint-damping", type=float, default=0.5,
                        help="Joint damping coefficient (default: 0.5)")

    # Gripper parameters
    parser.add_argument("--finger-length", type=float, default=0.1,
                        help="Gripper finger length in meters (default: 0.1)")
    parser.add_argument("--finger-radius", type=float, default=0.02,
                        help="Gripper finger radius in meters (default: 0.02)")

    # Export options
    parser.add_argument("--export-dir", type=str, default="output",
                        help="Output directory for export (default: output)")
    parser.add_argument("--export-format", type=str, default="directory",
                        choices=["directory", "zip", "xml"],
                        help="Export format (default: directory)")
    parser.add_argument("--precision", type=int, default=5,
                        help="Float precision in exported XML (default: 5)")

    # Display options
    parser.add_argument("--print-xml", action="store_true",
                        help="Print the final MJCF XML to stdout")

    args = parser.parse_args()
    run_workflow(args)


if __name__ == "__main__":
    main()
