#!/usr/bin/env python3
"""Parse an existing MJCF XML file, modify it, and re-export.

Demonstrates parsing MJCF models from files or XML strings, querying
elements by type and name, modifying attributes programmatically, and
exporting the modified model.

Usage:
    python scripts/parse_and_modify.py
    python scripts/parse_and_modify.py --input model.xml --output-dir modified/
    python scripts/parse_and_modify.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.builders.model_builder import ModelBuilder
from src.composition.modifier import ModelModifier
from src.export.exporter import ModelExporter
from src.utils.inspection import inspect_model, print_model_tree

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# A sample MJCF XML string for demonstration when no input file is provided
SAMPLE_XML = """\
<mujoco model="sample_robot">
  <option gravity="0 0 -9.81" timestep="0.002"/>

  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.5 0.5 0.5 1"/>

    <body name="base" pos="0 0 0.5">
      <geom name="base_geom" type="box" size="0.1 0.1 0.1" rgba="0.3 0.3 0.8 1"/>
      <joint name="base_rotate" type="hinge" axis="0 0 1"/>

      <body name="upper_arm" pos="0 0 0.2">
        <geom name="upper_arm_geom" type="capsule" size="0.03 0.15" rgba="0.3 0.6 0.3 1"/>
        <joint name="shoulder" type="hinge" axis="0 1 0" range="-1.57 1.57"/>
        <site name="shoulder_site" pos="0 0 0"/>

        <body name="forearm" pos="0 0 0.3">
          <geom name="forearm_geom" type="capsule" size="0.025 0.12" rgba="0.6 0.3 0.3 1"/>
          <joint name="elbow" type="hinge" axis="0 1 0" range="-2.0 0"/>
          <site name="wrist_site" pos="0 0 0.24"/>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor name="base_motor" joint="base_rotate" gear="50"/>
    <motor name="shoulder_motor" joint="shoulder" gear="50"/>
    <motor name="elbow_motor" joint="elbow" gear="30"/>
  </actuator>
</mujoco>
"""


def run(args: argparse.Namespace) -> None:
    """Parse, modify, and export an MJCF model."""
    # Step 1: Parse the model
    if args.input:
        logger.info("Parsing model from file: %s", args.input)
        model = ModelBuilder.from_path(args.input)
    else:
        logger.info("Parsing sample model from XML string")
        model = ModelBuilder.from_xml_string(SAMPLE_XML)

    print("--- Original model ---")
    print_model_tree(model)
    info = inspect_model(model)
    print(f"Bodies: {info['bodies']}")
    print(f"Joints: {info['joints']}")
    print(f"Actuators: {info['actuators']}")

    # Step 2: Modify attributes
    modifier = ModelModifier(model)

    # Change colors of all geoms
    for geom in modifier.find_all("geom"):
        if geom.type != "plane":
            ModelModifier.set_attributes(geom, rgba=[0.9, 0.5, 0.1, 1.0])
            logger.info("Recolored geom '%s'", geom.name)

    # Increase joint damping
    modifier.set_all_joint_damping(1.0)

    # Adjust gravity
    modifier.set_gravity([0, 0, -3.71])  # Mars gravity
    modifier.set_timestep(0.001)

    print("\n--- Modified model ---")
    print_model_tree(model)

    # Step 3: Export
    exporter = ModelExporter(model)

    if args.output_dir:
        xml_path = exporter.to_directory(args.output_dir)
        print(f"\nExported modified model to: {xml_path}")
    else:
        xml_str = exporter.to_xml_string()
        print("\n--- Modified MJCF XML ---")
        print(xml_str)

    logger.info("Done.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input", type=str, default=None,
                        help="Path to input MJCF XML file (uses built-in sample if omitted)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for modified model")

    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
