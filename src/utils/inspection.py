"""Inspection utilities for examining MJCF model structure.

Helpers for printing and summarizing the contents of an MJCF model,
useful for debugging and verification.
"""

import logging
from typing import Any, Dict, List

from dm_control import mjcf

logger = logging.getLogger(__name__)


def inspect_model(model: mjcf.RootElement) -> Dict[str, Any]:
    """Produce a structural summary of an MJCF model.

    Args:
        model: The MJCF RootElement to inspect.

    Returns:
        Dictionary containing model structure information:
            - model_name: Name of the model.
            - bodies: List of body names.
            - geoms: List of geom names.
            - joints: List of joint names.
            - sites: List of site names.
            - actuators: List of actuator names.
            - sensors: List of sensor names.
    """
    summary = {
        "model_name": model.model,
        "bodies": [b.name for b in model.find_all("body") if b.name],
        "geoms": [g.name for g in model.find_all("geom") if g.name],
        "joints": [j.name for j in model.find_all("joint") if j.name],
        "sites": [s.name for s in model.find_all("site") if s.name],
        "actuators": _get_actuator_names(model),
        "sensors": _get_sensor_names(model),
    }

    logger.info("Model '%s': %d bodies, %d geoms, %d joints, %d sites, %d actuators",
                summary["model_name"],
                len(summary["bodies"]),
                len(summary["geoms"]),
                len(summary["joints"]),
                len(summary["sites"]),
                len(summary["actuators"]))

    return summary


def print_model_tree(model: mjcf.RootElement, indent: int = 0) -> None:
    """Print the body hierarchy of an MJCF model.

    Args:
        model: The MJCF RootElement to print.
        indent: Starting indentation level.
    """
    _print_body_tree(model.worldbody, indent)


def print_xml(model: mjcf.RootElement, precision: int = 5) -> str:
    """Generate and return the XML string for an MJCF model.

    Args:
        model: The MJCF RootElement to serialize.
        precision: Float precision in the output XML.

    Returns:
        The XML string representation.
    """
    xml_str = model.to_xml_string(precision=precision)
    return xml_str


def _print_body_tree(element: Any, indent: int = 0) -> None:
    """Recursively print the body tree with geoms, joints, and sites."""
    prefix = "  " * indent
    name = getattr(element, "name", None) or "(unnamed)"
    tag = getattr(element, "tag", "element")
    print(f"{prefix}{tag}: {name}")

    # Print child geoms
    try:
        for geom in element.geom:
            geom_name = geom.name or "(unnamed)"
            print(f"{prefix}  geom: {geom_name} [type={geom.type}]")
    except (AttributeError, TypeError):
        pass

    # Print child joints
    try:
        for joint in element.joint:
            joint_name = joint.name or "(unnamed)"
            print(f"{prefix}  joint: {joint_name} [type={joint.type}]")
    except (AttributeError, TypeError):
        pass

    # Print child sites
    try:
        for site in element.site:
            site_name = site.name or "(unnamed)"
            print(f"{prefix}  site: {site_name}")
    except (AttributeError, TypeError):
        pass

    # Recurse into child bodies
    try:
        for body in element.body:
            _print_body_tree(body, indent + 1)
    except (AttributeError, TypeError):
        pass


def _get_actuator_names(model: mjcf.RootElement) -> List[str]:
    """Extract actuator names from all actuator types."""
    names = []
    try:
        for child in model.actuator.all_children():
            if hasattr(child, "name") and child.name:
                names.append(child.name)
    except (AttributeError, TypeError):
        pass
    return names


def _get_sensor_names(model: mjcf.RootElement) -> List[str]:
    """Extract sensor names from all sensor types."""
    names = []
    try:
        for child in model.sensor.all_children():
            if hasattr(child, "name") and child.name:
                names.append(child.name)
    except (AttributeError, TypeError):
        pass
    return names
