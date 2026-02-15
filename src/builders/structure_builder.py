"""Build MJCF model structure by adding bodies, geoms, joints, and actuators.

This module implements Step 2 of the workflow: populating an empty RootElement
with a kinematic tree of bodies, geometry, joints, sites, actuators, and sensors.
"""

import logging
from typing import Any, Dict, List, Optional, Sequence, Union

from dm_control import mjcf
import numpy as np

logger = logging.getLogger(__name__)


class StructureBuilder:
    """Helpers for building MJCF model structure programmatically.

    Wraps the Element.add() API with convenience methods for common patterns
    like kinematic chains, visual/collision geometry, and actuator banks.

    Examples:
        >>> model = mjcf.RootElement(model="arm")
        >>> sb = StructureBuilder(model)
        >>> link1 = sb.add_body("link1", parent=model.worldbody, pos=[0, 0, 1])
        >>> sb.add_geom(link1, name="link1_visual", type="capsule",
        ...             size=[0.04, 0.2], rgba=[0.2, 0.6, 1, 1])
        >>> sb.add_joint(link1, name="joint1", type="hinge", axis=[0, 1, 0])
    """

    def __init__(self, model: mjcf.RootElement) -> None:
        """Initialize with a RootElement to build upon.

        Args:
            model: The MJCF RootElement to add structure to.
        """
        self.model = model

    def add_body(
        self,
        name: str,
        parent: Optional[Any] = None,
        pos: Optional[Sequence[float]] = None,
        quat: Optional[Sequence[float]] = None,
        **kwargs: Any,
    ) -> Any:
        """Add a body element to the model.

        Args:
            name: Name of the body.
            parent: Parent element (body or worldbody). Defaults to worldbody.
            pos: Position [x, y, z] relative to parent.
            quat: Orientation quaternion [w, x, y, z].
            **kwargs: Additional MJCF body attributes.

        Returns:
            The newly created body Element.
        """
        parent = parent or self.model.worldbody
        attrs: Dict[str, Any] = {"name": name}
        if pos is not None:
            attrs["pos"] = pos
        if quat is not None:
            attrs["quat"] = quat
        attrs.update(kwargs)

        body = parent.add("body", **attrs)
        logger.debug("Added body '%s' to parent '%s'", name, getattr(parent, "name", "worldbody"))
        return body

    def add_geom(
        self,
        parent: Any,
        name: str,
        type: str = "sphere",
        size: Optional[Sequence[float]] = None,
        rgba: Optional[Sequence[float]] = None,
        **kwargs: Any,
    ) -> Any:
        """Add a geometry element to a body.

        Args:
            parent: Parent body element.
            name: Name of the geom.
            type: Geom type (sphere, capsule, box, cylinder, ellipsoid, mesh, plane).
            size: Size parameters (interpretation depends on type).
            rgba: Color and transparency [r, g, b, a].
            **kwargs: Additional MJCF geom attributes.

        Returns:
            The newly created geom Element.
        """
        attrs: Dict[str, Any] = {"name": name, "type": type}
        if size is not None:
            attrs["size"] = size
        if rgba is not None:
            attrs["rgba"] = rgba
        attrs.update(kwargs)

        geom = parent.add("geom", **attrs)
        logger.debug("Added geom '%s' (type=%s) to '%s'", name, type, getattr(parent, "name", "?"))
        return geom

    def add_joint(
        self,
        parent: Any,
        name: str,
        type: str = "hinge",
        axis: Optional[Sequence[float]] = None,
        range: Optional[Sequence[float]] = None,
        **kwargs: Any,
    ) -> Any:
        """Add a joint element to a body.

        Args:
            parent: Parent body element.
            name: Name of the joint.
            type: Joint type (hinge, slide, ball, free).
            axis: Rotation/translation axis [x, y, z].
            range: Joint limits [lower, upper] in radians or meters.
            **kwargs: Additional MJCF joint attributes.

        Returns:
            The newly created joint Element.
        """
        attrs: Dict[str, Any] = {"name": name, "type": type}
        if axis is not None:
            attrs["axis"] = axis
        if range is not None:
            attrs["range"] = range
        attrs.update(kwargs)

        joint = parent.add("joint", **attrs)
        logger.debug("Added joint '%s' (type=%s) to '%s'", name, type, getattr(parent, "name", "?"))
        return joint

    def add_site(
        self,
        parent: Any,
        name: str,
        pos: Optional[Sequence[float]] = None,
        size: Optional[Sequence[float]] = None,
        **kwargs: Any,
    ) -> Any:
        """Add a site element to a body (useful as attachment points).

        Args:
            parent: Parent body element.
            name: Name of the site.
            pos: Position relative to parent body.
            size: Visual size of the site marker.
            **kwargs: Additional MJCF site attributes.

        Returns:
            The newly created site Element.
        """
        attrs: Dict[str, Any] = {"name": name}
        if pos is not None:
            attrs["pos"] = pos
        if size is not None:
            attrs["size"] = size
        attrs.update(kwargs)

        site = parent.add("site", **attrs)
        logger.debug("Added site '%s' to '%s'", name, getattr(parent, "name", "?"))
        return site

    def add_actuator(
        self,
        name: str,
        joint: Any,
        type: str = "motor",
        **kwargs: Any,
    ) -> Any:
        """Add an actuator to the model's actuator section.

        Args:
            name: Name of the actuator.
            joint: Joint element to actuate.
            type: Actuator type (motor, position, velocity).
            **kwargs: Additional MJCF actuator attributes (e.g., ctrlrange, gear).

        Returns:
            The newly created actuator Element.
        """
        actuator = self.model.actuator.add(type, name=name, joint=joint, **kwargs)
        logger.debug("Added %s actuator '%s'", type, name)
        return actuator

    def build_kinematic_chain(
        self,
        chain_spec: List[Dict[str, Any]],
        parent: Optional[Any] = None,
    ) -> List[Any]:
        """Build a chain of bodies connected by joints.

        Each entry in chain_spec describes one link with keys:
            - name (str): Body name.
            - pos (list): Position relative to parent.
            - geom (dict): Geom attributes (type, size, rgba, etc.).
            - joint (dict): Joint attributes (type, axis, range, etc.).
            - site (dict, optional): Site attributes for attachment points.

        Args:
            chain_spec: List of link specifications.
            parent: Starting parent body. Defaults to worldbody.

        Returns:
            List of created body elements in chain order.
        """
        parent = parent or self.model.worldbody
        bodies = []

        for spec in chain_spec:
            body = self.add_body(spec["name"], parent=parent, pos=spec.get("pos"))

            if "geom" in spec:
                geom_attrs = spec["geom"]
                self.add_geom(body, name=f"{spec['name']}_geom", **geom_attrs)

            if "joint" in spec:
                joint_attrs = spec["joint"]
                self.add_joint(body, name=f"{spec['name']}_joint", **joint_attrs)

            if "site" in spec:
                site_attrs = spec["site"]
                self.add_site(body, name=f"{spec['name']}_site", **site_attrs)

            bodies.append(body)
            parent = body

        logger.info(
            "Built kinematic chain with %d links: %s",
            len(bodies),
            [s["name"] for s in chain_spec],
        )
        return bodies
