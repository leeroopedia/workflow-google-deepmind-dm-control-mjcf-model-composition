"""Modify and parameterize MJCF model elements.

This module implements Step 4 of the workflow: querying and modifying
element attributes in a composed model, enabling parametric model generation.
"""

import logging
from typing import Any, Dict, List, Optional, Sequence, Union

from dm_control import mjcf
import numpy as np

logger = logging.getLogger(__name__)


class ModelModifier:
    """Query and modify attributes of elements in an MJCF model.

    Provides a convenient interface for finding elements by type/name and
    modifying their attributes, supporting parametric model generation.

    Examples:
        >>> modifier = ModelModifier(model)
        >>> geom = modifier.find("geom", "arm_visual")
        >>> modifier.set_attributes(geom, rgba=[1, 0, 0, 1], size=[0.05])
        >>> all_joints = modifier.find_all("joint")
    """

    def __init__(self, model: mjcf.RootElement) -> None:
        """Initialize with the model to modify.

        Args:
            model: The MJCF RootElement to query and modify.
        """
        self.model = model

    def find(self, namespace: str, identifier: str) -> Any:
        """Find a single element by namespace and identifier.

        Args:
            namespace: Element namespace (e.g., 'body', 'geom', 'joint', 'site').
            identifier: Element name (may include hierarchical prefix like
                'child_model/element_name').

        Returns:
            The matching Element, or None if not found.
        """
        element = self.model.find(namespace, identifier)
        if element is None:
            logger.warning(
                "Element not found: namespace='%s', identifier='%s'",
                namespace,
                identifier,
            )
        return element

    def find_all(
        self,
        namespace: str,
        immediate_children_only: bool = False,
    ) -> List[Any]:
        """Find all elements of a given type.

        Args:
            namespace: Element type/tag to search for (e.g., 'geom', 'joint').
            immediate_children_only: If True, only return direct children.

        Returns:
            List of matching Elements.
        """
        elements = self.model.find_all(
            namespace,
            immediate_children_only=immediate_children_only,
        )
        logger.debug("Found %d elements of type '%s'", len(elements), namespace)
        return elements

    @staticmethod
    def set_attributes(element: Any, **kwargs: Any) -> None:
        """Set multiple attributes on an element.

        Args:
            element: The MJCF Element to modify.
            **kwargs: Attribute name-value pairs to set. Values can be
                scalars, lists, numpy arrays, or element references.

        Examples:
            >>> ModelModifier.set_attributes(geom, rgba=[1, 0, 0, 1], size=[0.05])
            >>> ModelModifier.set_attributes(joint, range=[-1.57, 1.57])
        """
        for attr_name, value in kwargs.items():
            setattr(element, attr_name, value)
            logger.debug(
                "Set %s.%s = %s",
                getattr(element, "name", element.tag),
                attr_name,
                value,
            )

    def set_gravity(self, gravity: Sequence[float] = (0.0, 0.0, -9.81)) -> None:
        """Set the gravity vector for the model.

        Args:
            gravity: Gravity vector [gx, gy, gz] in m/s^2.
        """
        self.model.option.gravity = gravity
        logger.info("Set gravity to %s", list(gravity))

    def set_timestep(self, timestep: float = 0.002) -> None:
        """Set the simulation timestep.

        Args:
            timestep: Simulation timestep in seconds.
        """
        self.model.option.timestep = timestep
        logger.info("Set timestep to %s seconds", timestep)

    def scale_body_sizes(self, factor: float) -> None:
        """Scale all geom sizes in the model by a factor.

        Args:
            factor: Multiplicative scale factor.
        """
        for geom in self.find_all("geom"):
            if geom.size is not None:
                geom.size = np.array(geom.size) * factor
                logger.debug("Scaled geom '%s' size by %s", geom.name, factor)

        logger.info("Scaled all geom sizes by factor %.3f", factor)

    def set_all_joint_damping(self, damping: float) -> None:
        """Set damping for all joints in the model.

        Args:
            damping: Damping coefficient.
        """
        for joint in self.find_all("joint"):
            joint.damping = damping

        logger.info("Set damping=%.4f on all joints", damping)

    def remove_element(self, namespace: str, identifier: str) -> bool:
        """Remove an element from the model by namespace and name.

        Args:
            namespace: Element namespace (e.g., 'body', 'geom').
            identifier: Element name.

        Returns:
            True if the element was found and removed, False otherwise.
        """
        element = self.find(namespace, identifier)
        if element is not None:
            element.remove()
            logger.info("Removed %s '%s'", namespace, identifier)
            return True
        return False
