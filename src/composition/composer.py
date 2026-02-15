"""Compose multiple MJCF models via attachment and merging.

This module implements Step 3 of the workflow: taking two or more RootElement
models and combining them through site-based attachment with automatic name
scoping to prevent identifier collisions.
"""

import copy
import logging
from typing import Any, List, Optional, Sequence, Tuple

from dm_control import mjcf

logger = logging.getLogger(__name__)


class ModelComposer:
    """Compose MJCF models by attaching child models to parent attachment sites.

    PyMJCF's attach() method creates a physical connection between a parent
    site element and a child model's worldbody. Names in the child model are
    automatically prefixed with the child's model name to prevent collisions.

    Examples:
        >>> composer = ModelComposer(parent_model)
        >>> frame = composer.attach(child_model, "end_effector_site")
        >>> frame = composer.attach_at_worldbody(child_model)
    """

    def __init__(self, parent: mjcf.RootElement) -> None:
        """Initialize with the parent model that children will be attached to.

        Args:
            parent: The parent MJCF RootElement.
        """
        self.parent = parent
        self._attachments: List[Tuple[str, mjcf.RootElement, Any]] = []

    def attach(
        self,
        child: mjcf.RootElement,
        site_name: str,
        suffix: str = "",
    ) -> Any:
        """Attach a child model to a named site in the parent model.

        The child model's worldbody contents are merged under a new attachment
        frame body at the specified site. Other elements (actuators, sensors,
        etc.) are merged into the parent's root sections. Child names are
        automatically scoped under the child's model name.

        Args:
            child: The child RootElement to attach.
            site_name: Name of the site in the parent model to attach at.
            suffix: Optional suffix for disambiguation when attaching multiple
                copies of the same child model.

        Returns:
            The attachment frame (body element) in the parent model.

        Raises:
            ValueError: If the named site is not found in the parent model.
        """
        site = self.parent.find("site", site_name)
        if site is None:
            raise ValueError(
                f"Site '{site_name}' not found in parent model '{self.parent.model}'. "
                f"Available sites: {[s.name for s in self.parent.find_all('site')]}"
            )

        frame = site.attach(child)
        self._attachments.append((site_name, child, frame))
        logger.info(
            "Attached model '%s' to site '%s' in parent '%s'",
            child.model,
            site_name,
            self.parent.model,
        )
        return frame

    def attach_at_worldbody(self, child: mjcf.RootElement) -> Any:
        """Attach a child model directly to the parent's worldbody.

        This places the child model at the world origin of the parent model.

        Args:
            child: The child RootElement to attach.

        Returns:
            The attachment frame (body element) in the parent model.
        """
        frame = self.parent.attach(child)
        self._attachments.append(("worldbody", child, frame))
        logger.info(
            "Attached model '%s' at worldbody of parent '%s'",
            child.model,
            self.parent.model,
        )
        return frame

    def attach_multiple(
        self,
        child: mjcf.RootElement,
        site_names: Sequence[str],
    ) -> List[Any]:
        """Attach copies of a child model to multiple sites.

        Each attachment gets a unique copy of the child model with its model
        name updated to include the site name for disambiguation.

        Args:
            child: The child RootElement to copy and attach.
            site_names: Names of the sites to attach copies to.

        Returns:
            List of attachment frames, one per site.
        """
        frames = []
        for site_name in site_names:
            child_copy = copy.copy(child)
            child_copy.model = f"{child.model}_{site_name}"
            frame = self.attach(child_copy, site_name)
            frames.append(frame)

        logger.info(
            "Attached %d copies of '%s' to sites: %s",
            len(site_names),
            child.model,
            list(site_names),
        )
        return frames

    @property
    def composed_model(self) -> mjcf.RootElement:
        """Return the parent model with all attachments applied."""
        return self.parent

    @property
    def attachment_summary(self) -> List[dict]:
        """Return a summary of all attachments made."""
        return [
            {
                "site": site_name,
                "child_model": child.model,
                "frame_name": getattr(frame, "name", None),
            }
            for site_name, child, frame in self._attachments
        ]
