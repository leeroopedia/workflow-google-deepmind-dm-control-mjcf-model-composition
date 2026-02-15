"""Create or parse MJCF models from scratch, files, or XML strings.

This module wraps the PyMJCF parsing and construction APIs, providing a
convenient interface for the first step of the MJCF model composition
workflow: obtaining a RootElement to work with.
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Union

from dm_control import mjcf

logger = logging.getLogger(__name__)


class ModelBuilder:
    """Factory for creating or loading MJCF RootElement models.

    Examples:
        >>> builder = ModelBuilder()
        >>> model = builder.create_empty("my_robot")
        >>> model = builder.from_path("robot.xml")
        >>> model = builder.from_xml_string('<mujoco model="test"/>')
    """

    @staticmethod
    def create_empty(model_name: str = "unnamed_model") -> mjcf.RootElement:
        """Create an empty MJCF model with the given name.

        Args:
            model_name: Name attribute for the <mujoco> root element.

        Returns:
            A new RootElement ready for adding elements.
        """
        model = mjcf.RootElement(model=model_name)
        logger.info("Created empty MJCF model: %s", model_name)
        return model

    @staticmethod
    def from_path(
        path: Union[str, Path],
        escape_separators: bool = False,
        resolve_references: bool = True,
        assets: Optional[Dict[str, bytes]] = None,
    ) -> mjcf.RootElement:
        """Parse an MJCF model from an XML file on disk.

        Args:
            path: Filesystem path to the MJCF XML file.
            escape_separators: If True, escape '/' characters in element names.
            resolve_references: If True, resolve <include> directives.
            assets: Optional dict of pre-loaded binary assets {filename: bytes}.

        Returns:
            Parsed RootElement with full Python object tree.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"MJCF file not found: {path}")

        model = mjcf.from_path(
            str(path),
            escape_separators=escape_separators,
            resolve_references=resolve_references,
            assets=assets,
        )
        logger.info("Parsed MJCF model from: %s (model=%s)", path, model.model)
        return model

    @staticmethod
    def from_xml_string(
        xml_string: str,
        escape_separators: bool = False,
        model_dir: str = "",
        resolve_references: bool = True,
        assets: Optional[Dict[str, bytes]] = None,
    ) -> mjcf.RootElement:
        """Parse an MJCF model from an XML string.

        Args:
            xml_string: MJCF XML content as a string.
            escape_separators: If True, escape '/' characters in element names.
            model_dir: Directory for resolving relative asset paths.
            resolve_references: If True, resolve <include> directives.
            assets: Optional dict of pre-loaded binary assets {filename: bytes}.

        Returns:
            Parsed RootElement with full Python object tree.
        """
        model = mjcf.from_xml_string(
            xml_string,
            escape_separators=escape_separators,
            model_dir=model_dir,
            resolve_references=resolve_references,
            assets=assets,
        )
        logger.info("Parsed MJCF model from XML string (model=%s)", model.model)
        return model
