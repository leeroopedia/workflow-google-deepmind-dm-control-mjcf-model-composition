"""Export MJCF models to XML files, directories with assets, or zip archives.

This module implements Step 6 of the workflow: serializing a composed MJCF
model to different output formats for sharing, inspection, or use with
external MuJoCo tools.
"""

import logging
from pathlib import Path
from typing import Optional

from dm_control import mjcf

logger = logging.getLogger(__name__)


class ModelExporter:
    """Export MJCF models to various formats.

    Supports three export modes:
    1. XML string — in-memory serialization for inspection or testing.
    2. Directory — XML file plus binary assets (meshes, textures) to a folder.
    3. Zip archive — self-contained archive with XML and all assets.

    Examples:
        >>> exporter = ModelExporter(model)
        >>> xml = exporter.to_xml_string()
        >>> exporter.to_directory("/tmp/my_model")
        >>> exporter.to_zip("/tmp/exports")
    """

    def __init__(self, model: mjcf.RootElement) -> None:
        """Initialize with the model to export.

        Args:
            model: The MJCF RootElement to export.
        """
        self.model = model

    def to_xml_string(self, precision: int = 5) -> str:
        """Serialize the model to an MJCF XML string.

        Args:
            precision: Number of decimal places for float values.

        Returns:
            The complete XML string representation.
        """
        xml_str = self.model.to_xml_string(precision=precision)
        logger.info(
            "Exported model '%s' to XML string (%d chars)",
            self.model.model,
            len(xml_str),
        )
        return xml_str

    def to_directory(
        self,
        out_dir: str,
        out_file_name: Optional[str] = None,
        precision: int = 5,
    ) -> Path:
        """Export the model and assets to a directory.

        Creates the output directory if it does not exist. The XML file and
        all referenced binary assets (meshes, textures, skins) are written
        to the directory.

        Args:
            out_dir: Path to the output directory.
            out_file_name: Name of the XML file. Defaults to '{model_name}.xml'.
            precision: Float precision in the XML output.

        Returns:
            Path to the written XML file.
        """
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        mjcf.export_with_assets(
            self.model,
            str(out_path),
            out_file_name=out_file_name,
            precision=precision,
        )

        xml_name = out_file_name or f"{self.model.model}.xml"
        xml_path = out_path / xml_name
        logger.info("Exported model '%s' to directory: %s", self.model.model, out_path)
        return xml_path

    def to_zip(
        self,
        out_dir: str,
        model_name: Optional[str] = None,
        precision: int = 5,
    ) -> Path:
        """Export the model and assets as a zip archive.

        The archive contains the XML file and all binary assets in a
        self-contained package.

        Args:
            out_dir: Directory where the zip file will be created.
            model_name: Base name for the zip file. Defaults to the model name.
            precision: Float precision in the XML output.

        Returns:
            Path to the created zip file.
        """
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        mjcf.export_with_assets_as_zip(
            self.model,
            str(out_path),
            model_name=model_name,
            precision=precision,
        )

        zip_name = model_name or self.model.model
        zip_path = out_path / f"{zip_name}.zip"
        logger.info("Exported model '%s' to zip: %s", self.model.model, zip_path)
        return zip_path
