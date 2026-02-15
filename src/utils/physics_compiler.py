"""Compile MJCF models into MuJoCo Physics simulations.

This module implements Step 5 of the workflow: taking a composed RootElement
and compiling it into a Physics object that can run simulations.
"""

import logging
from typing import Any, List, Optional, Sequence, Union

from dm_control import mjcf
import numpy as np

logger = logging.getLogger(__name__)


class PhysicsCompiler:
    """Compile MJCF models to Physics and interact via element bindings.

    The compiled Physics object wraps MuJoCo's simulation engine and provides
    named indexing through the bind() method, allowing attribute-style access
    to simulation state using MJCF element references.

    Examples:
        >>> compiler = PhysicsCompiler()
        >>> physics = compiler.compile(model)
        >>> binding = compiler.bind(physics, joint_element)
        >>> print(binding.qpos)
    """

    @staticmethod
    def compile(model: mjcf.RootElement) -> mjcf.Physics:
        """Compile an MJCF model into a MuJoCo Physics simulation.

        This serializes the Python object tree to XML, compiles it with
        MuJoCo, and returns a Physics wrapper with element-level access.

        Args:
            model: The MJCF RootElement to compile (can include attachments).

        Returns:
            An mjcf.Physics instance ready for simulation.

        Raises:
            RuntimeError: If MuJoCo compilation fails.
        """
        try:
            physics = mjcf.Physics.from_mjcf_model(model)
            logger.info("Compiled MJCF model '%s' to Physics", model.model)
            return physics
        except Exception as e:
            logger.error("Failed to compile model '%s': %s", model.model, e)
            raise

    @staticmethod
    def bind(
        physics: mjcf.Physics,
        elements: Union[Any, Sequence[Any]],
    ) -> Any:
        """Bind MJCF elements to their simulation data.

        Binding connects MJCF elements to the corresponding Physics arrays,
        enabling attribute-style access like ``binding.qpos`` or
        ``binding.xpos`` instead of raw array indexing.

        Args:
            physics: The compiled Physics instance.
            elements: A single Element or sequence of Elements to bind.

        Returns:
            A Binding object with attribute-style access to simulation data.
        """
        return physics.bind(elements)

    @staticmethod
    def step(physics: mjcf.Physics, n_steps: int = 1) -> None:
        """Advance the simulation by one or more steps.

        Args:
            physics: The compiled Physics instance.
            n_steps: Number of simulation steps to take.
        """
        for _ in range(n_steps):
            physics.step()

    @staticmethod
    def reset(physics: mjcf.Physics) -> None:
        """Reset the simulation to the initial state.

        Args:
            physics: The compiled Physics instance.
        """
        physics.reset()
        logger.debug("Physics simulation reset")

    @staticmethod
    def get_state_summary(physics: mjcf.Physics) -> dict:
        """Return a summary of the current simulation state.

        Args:
            physics: The compiled Physics instance.

        Returns:
            Dictionary with simulation state information.
        """
        return {
            "time": physics.data.time,
            "nq": physics.model.nq,
            "nv": physics.model.nv,
            "nbody": physics.model.nbody,
            "ngeom": physics.model.ngeom,
            "njnt": physics.model.njnt,
            "nu": physics.model.nu,
        }
