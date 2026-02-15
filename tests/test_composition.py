"""Tests for MJCF model composition workflow."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dm_control import mjcf

from src.builders.model_builder import ModelBuilder
from src.builders.structure_builder import StructureBuilder
from src.composition.composer import ModelComposer
from src.composition.modifier import ModelModifier
from src.export.exporter import ModelExporter
from src.utils.inspection import inspect_model
from src.utils.physics_compiler import PhysicsCompiler


class TestModelBuilder:
    def test_create_empty(self):
        model = ModelBuilder.create_empty("test_model")
        assert model.model == "test_model"

    def test_from_xml_string(self):
        xml = '<mujoco model="from_string"><worldbody/></mujoco>'
        model = ModelBuilder.from_xml_string(xml)
        assert model.model == "from_string"

    def test_from_path_not_found(self):
        with pytest.raises(FileNotFoundError):
            ModelBuilder.from_path("/nonexistent/model.xml")


class TestStructureBuilder:
    def test_add_body(self):
        model = mjcf.RootElement(model="test")
        sb = StructureBuilder(model)
        body = sb.add_body("link", pos=[0, 0, 1])
        assert body.name == "link"

    def test_add_geom(self):
        model = mjcf.RootElement(model="test")
        sb = StructureBuilder(model)
        body = sb.add_body("link")
        geom = sb.add_geom(body, "vis", type="sphere", size=[0.1])
        assert geom.name == "vis"
        assert geom.type == "sphere"

    def test_build_kinematic_chain(self):
        model = mjcf.RootElement(model="test")
        sb = StructureBuilder(model)
        chain = [
            {"name": "a", "pos": [0, 0, 0.1],
             "geom": {"type": "sphere", "size": [0.05]},
             "joint": {"type": "hinge", "axis": [0, 1, 0]}},
            {"name": "b", "pos": [0, 0, 0.2],
             "geom": {"type": "sphere", "size": [0.05]},
             "joint": {"type": "hinge", "axis": [1, 0, 0]}},
        ]
        bodies = sb.build_kinematic_chain(chain)
        assert len(bodies) == 2
        assert bodies[0].name == "a"
        assert bodies[1].name == "b"


class TestModelComposer:
    def _make_parent_child(self):
        parent = mjcf.RootElement(model="parent")
        body = parent.worldbody.add("body", name="link", pos=[0, 0, 1])
        body.add("site", name="tip", pos=[0, 0, 0.5])

        child = mjcf.RootElement(model="child")
        child.worldbody.add("body", name="payload", pos=[0, 0, 0])
        child.worldbody.body[0].add("geom", name="payload_geom",
                                     type="sphere", size=[0.1])
        return parent, child

    def test_attach(self):
        parent, child = self._make_parent_child()
        composer = ModelComposer(parent)
        frame = composer.attach(child, "tip")
        assert frame is not None

    def test_attach_invalid_site(self):
        parent, child = self._make_parent_child()
        composer = ModelComposer(parent)
        with pytest.raises(ValueError, match="not found"):
            composer.attach(child, "nonexistent_site")

    def test_attach_at_worldbody(self):
        parent, child = self._make_parent_child()
        composer = ModelComposer(parent)
        frame = composer.attach_at_worldbody(child)
        assert frame is not None

    def test_composed_model_compiles(self):
        parent, child = self._make_parent_child()
        composer = ModelComposer(parent)
        composer.attach(child, "tip")
        physics = PhysicsCompiler.compile(parent)
        assert physics is not None
        assert physics.model.nbody > 2


class TestModelModifier:
    def test_find_and_modify(self):
        model = mjcf.RootElement(model="test")
        body = model.worldbody.add("body", name="b1")
        geom = body.add("geom", name="g1", type="sphere", size=[0.1],
                         rgba=[1, 1, 1, 1])

        modifier = ModelModifier(model)
        found = modifier.find("geom", "g1")
        assert found is not None
        ModelModifier.set_attributes(found, rgba=[1, 0, 0, 1])
        np.testing.assert_array_equal(found.rgba, [1, 0, 0, 1])

    def test_set_gravity(self):
        model = mjcf.RootElement(model="test")
        modifier = ModelModifier(model)
        modifier.set_gravity([0, 0, -3.71])
        np.testing.assert_array_almost_equal(model.option.gravity, [0, 0, -3.71])


class TestPhysicsCompiler:
    def test_compile_simple_model(self):
        model = mjcf.RootElement(model="test")
        model.worldbody.add("geom", type="plane", size=[1, 1, 0.1])
        body = model.worldbody.add("body", name="b", pos=[0, 0, 1])
        body.add("geom", type="sphere", size=[0.1])
        body.add("joint", type="free")

        physics = PhysicsCompiler.compile(model)
        assert physics is not None

    def test_step_and_reset(self):
        model = mjcf.RootElement(model="test")
        body = model.worldbody.add("body", name="b", pos=[0, 0, 1])
        body.add("geom", type="sphere", size=[0.1])
        body.add("joint", type="free")

        physics = PhysicsCompiler.compile(model)
        PhysicsCompiler.step(physics, 10)
        assert physics.data.time > 0

        PhysicsCompiler.reset(physics)
        assert physics.data.time == 0.0


class TestModelExporter:
    def test_to_xml_string(self):
        model = mjcf.RootElement(model="export_test")
        model.worldbody.add("geom", type="sphere", size=[0.1])

        exporter = ModelExporter(model)
        xml = exporter.to_xml_string()
        assert "export_test" in xml
        assert "<geom" in xml

    def test_to_directory(self, tmp_path):
        model = mjcf.RootElement(model="export_dir_test")
        model.worldbody.add("geom", type="sphere", size=[0.1])

        exporter = ModelExporter(model)
        xml_path = exporter.to_directory(str(tmp_path / "out"))
        assert xml_path.exists()


class TestInspection:
    def test_inspect_model(self):
        model = mjcf.RootElement(model="inspect_test")
        body = model.worldbody.add("body", name="b1")
        body.add("geom", name="g1", type="sphere", size=[0.1])
        body.add("joint", name="j1", type="hinge")
        body.add("site", name="s1")

        info = inspect_model(model)
        assert info["model_name"] == "inspect_test"
        assert "b1" in info["bodies"]
        assert "g1" in info["geoms"]
        assert "j1" in info["joints"]
        assert "s1" in info["sites"]
