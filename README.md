# MJCF Model Composition with PyMJCF

> Programmatically create, parse, modify, and compose MuJoCo MJCF physics models using dm_control's PyMJCF library.

## Overview

### What is this?

This project demonstrates how to build MuJoCo physics models in Python code instead of hand-editing XML files. It covers the full lifecycle: creating models from scratch, loading existing XML, combining multiple models into one simulation, tweaking parameters, compiling to a runnable physics simulation, and exporting the result.

### Why use this?

Hand-editing MJCF XML becomes impractical when you need to:
- Generate models with varying parameters (link lengths, joint limits, number of segments)
- Combine reusable components (arms, grippers, sensors) into larger assemblies
- Avoid name collisions when the same sub-model appears multiple times
- Maintain a programmatic pipeline from model definition to simulation

PyMJCF solves these problems with a DOM-like Python API, automatic name scoping, and integrated physics compilation.

### When to use this?

Use this workflow when you need to:
- Build parametric robot models where dimensions come from configuration
- Assemble multi-body scenes from reusable component models
- Attach grippers, sensors, or tools to robot arms at runtime
- Create procedural environments with repeated sub-structures
- Modify and re-export existing MJCF models programmatically

**Example use cases:**
- Attaching different end-effectors to a robot arm for manipulation experiments
- Building a multi-robot scene with several copies of the same agent
- Creating a parametric model generator that sweeps over link lengths or masses
- Parsing a third-party MJCF model, modifying its properties, and re-exporting

---

## Quick Start

### Prerequisites

- Python 3.10+
- MuJoCo 3.0+ (installed automatically with `dm_control`)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-google-deepmind-dm-control-mjcf-model-composition.git
cd workflow-google-deepmind-dm-control-mjcf-model-composition
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full composition workflow (arm + gripper)
python scripts/compose_models.py

# Parse and modify an existing model
python scripts/parse_and_modify.py

# Build a multi-arm platform scene
python scripts/multi_model_composition.py --n-arms 4

# Run the minimal example
python examples/minimal_example.py
```

---

## Project Structure

```
workflow-google-deepmind-dm-control-mjcf-model-composition/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Default parameters for the arm+gripper demo
├── src/
│   ├── __init__.py
│   ├── builders/                  # Step 1-2: Model creation and structure
│   │   ├── __init__.py
│   │   ├── model_builder.py      # Create/parse RootElement models
│   │   └── structure_builder.py  # Add bodies, geoms, joints, sites
│   ├── composition/              # Step 3-4: Attachment and modification
│   │   ├── __init__.py
│   │   ├── composer.py           # Attach child models to parent sites
│   │   └── modifier.py           # Query and modify element attributes
│   ├── export/                   # Step 6: Serialization and export
│   │   ├── __init__.py
│   │   └── exporter.py           # Export to XML string, directory, or zip
│   └── utils/                    # Step 5: Physics compilation and inspection
│       ├── __init__.py
│       ├── physics_compiler.py   # Compile to MuJoCo Physics, bind elements
│       └── inspection.py         # Model structure inspection and printing
├── scripts/
│   ├── compose_models.py         # Full workflow: arm + gripper composition
│   ├── parse_and_modify.py       # Parse XML, modify attributes, re-export
│   └── multi_model_composition.py # Multi-arm platform scene
├── examples/
│   └── minimal_example.py        # Shortest possible composition demo
└── tests/
    └── test_composition.py       # Unit tests for all components
```

**Why this structure?** The directories map directly to the six steps of the MJCF Model Composition workflow: `builders/` handles model creation and structure (Steps 1-2), `composition/` handles attachment and modification (Steps 3-4), `utils/` handles physics compilation (Step 5), and `export/` handles serialization (Step 6). Scripts provide ready-to-run entry points for each use case.

---

## Configuration

The `config/default.yaml` file provides default parameters for the arm+gripper demo. All values can be overridden via command-line arguments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--n-links` | Number of links in the robot arm | `3` |
| `--link-length` | Length of each arm link (meters) | `0.3` |
| `--link-radius` | Radius of each arm link (meters) | `0.04` |
| `--joint-damping` | Damping coefficient for arm joints | `0.5` |
| `--finger-length` | Gripper finger length (meters) | `0.1` |
| `--export-dir` | Output directory for model export | `output` |
| `--export-format` | Export format: `directory`, `zip`, or `xml` | `directory` |
| `--print-xml` | Print final MJCF XML to stdout | off |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows six steps, each mapped to a module in `src/`:

**Step 1 — Create or Parse a Model** (`src/builders/model_builder.py`)

```python
from src.builders.model_builder import ModelBuilder

# Create an empty model
model = ModelBuilder.create_empty("my_robot")

# Or parse from a file
model = ModelBuilder.from_path("path/to/robot.xml")

# Or parse from a string
model = ModelBuilder.from_xml_string('<mujoco model="test"/>')
```

**Step 2 — Build Model Structure** (`src/builders/structure_builder.py`)

```python
from src.builders.structure_builder import StructureBuilder

sb = StructureBuilder(model)

# Add individual elements
body = sb.add_body("link_0", pos=[0, 0, 0.5])
sb.add_geom(body, "visual", type="capsule", size=[0.04, 0.2])
sb.add_joint(body, "hinge_0", type="hinge", axis=[0, 1, 0])
sb.add_site(body, "attach_point", pos=[0, 0, 0.2])

# Or build a full kinematic chain at once
chain_spec = [
    {"name": "link_0", "pos": [0, 0, 0.1],
     "geom": {"type": "capsule", "size": [0.04, 0.15]},
     "joint": {"type": "hinge", "axis": [0, 1, 0]}},
    {"name": "link_1", "pos": [0, 0, 0.3],
     "geom": {"type": "capsule", "size": [0.03, 0.12]},
     "joint": {"type": "hinge", "axis": [1, 0, 0]},
     "site": {"name": "end_effector", "pos": [0, 0, 0.12]}},
]
bodies = sb.build_kinematic_chain(chain_spec)
```

**Step 3 — Compose Multiple Models** (`src/composition/composer.py`)

```python
from src.composition.composer import ModelComposer

composer = ModelComposer(arm_model)

# Attach a gripper at a named site
frame = composer.attach(gripper_model, "end_effector")

# Or attach multiple copies to different sites
frames = composer.attach_multiple(arm_template, ["mount_0", "mount_1", "mount_2"])
```

**Step 4 — Modify and Parameterize** (`src/composition/modifier.py`)

```python
from src.composition.modifier import ModelModifier

modifier = ModelModifier(model)
modifier.set_gravity([0, 0, -3.71])       # Mars gravity
modifier.set_all_joint_damping(1.0)
modifier.scale_body_sizes(0.8)

# Find and modify specific elements
geom = modifier.find("geom", "arm_visual")
ModelModifier.set_attributes(geom, rgba=[1, 0, 0, 1])
```

**Step 5 — Compile to Physics** (`src/utils/physics_compiler.py`)

```python
from src.utils.physics_compiler import PhysicsCompiler

physics = PhysicsCompiler.compile(model)

# Access simulation data via element bindings
joint = model.find("joint", "hinge_0")
binding = PhysicsCompiler.bind(physics, joint)
print(binding.qpos)  # Current joint position

# Run simulation
PhysicsCompiler.step(physics, n_steps=1000)
```

**Step 6 — Export** (`src/export/exporter.py`)

```python
from src.export.exporter import ModelExporter

exporter = ModelExporter(model)

# Get XML string
xml = exporter.to_xml_string()

# Save to a directory (with assets)
exporter.to_directory("output/my_model")

# Save as a zip archive
exporter.to_zip("output/", model_name="my_model")
```

### Advanced Options

Each script supports `--help` for full option documentation:

```bash
python scripts/compose_models.py --help
python scripts/parse_and_modify.py --help
python scripts/multi_model_composition.py --help
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses type hints throughout and follows PEP 8 conventions. All public functions have docstrings with Args/Returns documentation.

---

## References

- [dm_control repository](https://github.com/google-deepmind/dm_control) — source implementation
- [PyMJCF documentation](https://github.com/google-deepmind/dm_control/blob/main/dm_control/mjcf/README.md) — detailed API guide
- [MuJoCo MJCF reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html) — XML schema documentation
- [MuJoCo documentation](https://mujoco.readthedocs.io/) — physics engine reference

---

## License

This project is released under the Apache License 2.0, consistent with the dm_control source repository.
