"""Static dependency checks, including imports inside functions and type guards."""

import ast
from importlib.util import resolve_name
from pathlib import Path
import sys
import unittest

PACKAGE = Path(__file__).resolve().parents[1] / "amphisim"
PHYSICS = {"environment", "propeller", "hydrodynamics", "control", "motor",
           "backends", "vehicle"}
ALLOWED = {
    "core": {"core"},
    "nominal": {"core", "control", "vehicle", "propeller", "hydrodynamics", "motor"},
    "configuration": {"configuration", "core"} | PHYSICS,
    "results": {"results", "core"},
    "visualization": {"visualization", "results", "vehicle", "environment"},
    "simulation": {"simulation", "configuration", "core", "results", "calibration"} | PHYSICS,
}


def project_imports(source, package):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package) if node.level else node.module
            yield base
            yield from (f"{base}.{alias.name}" for alias in node.names)


class ImportTests(unittest.TestCase):
    def test_layer_boundaries_and_acyclic_imports(self):
        modules = {}
        for path in PACKAGE.rglob("*.py"):
            parts = path.relative_to(PACKAGE.parent).with_suffix("").parts
            name = ".".join(parts[:-1] if path.stem == "__init__" else parts)
            package = name if path.stem == "__init__" else name.rpartition(".")[0]
            modules[name] = set(project_imports(path.read_text(encoding="utf-8"), package))
        graph = {}
        for name, imports in modules.items():
            layer = name.split(".")[1] if "." in name else ""
            allowed = ALLOWED.get(layer)
            if name == "amphisim.simulation.build":
                allowed = {"configuration", "core", "calibration", "nominal"} | PHYSICS
            if layer in PHYSICS:
                allowed = {layer, "core", "vehicle"}
            if name == "amphisim.simulation.step":
                allowed = {"simulation", "core"} | PHYSICS
            if layer == "core":
                for target in imports:
                    root = target.split(".")[0]
                    self.assertIn(root, sys.stdlib_module_names | {"amphisim", "numpy"}, target)
            edges = {target for target in imports if target in modules and target != name}
            graph[name] = edges
            if allowed is not None:
                for target in imports:
                    if target.startswith("amphisim."):
                        with self.subTest(module=name, dependency=target):
                            if name == "amphisim.simulation.build" and ".".join(target.split(".")[:3]) in {
                                "amphisim.simulation.initialize", "amphisim.simulation.reference",
                                "amphisim.simulation.static_heave", "amphisim.simulation.still_water",
                                "amphisim.simulation.water", "amphisim.simulation.clocks",
                                "amphisim.simulation.sensors", "amphisim.simulation.dispatch",
                                "amphisim.simulation.legacy_control",
                            }:
                                # Assembly binds the startup strategy, with no reverse import.
                                continue
                            self.assertIn(target.split(".")[1], allowed)
        checked = set()

        def visit(name, ancestors):
            self.assertNotIn(name, ancestors, " → ".join((*ancestors, name)))
            if name not in checked:
                for dependency in sorted(graph[name]):
                    visit(dependency, (*ancestors, name))
                checked.add(name)

        for name in graph:
            visit(name, ())
