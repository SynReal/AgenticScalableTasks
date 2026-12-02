"""A failed probe reset must leave its environment registered for cleanup."""
import ast
from pathlib import Path
import unittest


def load_runtime_method():
    source = (Path(__file__).resolve().parents[1] / "src" / "training" /
              "rl_training" / "local_task_runtime.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    runtime = next(node for node in tree.body
                   if isinstance(node, ast.ClassDef) and node.name == "LocalTaskRuntime")
    method = next(node for node in runtime.body
                  if isinstance(node, ast.FunctionDef) and node.name == "_prepare_probe")
    isolated_class = ast.ClassDef(name="LocalTaskRuntime", bases=[], keywords=[],
                                  body=[method], decorator_list=[])
    isolated = ast.fix_missing_locations(ast.Module(body=[isolated_class], type_ignores=[]))
    namespace = {}
    exec(compile(isolated, str(Path(__file__).resolve()), "exec"), namespace)
    return namespace["LocalTaskRuntime"]


LocalTaskRuntime = load_runtime_method()


class ProbeOwnershipTest(unittest.TestCase):
    def test_reset_failure_keeps_probe_owned_by_runtime(self):
        class BrokenProbe:
            def reset(self):
                raise RuntimeError("fixture reset failed")

            def close(self):
                self.closed = True

        probe = BrokenProbe()
        runtime = LocalTaskRuntime.__new__(LocalTaskRuntime)
        runtime.probe = None
        runtime.env_factory = lambda _directory, images=False: probe
        runtime.directory = Path(".")

        with self.assertRaisesRegex(RuntimeError, "fixture reset failed"):
            runtime._prepare_probe(None)

        self.assertIs(runtime.probe, probe)
        runtime.probe.close()
        self.assertTrue(probe.closed)


if __name__ == "__main__":
    unittest.main()
