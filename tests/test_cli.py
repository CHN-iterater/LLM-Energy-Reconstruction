import os
from pathlib import Path
import subprocess
import sys


def test_public_imports_and_cli_help_do_not_load_gpu_export_stack():
    code = """
import sys
from llm_energy.api import predict_graph
from llm_energy.measurement import operators, forward, recipes
from llm_energy.cli import parser
assert not {'torch', 'transformers', 'onnx', 'pynvml'} & set(sys.modules)
assert 'benchmark-operators' in parser().format_help()
"""
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env=environment,
        capture_output=True,
        text=True,
    )
