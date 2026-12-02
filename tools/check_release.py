"""Verify a local Git export, source distribution, wheel and installed CLI.

Dependency indexes and pip version queries are disabled; no commits or remote
Git work are requested. Host scientific dependencies are reused, rather than
resolving a fresh dependency environment.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile

PROJECT = Path(__file__).resolve().parents[1]
IGNORED = {
    ".git",
    "output",
    "build",
    "dist",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=PROJECT / "output/release_checks")
    cli.add_argument(
        "--full-fit",
        action="store_true",
        help="Fit all 26 functions instead of an ADD smoke test",
    )
    cli.add_argument(
        "--install-mode",
        choices=["target", "venv"],
        default="target",
        help="Use a local installation directory or a venv sharing host dependencies",
    )
    args = cli.parse_args()
    output_base = args.output.resolve()
    if output_base == PROJECT or (
        output_base.is_relative_to(PROJECT)
        and output_base.relative_to(PROJECT).parts[0] != "output"
    ):
        cli.error(
            "Use an output directory outside the project or beneath output/ to avoid copying results recursively"
        )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    root = output_base / stamp
    root.mkdir(parents=True)
    temporary = root / "temporary"
    temporary.mkdir()
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update(
        PYTHONIOENCODING="utf-8",
        PYTHONNOUSERSITE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        TMP=str(temporary),
        TEMP=str(temporary),
        PIP_NO_INDEX="1",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        PIP_CONFIG_FILE=os.devnull,
        PIP_NO_INPUT="1",
        MPLBACKEND="Agg",
    )
    logs = root / "logs"
    logs.mkdir()
    steps = []

    def run(name, command, cwd, environment=None):
        result = subprocess.run(
            list(map(str, command)),
            cwd=cwd,
            env=environment or env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        (logs / f"{name}.log").write_text(
            result.stdout + "\n" + result.stderr, encoding="utf-8"
        )
        steps.append({"name": name, "exit_code": result.returncode})
        if result.returncode:
            (root / "steps.json").write_text(
                json.dumps(steps, indent=2), encoding="utf-8"
            )
            raise RuntimeError(f"{name} failed; see {logs / (name + '.log')}")
        print(f"{name}: passed", flush=True)
        return result

    git = shutil.which("git")
    if git is None:
        raise RuntimeError(
            "Local Git is required to check archive/line-ending portability"
        )

    def ignore(directory, names):
        return [
            name
            for name in names
            if name in IGNORED or name.endswith((".egg-info", ".pyc"))
        ]

    stage = root / "staged_source"
    shutil.copytree(PROJECT, stage, ignore=ignore)
    run("git_init", [git, "init", "--quiet"], stage)
    run("git_add", [git, "-c", "core.autocrlf=true", "add", "--all"], stage)
    tree = run("git_tree", [git, "write-tree"], stage).stdout.strip()
    archive = root / "git_export.zip"
    run(
        "git_archive",
        [git, "archive", "--format=zip", "--output", archive, tree],
        stage,
    )
    checkout = root / "exported_source"
    checkout.mkdir()
    with zipfile.ZipFile(archive) as package:
        for member in package.namelist():
            if not (checkout / member).resolve().is_relative_to(checkout.resolve()):
                raise ValueError("Unsafe archive path")
        package.extractall(checkout)
    source_env = {**env, "PYTHONPATH": str(checkout / "src")}
    run(
        "syntax_lint",
        [sys.executable, "-m", "ruff", "check", "src", "tests", "experiments", "tools"],
        checkout,
        source_env,
    )
    tests = run(
        "git_export_tests", [sys.executable, "-m", "pytest", "-q"], checkout, source_env
    )
    run(
        "git_export_replay",
        [
            sys.executable,
            "-m",
            "llm_energy",
            "verify",
            "--output",
            root / "git_replay.json",
        ],
        checkout,
        source_env,
    )
    distributions = root / "distributions"
    distributions.mkdir()
    run(
        "source_distribution",
        [
            sys.executable,
            "-c",
            "from setuptools.build_meta import build_sdist; import sys; build_sdist(sys.argv[1])",
            distributions,
        ],
        checkout,
        source_env,
    )
    sdist = next(distributions.glob("*.tar.gz"))
    with tarfile.open(sdist) as package:
        names = {"/".join(name.split("/")[1:]) for name in package.getnames()}
    required = {
        "examples/graph_v2.json",
        "examples/operators.csv",
        "experiments/reproduce_paper.py",
        "experiments/structure_ablation.py",
        "experiments/training_composition.py",
        "docs/migration.md",
        "tests/test_nvml.py",
        "tools/check_release.py",
        "src/llm_energy/data/paper_v5/input_manifest.json",
    }
    if not required.issubset(names):
        raise ValueError(f"Source distribution is missing {required - names}")
    run(
        "wheel_from_sdist",
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            sdist,
            "--no-deps",
            "--no-index",
            "--no-build-isolation",
            "--no-cache-dir",
            "--wheel-dir",
            distributions,
        ],
        root,
    )
    wheel = next(distributions.glob("*.whl"))
    if args.install_mode == "venv":
        installation = root / "venv"
        run(
            "test_venv",
            [sys.executable, "-m", "venv", "--system-site-packages", installation],
            root,
        )
        scripts = installation / ("Scripts" if os.name == "nt" else "bin")
        python = scripts / ("python.exe" if os.name == "nt" else "python")
        install_command = [
            python,
            "-m",
            "pip",
            "install",
            wheel,
            "--no-deps",
            "--no-index",
            "--no-cache-dir",
        ]
    else:
        installation = root / "installed"
        python = Path(sys.executable)
        scripts = installation / "bin"
        install_command = [
            python,
            "-m",
            "pip",
            "install",
            wheel,
            "--no-deps",
            "--no-index",
            "--no-cache-dir",
            "--target",
            installation,
        ]
    console = scripts / ("llm-energy.exe" if os.name == "nt" else "llm-energy")
    run(
        "wheel_install",
        install_command,
        root,
    )
    if args.install_mode == "target":
        env["PYTHONPATH"] = str(installation)
    outside = root / "outside_project"
    outside.mkdir()
    run(
        "installed_location",
        [
            python,
            "-c",
            "import llm_energy,sys; from pathlib import Path; "
            "assert Path(llm_energy.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve()); "
            "print(llm_energy.__file__)",
            installation,
        ],
        outside,
    )
    run("console_help", [console, "--help"], outside)
    run(
        "console_replay",
        [console, "verify", "--output", root / "installed_replay.json"],
        outside,
    )
    run(
        "console_prediction",
        [
            console,
            "predict",
            checkout / "examples/graph_v2.json",
            "--condition",
            "full_prompt_no_cache",
            "--operators-only",
            "--output",
            root / "example.json",
        ],
        outside,
    )
    run(
        "console_extract",
        [
            console,
            "extract-operators",
            checkout / "examples/graph_v2.json",
            "--condition",
            "full_prompt_no_cache",
            "--output",
            root / "operators.csv",
        ],
        outside,
    )
    run(
        "console_estimate",
        [
            console,
            "estimate-table",
            root / "operators.csv",
            "--output",
            root / "energy.csv",
        ],
        outside,
    )
    run(
        "console_evaluation",
        [console, "evaluate", "--output", root / "evaluation"],
        outside,
    )
    custom_registry = root / "custom_registry.json"
    run(
        "custom_registry",
        [
            python,
            "-c",
            "import json,sys; from llm_energy.artifacts import DATA; "
            "from pathlib import Path; p=json.loads((DATA/'models_selected.json').read_text(encoding='utf-8')); "
            "Path(sys.argv[1]).write_text(json.dumps(p),encoding='utf-8')",
            custom_registry,
        ],
        outside,
    )
    run(
        "console_custom_calibration",
        [
            console,
            "calibrate",
            "--registry",
            custom_registry,
            "--output",
            root / "custom_calibration.json",
        ],
        outside,
    )
    run(
        "console_custom_prediction",
        [
            console,
            "predict",
            checkout / "src/llm_energy/data/paper_v5/graphs",
            "--registry",
            custom_registry,
            "--calibration",
            root / "custom_calibration.json",
            "--output",
            root / "custom_predictions.json",
        ],
        outside,
    )
    fit_command = [console, "fit-operators", "--output", root / "operator_fit"]
    if not args.full_fit:
        fit_command += ["--keys", "ADD"]
    run("console_fitting", fit_command, outside)
    run(
        "paper_experiment",
        [
            python,
            checkout / "experiments/reproduce_paper.py",
            "--output",
            root / "paper",
        ],
        outside,
    )
    run(
        "ablation_experiment",
        [
            python,
            checkout / "experiments/structure_ablation.py",
            "--output",
            root / "ablation",
        ],
        outside,
    )
    run(
        "composition_experiment",
        [
            python,
            checkout / "experiments/training_composition.py",
            "--output",
            root / "composition",
        ],
        outside,
    )
    run(
        "comparison_figure",
        [
            python,
            checkout / "experiments/plot_evaluation.py",
            root / "evaluation/held_out_predictions.csv",
            "--output",
            root / "figures",
        ],
        outside,
    )
    run(
        "optional_imports_blocked",
        [
            python,
            "-c",
            """
import importlib.abc, sys
class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','transformers','onnx','pynvml'}:
            raise ImportError('Optional GPU/export dependency deliberately blocked')
sys.meta_path.insert(0, BlockOptional())
from llm_energy.verification import verify_paper
assert verify_paper()['status'] == 'passed'
assert not {'torch','transformers','onnx','pynvml'} & set(sys.modules)
""",
        ],
        outside,
    )
    summary = {
        "status": "passed",
        "steps": steps,
        "python": sys.version.split()[0],
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "scipy", "pandas", "pytest"]
        },
        "test_summary": re.search(r"\d+ passed[^\n]*", tests.stdout).group(0),
        "git_tree": tree,
        "source_distribution": sdist.name,
        "wheel": wheel.name,
        "source_distribution_required_files": sorted(required),
        "installed_replay": json.loads(
            (root / "installed_replay.json").read_text(encoding="utf-8")
        ),
        "full_operator_refit": args.full_fit,
        "installation_mode": args.install_mode,
        "environment": "host scientific dependencies; offline local wheel installation, not a fresh dependency resolution",
        "gpu_acquisition_performed": False,
        "github_write_performed": False,
    }
    (root / "report.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps({"status": "passed", "report": str(root / "report.json")}, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
