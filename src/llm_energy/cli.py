"""Command-line entry points with lazy imports for optional acquisition modules."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parser():
    root = argparse.ArgumentParser(
        description="Measured-operator energy reconstruction"
    )
    commands = root.add_subparsers(dest="command", required=True)
    predict = commands.add_parser(
        "predict", help="Predict independent-forward graph conditions"
    )
    predict.add_argument("graphs", type=Path, nargs="+")
    predict.add_argument(
        "--condition", choices=["full_prompt_no_cache", "single_token_probe_no_cache"]
    )
    predict.add_argument("--registry", type=Path)
    predict.add_argument("--calibration", type=Path)
    predict.add_argument(
        "--operators-only", action="store_true", help="Omit the empirical correction"
    )
    predict.add_argument(
        "--independent",
        action="store_true",
        help="Omit structure and empirical corrections",
    )
    predict.add_argument("-o", "--output", type=Path, required=True)
    for name in ["calibrate", "evaluate"]:
        item = commands.add_parser(
            name,
            help=(
                "Fit all-reference correction"
                if name == "calibrate"
                else "Evaluate by held-out model"
            ),
        )
        item.add_argument(
            "--graphs",
            type=Path,
            nargs="+",
            help="Files or directories; defaults to bundled paper graphs",
        )
        item.add_argument("--references", type=Path)
        item.add_argument("--registry", type=Path)
        item.add_argument("-o", "--output", type=Path, required=True)
    fit = commands.add_parser("fit-operators", help="Select and fit operator functions")
    fit.add_argument("--data", type=Path)
    fit.add_argument("--keys", nargs="+")
    fit.add_argument("--seed", type=int, default=20261118)
    fit.add_argument("-o", "--output", type=Path, required=True)
    prepare = commands.add_parser(
        "prepare-scans", help="Import selected archived measurement workbooks"
    )
    prepare.add_argument("folder", type=Path)
    prepare.add_argument("--selection", type=Path)
    prepare.add_argument("-o", "--output", type=Path, required=True)
    extract = commands.add_parser(
        "extract-operators", help="Map graph calls to an independent operator table"
    )
    extract.add_argument("graphs", type=Path, nargs="+")
    extract.add_argument(
        "--condition", choices=["full_prompt_no_cache", "single_token_probe_no_cache"]
    )
    extract.add_argument("-o", "--output", type=Path, required=True)
    table = commands.add_parser(
        "estimate-table", help="Evaluate an independent operator table"
    )
    table.add_argument("table", type=Path)
    table.add_argument("--registry", type=Path)
    table.add_argument("-o", "--output", type=Path, required=True)
    verify = commands.add_parser(
        "verify",
        help="Replay bundled paper graphs and measurement references without a GPU",
    )
    verify.add_argument("-o", "--output", type=Path)
    operators = commands.add_parser(
        "benchmark-operators", help="Acquire new operator measurements on a CUDA GPU"
    )
    operators.add_argument("--csv", type=Path, required=True)
    operators.add_argument("-o", "--output", type=Path, required=True)
    operators.add_argument("--device", type=int, default=0)
    operators.add_argument("--nvml-device", type=int)
    operators.add_argument(
        "--dtype", choices=["float16", "bfloat16", "float32"], default="float16"
    )
    operators.add_argument("--repeats", type=int, default=3)
    operators.add_argument("--measure-ms", type=int, default=10000)
    operators.add_argument("--warmup-ms", type=int, default=2000)
    operators.add_argument("--sampling-ms", type=int, default=1000)
    operators.add_argument("--cold-cache", choices=["auto", "force"], default="auto")
    forward = commands.add_parser(
        "measure-forward", help="Measure two independent no-cache forward conditions"
    )
    forward.add_argument("model", type=Path)
    forward.add_argument("--prompt", default="What's the capital of France?")
    forward.add_argument("-o", "--output", type=Path, required=True)
    forward.add_argument("--device", type=int, default=0)
    forward.add_argument("--nvml-device", type=int)
    forward.add_argument("--repeats", type=int, default=100)
    forward.add_argument("--windows", type=int, default=1)
    forward.add_argument("--trust-remote-code", action="store_true")
    forward.add_argument(
        "--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto"
    )
    forward.add_argument(
        "--input-interface",
        choices=["input_ids_only", "input_ids_and_attention_mask"],
        default="input_ids_only",
    )
    return root


def _graphs(paths):
    from .reconstruction.adapter import discover_graphs

    result = []
    for path in paths:
        found = discover_graphs(path)
        if not found:
            raise ValueError(f"No graph JSON files found at {path}")
        result.extend(found)
    return result


def main(argv=None):
    root = parser()
    args = root.parse_args(argv)
    try:
        from .artifacts import DATA, write_json

        if args.command == "predict":
            from .api import predict_records
            from .reconstruction.adapter import load_records

            if args.independent and args.calibration:
                raise ValueError(
                    "Independent sums cannot apply a calibrated correction"
                )
            result = predict_records(
                load_records(_graphs(args.graphs), args.condition),
                args.registry,
                args.calibration,
                not args.independent,
                args.operators_only or args.independent,
            )
            write_json(args.output, result)
            summary = {
                "conditions": len(result["conditions"]),
                "output": str(args.output),
            }
        elif args.command in {"evaluate", "calibrate"}:
            from .evaluation import evaluate, calibrate
            from .reconstruction.adapter import load_records

            records = load_records(_graphs(args.graphs or [DATA / "graphs"]))
            function = evaluate if args.command == "evaluate" else calibrate
            result = function(
                records,
                args.references or DATA / "expected_predictions.csv",
                args.output,
                args.registry,
            )
            summary = {"output": str(args.output), "result": result}
        elif args.command == "fit-operators":
            from .modeling.fitting import fit_operators

            summary = fit_operators(
                args.data or DATA / "operator_scans.csv",
                args.output,
                seed=args.seed,
                keys=args.keys,
            )
        elif args.command == "prepare-scans":
            from .data.importers import prepare_operator_scans

            summary = prepare_operator_scans(args.folder, args.output, args.selection)
        elif args.command in {"extract-operators", "estimate-table"}:
            from .reporting import extract_operators, estimate_table

            if args.command == "extract-operators":
                from .reconstruction.adapter import load_records

                result = extract_operators(
                    load_records(_graphs(args.graphs), args.condition)
                )
            else:
                import pandas as pd

                result = estimate_table(pd.read_csv(args.table), args.registry)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            result.to_csv(args.output, index=False)
            summary = {"rows": len(result), "output": str(args.output)}
        elif args.command == "verify":
            from .verification import verify_paper

            summary = verify_paper()
            if args.output:
                write_json(args.output, summary)
        elif args.command == "benchmark-operators":
            from .measurement.config import OperatorConfig
            from .measurement.operators import benchmark_operators

            config = OperatorConfig(
                device=args.device,
                nvml_device=args.nvml_device,
                dtype=args.dtype,
                repeats=args.repeats,
                measure_ms=args.measure_ms,
                warmup_ms=args.warmup_ms,
                sampling_ms=args.sampling_ms,
                cold_cache=args.cold_cache,
            )
            summary = benchmark_operators(args.csv, args.output, config)
        elif args.command == "measure-forward":
            from .measurement.config import ForwardConfig
            from .measurement.forward import measure_forward

            config = ForwardConfig(
                device=args.device,
                nvml_device=args.nvml_device,
                repeats=args.repeats,
                windows=args.windows,
                input_interface=args.input_interface,
            )
            summary = measure_forward(
                args.model,
                args.prompt,
                args.output,
                config,
                trust_remote_code=args.trust_remote_code,
                dtype=args.dtype,
            )
        else:
            raise ValueError("Unsupported command")
        print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        root.exit(2, f"llm-energy: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
