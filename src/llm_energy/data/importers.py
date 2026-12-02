"""Read-only workbook import preserving source sheets, rows and unit definitions."""

from pathlib import Path
import math

import pandas as pd

from llm_energy.artifacts import DATA, sha256, write_json


def prepare_operator_scans(folder, output, selection_path=None):
    try:
        import openpyxl
    except ImportError as exc:
        raise RuntimeError(
            "Workbook import requires installation with [workbooks]"
        ) from exc
    folder, output = Path(folder), Path(output)
    selection = pd.read_csv(selection_path or DATA / "workbook_selection.csv")
    rows, sources = [], []
    for entry in selection.itertuples():
        path = folder / entry.measurement_workbook
        sources.append({"path": str(path), "sha256": sha256(path)})
        workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
        try:
            for sheet in workbook:
                values = sheet.iter_rows(values_only=True)
                headers = [str(v).strip() for v in next(values)]
                for row_number, values_row in enumerate(values, 2):
                    values_map = dict(zip(headers, values_row))
                    t, p = values_map.get("time_per_iter_ms"), values_map.get(
                        "net_power_w"
                    )
                    if not isinstance(t, (float, int)) or not isinstance(
                        p, (float, int)
                    ):
                        continue
                    if not math.isfinite(t + p) or t <= 0 or p <= 0:
                        raise ValueError(
                            f"Invalid measurement at {path.name}:{sheet.title}:{row_number}"
                        )
                    rows.append(
                        {
                            "formula_key": entry.formula_key,
                            "family": entry.family,
                            "file": path.name,
                            "sheet": sheet.title,
                            "source_row": row_number,
                            "N": values_map["input_N"],
                            "M": values_map["input_M"],
                            "K": values_map["input_K"],
                            "observed_t_ms": t,
                            "observed_p_w": p,
                            "observed_e_j": t * p * 1e-3,
                            "status": "archived_scan_measurement_not_held_out",
                        }
                    )
        finally:
            workbook.close()
    if not rows:
        raise ValueError("No selected measurement rows were found")
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    write_json(
        output.with_suffix(".sources.json"),
        {
            "sources": sources,
            "energy_definition": "time_per_iter_ms * net_power_w * 1e-3 J",
            "records": len(rows),
        },
    )
    return {
        "records": len(rows),
        "functions": int(selection.formula_key.nunique()),
        "output": str(output),
    }
