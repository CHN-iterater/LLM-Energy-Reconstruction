# Runtime retest, 2026-12-02

The offline project is runnable in the tested Windows/Python 3.13.9 environment. GPU acquisition was explicitly excluded because the local environment has no CUDA support. This is a functional and numerical replay check, not a new energy-measurement experiment.

## Completed checks

| Check | Result |
| --- | --- |
| Ruff | Passed for package, tests, experiments and release helper |
| Automated tests | 41 passed, including four new fake-NVML failure/lifecycle tests |
| Full operator refit | 26 functions, 1,368 records; all 26 model dictionaries identical to the bundled versions |
| Archived replay | Seven models, 26,074 calls and fourteen conditions |
| Largest prediction difference | `4.440892098500626e-16 J` |
| Held-out MAE | `0.11782755363587437 J` |
| Workbook import | 1,368 rows match the selected archived scan data |
| Custom refitted registry | Recalibrated, predicted and evaluated all fourteen conditions successfully |
| Structure ablation | All 98 held-out predictions match current references |
| Training composition | All 42 model/composition cases match current coefficients and errors |
| Polynomial alternatives | All 48 held-out/full-data fits match current coefficients |
| Experiment scripts | Replay, ablation, composition and plotting completed from the installed package |
| Local Git export | Exported snapshot passed 41 tests and archive replay, including newline-bound data hashes |
| Distribution | Source archive built, then wheel built from that archive and installed locally |
| Installed CLI | Help, replay, prediction, extraction, table estimation and evaluation completed away from the source directory |

The source-distribution check found that examples, experiment scripts and documentation were absent from setuptools' default source list. `MANIFEST.in` now includes them. Required archive paths were checked before building the wheel. The numerical kernels, bundled operator registry and empirical correction did not change.

The NVML backend now turns driver-initialization and device-selection failures into explicit runtime errors and releases an initialized NVML session after lookup failure. Fake-device tests cover these failures, unsupported counters and background-sampler errors. They do not establish hardware accuracy.

## Environment and execution limits

NumPy 2.3.5, SciPy 1.16.3, pandas 2.3.3 and pytest 8.4.2 were used. Installation checks reused these host dependencies; a fresh online dependency resolution was not performed. Only the local Windows/Python 3.13.9 runtime was executed. The repository contains a GitHub Actions matrix for Python 3.10, 3.12 and 3.13, but those remote jobs have not run yet.

The native release wrapper's follow-up calls were rejected by automatic approval review, which identified an unsolicited Visual Studio telemetry attempt. That request was not approved. Local logs had already confirmed the Git export, source build, wheel build, installation and the installed CLI steps listed above; the wrapper did not produce a successful final report, so an uninterrupted wrapper run is not claimed.

Remaining application checks used the already installed wheel, with Python audit hooks denying socket operations and child processes. Local hostname reads were allowed, and the Windows version query used `sys.getwindowsversion` instead of the standard-library command-shell fallback. Recalibration, prediction, evaluation, workbook import and all four experiments passed under that guard. These are application checks; they are not a claim that the machine's global network settings were changed.

Anaconda's pyreadline emitted a destructor warning after successful pytest exits. Test exit codes were zero. Raw logs and application reports are retained under local `output/` and excluded from the repository.

The original project's 162 protected files remain unchanged. No model weights, CUDA measurements, remote repository changes or GitHub pushes were performed.
