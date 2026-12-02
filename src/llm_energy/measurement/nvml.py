"""NVML lifecycle, physical-device selection and raw timestamped power samples."""

from threading import Event, Thread
import math
import time


class NvmlDevice:
    def __init__(self, cuda_index=0, physical_index=None):
        self.cuda_index, self.physical_index = cuda_index, physical_index

    def __enter__(self):
        try:
            import pynvml
        except ImportError as exc:
            raise RuntimeError(
                "NVML measurement requires nvidia-ml-py from [measure]"
            ) from exc
        self.nvml = pynvml
        try:
            pynvml.nvmlInit()
        except Exception as exc:
            raise RuntimeError(
                "NVML initialization failed; verify the NVIDIA driver and measurement dependencies"
            ) from exc
        try:
            if self.physical_index is not None:
                handle = pynvml.nvmlDeviceGetHandleByIndex(self.physical_index)
            else:
                from .dependencies import require_cuda

                properties = require_cuda(self.cuda_index).cuda.get_device_properties(
                    self.cuda_index
                )
                uuid = getattr(properties, "uuid", None)
                if uuid is None:
                    raise RuntimeError(
                        "CUDA UUID unavailable; set --nvml-device explicitly to identify the physical GPU"
                    )
                handle = pynvml.nvmlDeviceGetHandleByUUID(str(uuid))
            self.handle = handle
            self.identity = {
                "cuda_device": self.cuda_index,
                "nvml_uuid": str(pynvml.nvmlDeviceGetUUID(handle)),
                "name": str(pynvml.nvmlDeviceGetName(handle)),
                "selection": (
                    "explicit_physical_index"
                    if self.physical_index is not None
                    else "cuda_uuid"
                ),
            }
            return self
        except Exception as exc:
            pynvml.nvmlShutdown()
            if isinstance(exc, (RuntimeError, ValueError)):
                raise
            raise RuntimeError("NVML device selection failed") from exc
        except BaseException:
            pynvml.nvmlShutdown()
            raise

    def __exit__(self, *unused):
        self.nvml.nvmlShutdown()

    def energy_j(self):
        try:
            value = self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.handle) / 1000.0
        except Exception as exc:
            raise RuntimeError(
                "GPU energy counter unavailable; no zero-valued fallback is produced"
            ) from exc
        if not math.isfinite(value):
            raise RuntimeError("Invalid NVML energy counter")
        return value

    def sample(self):
        nv = self.nvml
        util = nv.nvmlDeviceGetUtilizationRates(self.handle)
        return {
            "monotonic_s": time.perf_counter(),
            "wall_time_s": time.time(),
            "power_w": nv.nvmlDeviceGetPowerUsage(self.handle) / 1000.0,
            "gpu_utilization_pct": util.gpu,
            "memory_utilization_pct": util.memory,
            "temperature_c": nv.nvmlDeviceGetTemperature(
                self.handle, nv.NVML_TEMPERATURE_GPU
            ),
            "sm_clock_mhz": nv.nvmlDeviceGetClockInfo(self.handle, nv.NVML_CLOCK_SM),
            "memory_clock_mhz": nv.nvmlDeviceGetClockInfo(
                self.handle, nv.NVML_CLOCK_MEM
            ),
        }


class PowerSampler:
    def __init__(self, device, interval_ms):
        if interval_ms <= 0:
            raise ValueError("Sampling interval must be positive")
        self.device, self.interval = device, interval_ms / 1000.0

    def __enter__(self):
        self.samples, self.error = [], None
        self.stop = Event()
        # A synchronous first query exposes unsupported hardware before work starts.
        self.samples.append(self.device.sample())

        def sample_loop():
            while not self.stop.wait(self.interval):
                try:
                    self.samples.append(self.device.sample())
                except Exception as exc:
                    self.error = exc
                    self.stop.set()

        self.thread = Thread(target=sample_loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        self.thread.join()
        if exc is None and self.error is not None:
            raise RuntimeError("Power sampling failed") from self.error
        if exc is None:
            self.samples.append(self.device.sample())
