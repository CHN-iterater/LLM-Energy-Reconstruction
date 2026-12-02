"""Hardware-failure orchestration tests use fake NVML, never a real device."""

import sys
from types import SimpleNamespace

import pytest

from llm_energy.measurement.nvml import NvmlDevice, PowerSampler


def test_driver_initialization_failure_is_an_actionable_error(monkeypatch):
    def missing_driver():
        raise Exception("NVML shared library missing")

    fake = SimpleNamespace(nvmlInit=missing_driver)
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    with pytest.raises(RuntimeError, match="NVML initialization failed"):
        with NvmlDevice(physical_index=0):
            pytest.fail("An unavailable device was accepted")


def test_device_lookup_failure_releases_nvml(monkeypatch):
    closed = []

    def missing_device(index):
        raise Exception("Device not found")

    fake = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlDeviceGetHandleByIndex=missing_device,
        nvmlShutdown=lambda: closed.append(True),
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    with pytest.raises(RuntimeError, match="device selection failed"):
        with NvmlDevice(physical_index=99):
            pytest.fail("An unavailable device was accepted")
    assert closed == [True]


def test_unsupported_counter_does_not_become_zero():
    def unsupported(handle):
        raise Exception("Counter unsupported")

    device = NvmlDevice()
    device.nvml = SimpleNamespace(nvmlDeviceGetTotalEnergyConsumption=unsupported)
    device.handle = object()
    with pytest.raises(RuntimeError, match="no zero-valued fallback"):
        device.energy_j()


def test_background_sampler_failure_is_propagated():
    calls = []

    def sample():
        calls.append(True)
        if len(calls) > 1:
            raise Exception("Sampling disconnected")
        return {"power_w": 20.0}

    with pytest.raises(RuntimeError, match="Power sampling failed"):
        with PowerSampler(SimpleNamespace(sample=sample), interval_ms=1) as sampler:
            assert sampler.stop.wait(2), "Fake sampling failure was not observed"
