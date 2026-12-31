import unittest
from types import SimpleNamespace
from unittest.mock import patch

from gputaskman import nvml as nvml_mod
from gputaskman import pdh, wslhost
from gputaskman.pdh import AdapterGpu


class NvmlPdhWslhostGuardsTests(unittest.TestCase):
    def test_nvml_unreadable_throttle_returns_none_not_empty_list(self):
        def unsupported(_h):
            raise RuntimeError("not supported")

        api = SimpleNamespace(
            NVML_TEMPERATURE_GPU=0,
            NVML_CLOCK_SM=0,
            NVML_CLOCK_MEM=1,
            NVML_CLOCK_VIDEO=2,
            NVML_PCIE_UTIL_RX_BYTES=0,
            NVML_PCIE_UTIL_TX_BYTES=1,
            nvmlMemory_v2=2,
            nvmlInit=lambda: None,
            nvmlShutdown=lambda: None,
            nvmlDeviceGetCount=lambda: 1,
            nvmlDeviceGetHandleByIndex=lambda _i: "h0",
            nvmlSystemGetDriverVersion=lambda: "550.0",
            nvmlSystemGetCudaDriverVersion_v2=lambda: 12040,
            nvmlDeviceGetName=lambda _h: "RTX 4090",
            nvmlDeviceGetPciInfo=lambda _h: SimpleNamespace(busId=b"0000:01:00.0"),
            nvmlDeviceGetDriverModel=lambda _h: (0, 0),
            nvmlDeviceGetMemoryInfo=lambda *_a: SimpleNamespace(total=24 << 30, used=1 << 30, free=23 << 30, reserved=0),
            nvmlDeviceGetUtilizationRates=lambda _h: None,
            nvmlDeviceGetEncoderUtilization=lambda _h: None,
            nvmlDeviceGetDecoderUtilization=lambda _h: None,
            nvmlDeviceGetTemperature=lambda *_a: None,
            nvmlDeviceGetPowerUsage=lambda _h: None,
            nvmlDeviceGetEnforcedPowerLimit=lambda _h: None,
            nvmlDeviceGetFanSpeed=lambda _h: None,
            nvmlDeviceGetPerformanceState=lambda _h: None,
            nvmlDeviceGetClockInfo=lambda *_a: None,
            nvmlDeviceGetMaxClockInfo=lambda *_a: None,
            nvmlDeviceGetPcieThroughput=lambda *_a: None,
            nvmlDeviceGetCurrPcieLinkGeneration=lambda _h: None,
            nvmlDeviceGetCurrPcieLinkWidth=lambda _h: None,
            nvmlDeviceGetCurrentClocksEventReasons=unsupported,
            nvmlDeviceGetCurrentClocksThrottleReasons=unsupported,
            nvmlDeviceGetCudaComputeCapability=lambda _h: None,
        )
        with patch.object(nvml_mod, "N", api):
            reader = nvml_mod.Nvml()
            try:
                dev = reader.sample()[0]
            finally:
                reader.close()
        self.assertIsNone(dev.throttle)

    def test_pdh_validators_reject_bool_and_oversized_int(self):
        self.assertFalse(pdh.valid_memory_counter(True))
        self.assertFalse(pdh.valid_memory_counter(False))
        self.assertFalse(pdh.valid_engine_counter(True))
        self.assertFalse(pdh.valid_engine_counter(False))
        self.assertFalse(pdh.valid_engine_counter(10**400))
        self.assertTrue(pdh.valid_memory_counter(0))
        self.assertTrue(pdh.valid_engine_counter(50.0))

    def test_wslhost_rejects_bool_and_oversized_int_without_overflow(self):
        sample = wslhost.HostSample(taken=1.0, adapters={1: AdapterGpu(dedicated=1024.0)})
        self.assertIsNone(wslhost.match_adapter(sample, True))
        self.assertIsNone(wslhost.match_adapter(sample, 10**400))
        tracker = wslhost.ContextTracker(path="/nonexistent/cache.json", boot_id="b")
        res, _status = tracker.update(1, [0.0], [(42, 10**400), (43, True)], now=10.0)
        self.assertIsInstance(res, dict)
        self.assertEqual(tracker.starts, {})


if __name__ == "__main__":
    unittest.main()
