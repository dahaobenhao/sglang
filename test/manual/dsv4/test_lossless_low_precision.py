"""CPU tests for the V4.1 CP8 Prefill switch."""

import os
import unittest
from unittest.mock import patch

from sglang.srt.environ import envs, lossless_low_precision


@patch.dict(os.environ, {}, clear=True)
class TestLosslessLowPrecision(unittest.TestCase):
    def test_independent_controls(self):
        self.assertEqual(lossless_low_precision(), ("off", False, "off"))
        envs.SGLANG_V41_CP_PACKED_C1.set("verify")
        envs.SGLANG_V41_CP8_SWA.set("on")
        self.assertEqual(lossless_low_precision(), ("verify", False, "on"))
        envs.SGLANG_DSV41_PAIR_CP.set(True)
        self.assertEqual(lossless_low_precision(), ("verify", True, "on"))

    def test_master_overrides_legacy_settings(self):
        switch = envs.SGLANG_ENABLE_LOSSLESS_LOW_PRECISION
        envs.SGLANG_DSV41_PAIR_CP.set(False)
        with switch.override("1"):
            self.assertEqual(lossless_low_precision(), ("on", True, "on"))
        with switch.override("verify"):
            self.assertEqual(lossless_low_precision(), ("verify", True, "verify"))
        envs.SGLANG_V41_CP_PACKED_C1.set("on")
        envs.SGLANG_DSV41_PAIR_CP.set(True)
        envs.SGLANG_V41_CP8_SWA.set("on")
        with switch.override("0"):
            self.assertEqual(lossless_low_precision(), ("off", False, "off"))
        self.assertEqual(lossless_low_precision(), ("on", True, "on"))

    def test_invalid_mode_and_shadow(self):
        with envs.SGLANG_ENABLE_LOSSLESS_LOW_PRECISION.override("invalid"):
            with self.assertRaisesRegex(ValueError, "LOSSLESS_LOW_PRECISION"):
                lossless_low_precision()
        os.environ["SGLANG_C2_SHADOW"] = "1"
        for mode in ("1", "verify"):
            with envs.SGLANG_ENABLE_LOSSLESS_LOW_PRECISION.override(mode):
                with self.assertRaisesRegex(ValueError, "C2_SHADOW"):
                    lossless_low_precision()


if __name__ == "__main__":
    unittest.main()
