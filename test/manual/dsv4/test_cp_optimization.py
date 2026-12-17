"""CPU tests for CP Optimization on V4.1 Prefill."""

import os
import unittest
from unittest.mock import patch

from sglang.srt.environ import cp_optimization, envs


@patch.dict(os.environ, {}, clear=True)
class TestCPOptimization(unittest.TestCase):
    def test_compute_and_transport_are_independent(self):
        for cp in ("0", "1"):
            enabled = cp == "1"
            envs.SGLANG_ENABLE_CP_OPTIMIZATION.set(cp)
            for transport, packing in (("0", "off"), ("1", "on"), ("verify", "verify")):
                envs.SGLANG_ENABLE_LOSSLESS_LOW_PRECISION.set(transport)
                with self.subTest(cp=cp, transport=transport):
                    self.assertEqual(
                        cp_optimization(),
                        (enabled, enabled, packing, transport != "0", packing),
                    )

    def test_unset_keeps_legacy_controls(self):
        self.assertEqual(cp_optimization(), (True, True, "off", False, "off"))
        envs.SGLANG_DSV41_PAIR_CP.set(True)
        self.assertEqual(cp_optimization(), (True, True, "off", True, "off"))

    def test_invalid_and_shadow(self):
        with envs.SGLANG_ENABLE_CP_OPTIMIZATION.override("typo"):
            with self.assertRaisesRegex(ValueError, "CP_OPTIMIZATION"):
                cp_optimization()
        os.environ["SGLANG_C2_SHADOW"] = "1"
        for mode in ("1", "verify"):
            with envs.SGLANG_ENABLE_LOSSLESS_LOW_PRECISION.override(mode):
                with self.assertRaisesRegex(ValueError, "C2_SHADOW"):
                    cp_optimization()


if __name__ == "__main__":
    unittest.main()
