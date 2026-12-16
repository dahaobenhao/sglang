"""CPU checks for CP8 ownership and the reproducibility flags."""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.cp.pair import build_pair_plan
from sglang.srt.layers.quantization import fp8_utils as fp8


def test_pin_cutlass():
    backend = SimpleNamespace(is_flashinfer_cutlass=lambda: True)
    raw = SimpleNamespace(is_backend_supported=lambda *args: True)
    with (
        patch.object(fp8, "_raw_flashinfer_mm_mxfp8", raw, create=True),
        patch.object(fp8, "get_device_sm", return_value=120),
    ):
        with envs.SGLANG_SM120_PIN_MXFP8_CUTLASS.override(False):
            assert fp8.dispatch_block_fp8_mxfp8_linear(backend) is fp8._b12x_or_cutlass_mxfp8_linear
        with envs.SGLANG_SM120_PIN_MXFP8_CUTLASS.override(True):
            op = fp8.dispatch_block_fp8_mxfp8_linear(backend)
            assert op.func is fp8.flashinfer_mxfp8_blockscaled_linear
            assert op.keywords == {"backend": "cutlass", "pin_tactic": True}


def test_original_owners_and_partner_exchange():
    for prefix, lens in [
        ([0], [4096]),
        ([4097], [4097]),
        ([68, 131], [2021, 2112]),
        ([7, 322, 55], [1, 1, 8191]),
    ]:
        total = sum(lens)
        rows = torch.arange(total)
        plans = [
            build_pair_plan(prefix, lens, r, 8, (total + 7) // 8, 2, "cpu")
            for r in range(8)
        ]
        outgoing = [
            rows[r::8][p.send_local].split(p.send_sizes) for r, p in enumerate(plans)
        ]
        for r, plan in enumerate(plans):
            local = rows[r::8]
            assert torch.equal(plan.shard(rows), local)
            received = [parts[r] for parts in outgoing]
            assert list(map(len, received)) == plan.recv_sizes
            active = torch.ones(len(plan.pair_local), dtype=torch.bool)
            active[plan.carried_local] = False
            other = torch.cat(received)[plan.remote_slot[active]]
            mine = local[plan.pair_local[active]]
            left = plan.use_local_left[active].bool()
            assert torch.equal(other - mine, left.long() * 2 - 1)
