"""CPU-only checks. Run with TRITON_INTERPRET=1."""

import os
import unittest

import torch

from pathlib import Path
import sys

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[3] / "python/sglang/srt/layers/attention/dsv4"
    ),
)
from packed_swa import scatter, wire_rows  # noqa: E402


@unittest.skipUnless(
    os.environ.get("TRITON_INTERPRET") == "1", "requires Triton CPU interpreter"
)
class Layout(unittest.TestCase):
    def test_cp8(self):
        torch.set_num_threads(1)
        torch.manual_seed(41)
        for page, count in [(16, 0), (16, 1), (16, 139), (256, 259)]:
            stride = ((page * 584 + 575) // 576) * 576
            x = torch.randint(256, (count, 584), dtype=torch.uint8)
            x[:, -1] = 0
            gathered = torch.empty_like(x)
            for rank in range(8):
                local = x[rank::8]
                pages = torch.full(
                    ((len(local) + page - 1) // page, stride), 171, dtype=torch.uint8
                )
                for i, row in enumerate(local):
                    p, slot = divmod(i, page)
                    pages[p, slot * 576 : (slot + 1) * 576] = row[:576]
                    start = 576 * page + slot * 8
                    pages[p, start : start + 7] = row[576:583]
                gathered[rank::8] = wire_rows(pages, page, len(local))
            self.assertTrue(torch.equal(gathered, x))
            loc = torch.arange(count, dtype=torch.int32).flip(0)
            loc[1::5] = -1
            actual = torch.full(
                ((count + page - 1) // page, stride), 171, dtype=torch.uint8
            )
            expected = actual.clone()
            for i, dst in enumerate(loc.tolist()):
                if dst < 0:
                    continue
                p, slot = divmod(dst, page)
                expected[p, slot * 576 : (slot + 1) * 576] = x[i, :576]
                start = 576 * page + slot * 8
                expected[p, start : start + 7] = x[i, 576:583]
            scatter(gathered, loc, actual, page)
            self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
