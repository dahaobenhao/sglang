"""Run with TRITON_INTERPRET=1. CPU tests, no GPU or model required."""

import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from pathlib import Path

import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[3] / "python/sglang/srt/layers/attention")
)
from dsv4.packed_c1 import gather_store, pack, scatter


@unittest.skipUnless(os.getenv("TRITON_INTERPRET") == "1", "CPU interpreter")
class Layout(unittest.TestCase):
    def test_pages(self):
        torch.set_num_threads(1)
        torch.manual_seed(41)
        for p, q, n in [(16, 0, 9), (16, 8, 39), (256, 256, 259), (16, 16, 0)]:
            stride = ((584 * p + 575) // 576) * 576
            kv = torch.full(((n + 2 * p) // p, stride), 37, dtype=torch.uint8)
            idx = (
                torch.full(((n + 2 * q) // q, 68 * q), 37, dtype=torch.uint8)
                if q
                else None
            )
            ref = kv.clone()
            iref = None if idx is None else idx.clone()
            slots = torch.randperm(n + 1)[1:].to(torch.int64)
            if n:
                slots[-1] = -1
            rows = torch.randint(256, (n, 652 if q else 584), dtype=torch.uint8)
            rows[:, 583] = 0
            for i, s in enumerate(slots.tolist()):
                if s < 0:
                    continue
                k, j = divmod(s, p)
                ref[k, j * 576 : (j + 1) * 576] = rows[i, :576]
                ref[k, p * 576 + j * 8 : p * 576 + j * 8 + 7] = rows[i, 576:583]
                if q:
                    k, j = divmod(s, q)
                    iref[k, j * 64 : (j + 1) * 64] = rows[i, 584:648]
                    iref[k, q * 64 + j * 4 : q * 64 + j * 4 + 4] = rows[i, 648:]
            scatter(rows, slots, kv, p, idx, q)
            self.assertTrue(torch.equal(kv, ref))
            if q:
                self.assertTrue(torch.equal(idx, iref))
            full = pack(kv, p, idx, q, n + 1)
            self.assertTrue(torch.equal(full[slots[:-1]], rows[:-1]))
            # Reconstruct CP8 interleave across uneven shards, including scales.
            dense = torch.empty_like(full)
            for rank in range(8):
                shard = full[rank::8].contiguous()
                x = torch.zeros_like(kv)
                y = torch.zeros_like(idx) if q else None
                scatter(shard, torch.arange(len(shard), dtype=torch.int32), x, p, y, q)
                dense[rank::8] = pack(x, p, y, q, len(shard))
            self.assertTrue(torch.equal(full, dense))

    def test_verify_before_publication(self):
        layout = NS(value="v4", page_bytes=lambda p: p * 584)

        def forbidden(*a):
            self.fail("published before both caches matched")

        pool = NS(
            uniform_fp8=False,
            get_extra_key_layout=lambda _: layout,
            get_extra_key_page_size=lambda _: 16,
            get_index_k_page_size=lambda _: 16,
            _indexer_pool=lambda _: NS(index_k_rne=True),
            get_extra_key_buffer=forbidden,
            get_index_k_with_scale_buffer=forbidden,
        )

        def write(layer, values, slots, positions, store_pool):
            store_pool.idx[0, 0] = 1 if len(slots) == 8 else 0

        backend = NS(
            token_to_kv_pool=pool,
            _low_ratio_write_group=write,
            forward_metadata=NS(core_metadata=NS(c1_out_loc=torch.arange(8))),
        )
        layer = NS(
            layer_id=0, indexer=NS(owns_k=True, index_head_dim=128, wk_small_max_m=0)
        )
        batch = NS(
            attn_cp_metadata=NS(total_seq_lens=8, per_rank_logical_token=[1] * 8)
        )
        cp = NS(cp_materialize_global_token_order=lambda x, *a: x.repeat(8, 1))
        with (
            patch.dict(sys.modules, {"sglang.srt.layers.cp.utils": cp}),
            patch("torch.cuda.current_stream", return_value=None),
        ):
            args = (
                backend,
                layer,
                torch.zeros((1, 512), dtype=torch.bfloat16),
                torch.arange(8),
                batch,
                0,
                "verify",
            )
            with self.assertRaisesRegex(RuntimeError, "Index K byte mismatch"):
                gather_store(*args)
            layer.indexer.wk_small_max_m = 1
            self.assertFalse(gather_store(*args))


if __name__ == "__main__":
    unittest.main()
