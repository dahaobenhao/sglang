"""Eager interleaved CP8 C1. Send the V4 cache bytes and optional FP4 index."""

import torch
import triton
import triton.language as tl

from .packed_swa import wire_rows

_seen = set()


@triton.jit
def _scatter(
    rows,
    loc,
    kv,
    idx,
    PAGE: tl.constexpr,
    STRIDE: tl.constexpr,
    IPAGE: tl.constexpr,
    WIDTH: tl.constexpr,
):
    i = tl.program_id(0)
    slot = tl.load(loc + i).to(tl.int64)
    if slot < 0:
        return
    page = (slot // PAGE) * STRIDE
    off = slot % PAGE
    src = rows + i * WIDTH
    x = tl.arange(0, 1024)
    data = tl.load(src + x, mask=x < 576, other=0)
    tl.store(kv + page + off * 576 + x, data, mask=x < 576)
    y = tl.arange(0, 8)
    scales = tl.load(src + 576 + y, mask=y < 7, other=0)
    tl.store(kv + page + PAGE * 576 + off * 8 + y, scales, mask=y < 7)
    if WIDTH == 652:
        dest = idx + (slot // IPAGE) * IPAGE * 68
        j = slot % IPAGE
        u = tl.arange(0, 64)
        v = tl.arange(0, 4)
        tl.store(dest + j * 64 + u, tl.load(src + 584 + u))
        tl.store(dest + IPAGE * 64 + j * 4 + v, tl.load(src + 648 + v))


def scatter(rows, slots, kv, page, idx, ipage):
    width = 584 if idx is None else 652
    if (
        rows.dtype != torch.uint8
        or rows.shape != (slots.numel(), width)
        or not rows.is_contiguous()
        or kv.dtype != torch.uint8
        or kv.ndim != 2
        or not kv.is_contiguous()
        or kv.size(1) < page * 584
        or slots.dtype not in (torch.int32, torch.int64)
        or (
            idx is not None
            and (
                idx.dtype != torch.uint8
                or idx.ndim != 2
                or not idx.is_contiguous()
                or idx.size(1) != ipage * 68
            )
        )
    ):
        raise ValueError("invalid C1 cache or wire layout")
    if slots.numel():
        _scatter[(slots.numel(),)](
            rows,
            slots.contiguous(),
            kv,
            idx if idx is not None else kv,
            page,
            kv.stride(0),
            ipage,
            width,
        )


def pack(kv, page, idx, ipage, n):
    data = wire_rows(kv, page, n)
    if idx is None:
        return data
    payload = idx[:, : ipage * 64].reshape(-1, 64)[:n]
    scales = idx[:, ipage * 64 :].reshape(-1, 4)[:n]
    return torch.cat((data, payload, scales), dim=1)


class _Scratch:
    """Redirect the ordinary C1 writer to dense temporary pages."""

    def __init__(self, layout, page, ipage, n, device):
        self.layout, self.page, self.ipage = layout, page, ipage
        self.kv = torch.zeros(
            ((n + page - 1) // page, layout.page_bytes(page)),
            dtype=torch.uint8,
            device=device,
        )
        self.idx = None
        if ipage:
            self.idx = self.kv.new_zeros(((n + ipage - 1) // ipage, ipage * 68))

    def get_extra_key_layout(self, layer_id):
        return self.layout

    def set_extra_key_buffer_fused(self, layer_id, loc, cache_k):
        from sglang.kernels.ops.attention.dsv4 import fused_store_cache

        fused_store_cache(
            input=cache_k,
            cache=self.kv,
            indices=loc,
            page_size=self.page,
            type="flashmla",
            layout=self.layout,
            freqs_cis=None,
        )

    def set_index_k_fp4(self, layer_id, loc, cache_k):
        from sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache import (
            store_fp4_index_k_cache,
        )

        store_fp4_index_k_cache(
            input=cache_k, cache=self.idx, loc=loc, page_size=self.ipage, rne=True
        )


def gather_store(backend, layer, local, pos, batch, rank, mode):
    from sglang.srt.layers.cp.utils import cp_materialize_global_token_order

    pool = backend.token_to_kv_pool
    lid = layer.layer_id
    layout = pool.get_extra_key_layout(lid)
    n = pos.numel()
    index = layer.indexer
    indexed = index is not None and index.owns_k
    # All decisions affecting collective order must be identical on every rank.
    if (
        layout.value != "v4"
        or pool.uniform_fp8
        or local.dtype != torch.bfloat16
        or n < 8
        or n != int(batch.attn_cp_metadata.total_seq_lens)
        or tuple(
            batch.attn_cp_metadata.per_rank_logical_token
            or batch.attn_cp_metadata.per_rank_actual_token
        )
        != tuple(len(range(i, n, 8)) for i in range(8))
        or (
            indexed
            and (
                index.index_head_dim != 128
                or n // 8 <= index.wk_small_max_m
                or not pool._indexer_pool(1).index_k_rne
            )
        )
    ):
        return False
    page = pool.get_extra_key_page_size(lid)
    ipage = pool.get_index_k_page_size(1) if indexed else 0
    slots = backend.forward_metadata.core_metadata.c1_out_loc[:n]
    stream = torch.cuda.current_stream()

    def dense(count):
        return torch.arange(count, device=local.device, dtype=slots.dtype)

    def encode(values, positions):
        count = positions.numel()
        scratch = _Scratch(layout, page, ipage, count, local.device)
        backend._low_ratio_write_group(
            layer, values[:count], dense(count), positions, store_pool=scratch
        )
        return scratch

    def gather(x):
        return cp_materialize_global_token_order(x.contiguous(), batch, stream)[:n]

    local_pos = pos[rank::8].contiguous()
    tmp = encode(local, local_pos)
    wire = pack(tmp.kv, page, tmp.idx, ipage, local_pos.numel())
    rows = gather(wire)
    if mode == "verify":
        ref = encode(gather(local), pos)
        actual = _Scratch(layout, page, ipage, n, local.device)
        scatter(rows, dense(n), actual.kv, page, actual.idx, ipage)
        if not torch.equal(ref.kv, actual.kv):
            raise RuntimeError(f"C1 KV byte mismatch layer={lid} rows={n}")
        if indexed and not torch.equal(ref.idx, actual.idx):
            raise RuntimeError(f"C1 Index K byte mismatch layer={lid} rows={n}")
        print(
            f"maas_v41_c1_parity=pass layer={lid} rows={n} indexed={indexed}",
            flush=True,
        )
    kv = pool.get_extra_key_buffer(lid).view(torch.uint8)
    idx = pool.get_index_k_with_scale_buffer(lid) if indexed else None
    scatter(rows, slots, kv, page, idx, ipage)
    if lid not in _seen:
        print(f"maas_v41_c1_packed={rows.size(1)} layer={lid}", flush=True)
        _seen.add(lid)
    return True
