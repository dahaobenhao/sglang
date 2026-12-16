"""CP8 SWA transport for DeepSeek-V4.1-Flash-1017 on SM120."""

import torch
import triton
import triton.language as tl

_seen = set()


@triton.jit
def _scatter(rows, loc, cache, PAGE: tl.constexpr, STRIDE: tl.constexpr):
    i = tl.program_id(0)
    slot = tl.load(loc + i).to(tl.int64)
    if slot < 0:
        return
    page = (slot // PAGE) * STRIDE
    offset = slot % PAGE
    # V4 physical layout on SM120: a page of data followed by a page of scales.
    x = tl.arange(0, 1024)
    values = tl.load(rows + i * 584 + x, mask=x < 576, other=0)
    tl.store(cache + page + offset * 576 + x, values, mask=x < 576)
    y = tl.arange(0, 8)
    scales = tl.load(rows + i * 584 + 576 + y, mask=y < 7, other=0)
    tl.store(cache + page + PAGE * 576 + offset * 8 + y, scales, mask=y < 7)


def scatter(rows, loc, cache, page):
    if (
        rows.dtype != torch.uint8
        or cache.dtype != torch.uint8
        or rows.shape != (loc.numel(), 584)
        or cache.ndim != 2
        or not cache.is_contiguous()
        or not rows.is_contiguous()
    ):
        raise ValueError("unexpected V4.1 SM120 CP payload or page buffer")
    if loc.numel():
        _scatter[(loc.numel(),)](rows, loc.contiguous(), cache, page, cache.stride(0))


def wire_rows(pages, page, n):
    values = pages[:, : page * 576].reshape(-1, 576)[:n]
    scales = pages[:, page * 576 : page * 584].reshape(-1, 8)[:n]
    # The fused kernel writes only seven scale bytes. Zero the wire pad.
    rows = torch.cat((values, scales), dim=1)
    rows[:, -1].zero_()
    return rows


def gather_store(layer, pool, backend, batch, kv, positions, *, verify):
    from sglang.kernels.ops.attention.dsv4 import fused_k_norm_rope_flashmla
    from sglang.srt.layers.cp.utils import cp_materialize_global_token_order

    layout, page = pool.kv_layout, pool.swa_page_size
    if layout.value != "v4" or pool.uniform_fp8 or kv.dtype != torch.bfloat16:
        raise RuntimeError(
            "packed CP8 requires the SM120 V4-layout SWA pool and BF16 input"
        )
    stride = layout.page_bytes(page)

    def encode(x, pos):
        n = x.size(0)
        pages = x.new_empty(((n + page - 1) // page, stride), dtype=torch.uint8)
        if n:
            fused_k_norm_rope_flashmla(
                kv=x.contiguous(),
                kv_weight=layer.kv_norm.weight.data,
                eps=layer.eps,
                freqs_cis=layer.freqs_cis,
                positions=pos.contiguous(),
                out_loc=torch.arange(n, device=x.device, dtype=torch.int32),
                kvcache=pages,
                page_size=page,
                layout=layout,
            )
        return pages

    def gather(x):
        return cp_materialize_global_token_order(
            x.contiguous(), batch, torch.cuda.current_stream()
        )

    # positions is rank-local, including compact late-layer tails and CP padding.
    rows = gather(wire_rows(encode(kv, positions), page, kv.size(0)))
    loc = backend.get_swa_out_cache_loc(batch)
    cache = pool.get_swa_raw_buffer(layer.layer_id)
    if cache.stride(0) != stride:
        raise RuntimeError("unexpected SWA page stride")
    tail = backend.forward_metadata.late_layer_tail
    key = (layer.layer_id, tail is not None)
    if verify:
        # Verify every invocation, including compact tails, before publication.
        original = gather(kv)
        n = original.size(0)
        global_pos = tail.pos_global if tail is not None else batch.positions[:n]
        ref = encode(original, global_pos)
        actual = torch.zeros_like(ref)
        scatter(
            rows, torch.arange(n, dtype=torch.int32, device=kv.device), actual, page
        )
        if not torch.equal(wire_rows(ref, page, n), wire_rows(actual, page, n)):
            raise RuntimeError("V4.1 packed SWA differs from BF16 gather + fused store")
        print(
            f"maas_v41_swa_parity=pass rows={n} layer={key[0]} tail={key[1]}",
            flush=True,
        )
    if key not in _seen:
        print(f"maas_v41_swa_packed=584 layer={key[0]} tail={key[1]}", flush=True)
        _seen.add(key)
    scatter(rows, loc, cache, page)
