"""torchrun --standalone --nproc-per-node=8 benchmark/cc2_pair/check_and_bench.py

CUDA/NCCL source-layer microbenchmark. Uses the SGLang CP backend methods and
real compressor, index K, RoPE, and FP4 rounding. Dense scratch tensors stand
in for the paged store. Downstream top-k and attention are reference checks,
outside the timed region. No checkpoint or inference server required.
"""

import argparse
import os
import statistics
from types import SimpleNamespace as NS

import torch
import torch.distributed as dist
from torch import nn
from sglang.kernels.ops.attention.dsv4.sparse_prefill_kernels import (
    combine_topk_swa_indices,
)

try:
    from sglang.kernels.ops.attention.flash_mla_interface import flash_mla_sparse_fwd
except ImportError:
    from sgl_kernel.flash_mla import flash_mla_sparse_fwd

from sglang.srt.layers.attention import deepseek_v4_backend as be
from sglang.srt.layers.attention.dsv4.dsv41_sparse import (
    DeepseekV41Compressor,
    DeepseekV41Indexer,
    RMSNorm,
)
from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import prefill_index_plan
from sglang.srt.layers.cp import base, interleave, padding, utils
from sglang.srt.mem_cache.deepseek_v4_compress_state import (
    CompressStatePool,
    KVAndScore,
)
from sglang.srt.model_executor.forward_mode import ForwardMode

BF = torch.bfloat16
device = "cuda"
H, D = 5120, 512
STRIDE = 65536


class Pool:
    def __init__(self, ring):
        self.state = CompressStatePool.__new__(CompressStatePool)
        self.state.ring_size = ring
        self.state.kv_score_buffer = KVAndScore(
            torch.empty((4 * ring + 1, 2 * D), device=device)
        )
        self.state.kv_score_buffer.clear()
        self.k = torch.zeros((2 * STRIDE, 128), dtype=BF, device=device)
        self.kv = torch.zeros((2 * STRIDE, D), dtype=BF, device=device)

    def get_attention_compress_states(self, layer_id):
        return self.state

    def get_extra_key_layout(self, layer_id):
        return NS(is_fp4=False)

    def set_index_k_fp4(self, layer_id, loc, cache_k):
        self.k.index_copy_(0, loc, cache_k)

    def set_extra_key_buffer_fused(self, layer_id, loc, cache_k):
        self.kv.index_copy_(0, loc, cache_k)


class Path:
    # Bind actual backend methods without constructing a server/model runner.
    for name in (
        "_forward_low_ratio_sources_cp",
        "_low_ratio_compress_torch",
        "_low_ratio_pair_partners",
        "_low_ratio_write_group",
    ):
        locals()[name] = getattr(be.DeepseekV4AttnBackend, name)

    saving = False

    def _low_ratio_store_latent(self, layer, latent, slots, group_pos, **kwargs):
        if self.saving:
            valid = slots > 0
            self.saved = (slots[valid], group_pos[valid], latent[valid])
        be.DeepseekV4AttnBackend._low_ratio_store_latent(
            self, layer, latent, slots, group_pos, **kwargs
        )

    def __init__(self, pair, ring=2):
        self.pair = pair
        self.token_to_kv_pool = Pool(ring)

    def prepare(self, reqs, prefix, lens, x):
        n = sum(lens)
        idx = torch.tensor(reqs, device=device)
        pos = torch.cat(
            [torch.arange(p, p + l, device=device) for p, l in zip(prefix, lens)]
        )
        req = torch.repeat_interleave(
            idx, torch.tensor(lens, device=device), output_size=n
        )
        raw = req * STRIDE + pos
        f = self.batch = NS(
            extend_seq_lens_cpu=lens,
            seq_lens_cpu=[p + l for p, l in zip(prefix, lens)],
            extend_seq_lens=torch.tensor(lens, device=device),
            positions=pos,
            extend_prefix_lens_cpu=prefix,
            req_pool_indices=idx,
            input_ids=torch.arange(n, device=device),
            attn_cp_metadata=None,
            forward_mode=ForwardMode.EXTEND,
            out_cache_loc=raw,
        )
        utils.prepare_cp_forward(f, pair_cp=self.pair)
        meta = f.attn_cp_metadata
        assert (meta.pair_plan is not None) == (self.pair and n >= 4096)
        self.x = strategy.shard_hidden_states(x, f)
        self.pos = strategy.shard_position_ids(pos, f)
        self.req = strategy.shard_position_ids(req, f)
        self.n = meta.per_rank_logical_token[rank]
        c2, lengths = be._low_ratio_compression_metadata(2, pos + 1, raw)

        def pad(t):
            return torch.nn.functional.pad(t, (0, sum(meta.per_rank_actual_token) - n))

        core = be.DSV4AttnMetadata(
            page_size=256,
            page_table=pad(req)[:, None],
            raw_out_loc=raw,
            cuda_int32_kwargs={},
            seq_lens_casual=pad(pos + 1),
            positions_casual=pad(pos),
            swa_page_indices=pad(raw)[:, None],
            swa_topk_lengths=pad((pos + 1).clamp_max(128)),
            index_topk=512,
            present_ratios=(2,),
            low_ratios=(2,),
            c2_out_loc=c2,
            c2_topk_lengths_clamp1=pad(lengths),
        )
        core.apply_cp_reindex(num_tokens=n, local_index=meta.local_index)
        self.forward_metadata = NS(core_metadata=core, late_layer_tail=None)
        self.slots = c2[c2 > 0]
        self.q_lens = (
            meta.pair_plan.q_lens
            if meta.pair_plan is not None
            else interleave.interleave_rows_per_request(lens, rank, size)
        )
        self.fwd = NS(
            layer=layer,
            x=self.x,
            q_lora=None,
            positions=self.pos,
            forward_batch=f,
            run_compressor=True,
            run_indexer=False,
        )

    def run(self):
        self._forward_low_ratio_sources_cp(**vars(self.fwd))

    def gather(self, y):
        return strategy.gather_hidden_states(y.contiguous(), self.batch, None)

    def downstream(self, x):
        # Cross-check SGLang’s prefill index plan against the original request coordinates.
        core = self.forward_metadata.core_metadata
        core.c2_sparse_raw_indices = None
        z = self.n
        p = self.pos[:z]
        r = self.req[:z]
        inputs = NS(
            compress_ratio=2,
            positions=p,
            seq_lens_cpu=self.batch.seq_lens_cpu,
            rows_per_request=self.q_lens,
            rows_per_request_device=torch.tensor(self.q_lens, device=device),
        )
        plan = prefill_index_plan(inputs)
        same("positions", core.positions_casual[:z], p)
        same("query rows", core.page_table[:z, 0], r)
        same("SWA slots", core.swa_page_indices[:z, 0], r * STRIDE + p)
        same(
            "Q lengths",
            torch.repeat_interleave(
                self.batch.req_pool_indices,
                inputs.rows_per_request_device,
                output_size=z,
            ),
            r,
        )
        same("restore", self.gather(self.x), x)
        pool = self.token_to_kv_pool
        # Use per-query lengths from SGLang; only the newest complete pairs are visible.
        visible = (p + 1) // 2
        if plan is not None:
            same("visible", plan.compress_lens.long(), visible)
            starts = torch.tensor(
                [0] + [v // 2 for v in self.batch.seq_lens_cpu[:-1]], device=device
            ).cumsum(0)
            same(
                "index offsets",
                plan.request_starts.long(),
                torch.repeat_interleave(
                    starts, inputs.rows_per_request_device, output_size=z
                ),
            )
        cols = torch.arange(max(8, max(self.batch.seq_lens_cpu) // 2), device=device)
        keys = r[:, None] * (STRIDE // 2) + cols
        scores = (pool.k[keys].float() * self.x[:z, None, :128].float()).sum(-1)
        top = scores.masked_fill(cols >= visible[:, None], -torch.inf).topk(8).indices
        hit = torch.arange(8, device=device) < visible[:, None]
        top = top.masked_fill(~hit, -1)
        compressed = pool.kv[r[:, None] * (STRIDE // 2) + top.clamp_min(0)]
        swa_pos = p[:, None] - torch.arange(128, device=device)
        swa = self.swa[r[:, None], swa_pos.clamp_min(0)]
        mask = torch.cat((hit, swa_pos >= 0), 1)
        kv = torch.cat((compressed, swa), 1).float()
        logits = (self.x[:z, None, :D].float() * kv).sum(-1) / D**0.5
        out = (logits.masked_fill(~mask, -torch.inf).softmax(1)[..., None] * kv).sum(1)
        # Test the actual sparse SWA merge and BF16 FlashMLA kernel as well.
        starts = torch.tensor([0] + self.q_lens, device=device).cumsum(0).int()
        seq = torch.tensor(self.batch.seq_lens_cpu, device=device, dtype=torch.int32)
        rows = self.batch.req_pool_indices.int()
        combined, lengths = combine_topk_swa_indices(
            top.int(),
            starts,
            p.int(),
            seq,
            seq,
            rows * (STRIDE // 2),
            len(pool.kv) + rows * self.swa.shape[1],
            128,
            2,
            8,
        )
        same(
            "merge lengths",
            lengths.long(),
            visible.clamp_max(8) + (p + 1).clamp_max(128),
        )
        if torch.cuda.get_device_capability() == (12, 0):
            return self.gather(top), self.gather(out), self.gather(combined), None
        workspace = torch.cat((pool.kv, self.swa.flatten(0, 1)))[:, None, :]
        q = self.x[:z, None, :D].expand(-1, 64, -1).contiguous()
        result = flash_mla_sparse_fwd(
            q,
            workspace,
            combined[:, None, :],
            sm_scale=D**-0.5,
            d_v=D,
            topk_length=lengths,
        )[0]
        assert torch.isfinite(result).all()
        return (
            self.gather(top),
            self.gather(out),
            self.gather(combined),
            self.gather(result),
        )


def same(label, a, b):
    assert a.shape == b.shape and a.dtype == b.dtype, label
    if not torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    ):
        failure = a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)
        raise AssertionError(
            f"{label} rank={rank} different_bytes={failure.sum().item()}/{failure.numel()}"
        )


def compare(a, b):
    a.saving = b.saving = True
    a.run()
    b.run()
    a.saving = b.saving = False
    for label, l, r in zip(["slots", "group position", "latent"], a.saved, b.saved):
        same(label, l, r)
    same("expected slots", b.saved[0], b.slots)
    m, n = a.token_to_kv_pool, b.token_to_kv_pool
    same("ring", m.state.kv_score_buffer.kv_score, n.state.kv_score_buffer.kv_score)
    same("index K", m.k[1:], n.k[1:])
    same("KV", m.kv[1:], n.kv[1:])


def check_last_rows(path, lens):
    from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM

    f = path.batch
    f.batch_size = len(lens)
    local = strategy.shard_hidden_states(f.input_ids, f)
    lengths = [min(17, n) for n in lens]
    ends = torch.tensor(lens).cumsum(0).tolist()
    ids = torch.cat(
        [torch.arange(e - n, e, device=device) for e, n in zip(ends, lengths)]
    )
    tail = be.DeepseekV4AttnBackend._late_layer_tail_cp_layout(
        None, f, ids, torch.tensor(lengths, device=device)
    )
    compact = torch.nn.functional.pad(
        local[tail["local_token_indices"]], (0, tail["pad_rows"])
    )
    same(
        "compact tail",
        interleave.attn_cp_interleave_gather(compact)[tail["cp_metadata"].gather_index],
        ids,
    )
    for x, counts in [(local, None), (compact, tail["local_lens_cpu"])]:
        _, rows, order = DeepseekV4ForCausalLM._cp_last_output_plan(
            lens, size, rank, counts
        )
        same(
            "request ends",
            interleave.attn_cp_interleave_gather(x[rows])[order],
            torch.tensor(ends, device=device) - 1,
        )


def check():
    for ring in [2, 8]:
        ring_holder[0] = ring
        a, b = Path(False, ring), Path(True, ring)
        for path in [a, b]:
            path.swa = torch.zeros((4, 16384, D), dtype=BF, device=device)
        prefix = [0] * 4
        for reqs, lens in [
            ([1, 2], [131, 68]),
            ([2, 1], [2021, 2112]),
            ([1, 2], [2051, 2057]),
            ([2, 1], [95, 70]),
            ([1, 2, 3], [1, 129, 53]),
            ([3, 1, 2], [65, 189, 17]),
        ]:
            x = torch.randn(sum(lens), H, dtype=BF, device=device)
            for path in [a, b]:
                path.prepare(reqs, [prefix[r] for r in reqs], lens, x)
                check_last_rows(path, lens)
                swa = path.gather(path.x[:, :D])
                same("SWA", swa, x[:, :D])
                path.swa[
                    torch.repeat_interleave(
                        path.batch.req_pool_indices,
                        path.batch.extend_seq_lens,
                        output_size=len(x),
                    ),
                    path.batch.positions,
                ] = swa
            compare(a, b)
            t, o, c, f = a.downstream(x)
            u, v, d, g = b.downstream(x)
            same("topk", t, u)
            same("attention", o, v)
            same("SWA combined", c, d)
            if f is not None:
                same("FlashMLA", f, g)
            for r, l in zip(reqs, lens):
                prefix[r] += l
    dist.barrier()
    if rank == 0:
        print(
            "PASS bytewise ring, request ends, compact tail, index K, KV, Q mapping, SWA, reference TopK and attention, SWA merge"
            + (", FlashMLA" if f is not None else "; SKIP SM90/100 FlashMLA on SM120"),
            flush=True,
        )


def sample(path, count):
    dist.barrier()
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    for _ in range(count):
        path.run()
    end.record()
    end.synchronize()
    ms = torch.tensor(start.elapsed_time(end) / count, device=device)
    dist.all_reduce(ms, op=dist.ReduceOp.MAX)
    return ms.item()


def main():
    global rank, size, layer, strategy
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lengths", nargs="+", type=int, default=[4096, 8192, 16384, 32768]
    )
    parser.add_argument("--checkpoint")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--iters", type=int, default=15)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    size = dist.get_world_size()
    assert size == 8 and dist.get_rank() == rank
    torch.manual_seed(2457)
    strategy = interleave.InterleaveCPStrategy(size)
    ctx = NS(
        attn_cp_size=size,
        attn_cp_rank=rank,
        attn_cp_group=dist.group.WORLD,
        enable_cp_tp_group_sharing=False,
    )
    for module in [base, interleave, be, padding, utils]:
        module.get_parallel = lambda: ctx
    utils.get_cp_strategy = lambda: strategy
    interleave.attn_cp_all_gather_into_tensor = dist.all_gather_into_tensor
    interleave.is_allocation_symmetric = lambda: False
    from sglang.srt.mem_cache import deepseek_v4_memory_pool

    deepseek_v4_memory_pool.resolve_compress_state_ring_size = lambda _: ring_holder[0]
    global ring_holder
    ring_holder = [2]
    idx = DeepseekV41Indexer.__new__(DeepseekV41Indexer)
    nn.Module.__init__(idx)
    idx.owns_k = True
    idx.wk = nn.Linear(D, 128, bias=False, dtype=BF, device=device)
    idx.wk_small_max_m = 0
    idx.k_norm = RMSNorm(128, 1e-6).cuda()
    idx.rope_head_dim = 64
    layer = NS(
        layer_id=2,
        compress_ratio=2,
        rope_head_dim=64,
        indexer=idx,
        compressor=DeepseekV41Compressor(H, D, 2, 1e-6).cuda(),
        freqs_cis=torch.polar(
            torch.ones(STRIDE, 32, device=device),
            torch.randn(STRIDE, 32, device=device),
        ),
    )
    if rank == 0:
        print(
            torch.__version__,
            torch.cuda.get_device_name(),
            flash_mla_sparse_fwd.__module__,
            size,
            flush=True,
        )
    if args.checkpoint:
        if not args.check_only:
            parser.error("checkpoint checks require --check-only")
        import json
        from pathlib import Path as FilePath
        from safetensors import safe_open

        root = FilePath(args.checkpoint)
        mapping = json.loads((root / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        config = json.loads((root / "config.json").read_text())["text_config"]
        sources = [
            i
            for i in config["kv_source_layer_ids"]
            if config["compress_ratios"][i] == 2
        ]
        assert sources
        for lid in sources:

            def read(name):
                key = f"layers.{lid}.attn.{name}.weight"
                with safe_open(str(root / mapping[key]), framework="pt") as f:
                    return f.get_tensor(key)

            layer.layer_id = lid
            with torch.no_grad():
                layer.compressor.wkv_gate.weight.copy_(
                    torch.cat([read("compressor.wkv"), read("compressor.wgate")])
                )
                layer.compressor.norm.weight.copy_(read("compressor.norm"))
                layer.indexer.wk.weight.copy_(read("indexer.wk"))
                layer.indexer.k_norm.weight.copy_(read("indexer.k_norm"))
            check()
            ring_holder[0] = 2
            paths = [Path(False), Path(True)]
            for n in args.lengths:
                x = torch.randn(n, H, dtype=BF, device=device)
                for path in paths:
                    path.prepare([1], [0], [n], x)
                compare(*paths)
                dist.barrier()
                if rank == 0:
                    print(f"PASS source={lid} rows={n}", flush=True)
        dist.destroy_process_group()
        return
    check()
    ring_holder[0] = 2
    paths = [Path(False), Path(True)]
    for n in args.lengths:
        assert 4096 <= n < STRIDE
        x = torch.randn(n, H, dtype=BF, device=device)
        for path in paths:
            path.prepare([1], [0], [n], x)
        compare(*paths)
        dist.barrier()
        if rank == 0:
            print("PASS", n, flush=True)
    if not args.check_only:
        for n in args.lengths:
            x = torch.randn(n, H, dtype=BF, device=device)
            for path in paths:
                path.prepare([1], [0], [n], x)
            compare(*paths)
            dist.barrier()
            for path in paths:
                sample(path, 5)
            times = [[], []]
            for j in range(args.rounds):
                for k in [j % 2, 1 - j % 2]:
                    times[k].append(sample(paths[k], args.iters))
            if rank == 0:
                old, new = map(statistics.median, times)
                print(
                    f"N={n} old={old:.4f}ms new={new:.4f}ms speedup={old / new:.3f}x raw={times}",
                    flush=True,
                )
    dist.destroy_process_group()


if __name__ == "__main__":
    with torch.inference_mode():
        main()
