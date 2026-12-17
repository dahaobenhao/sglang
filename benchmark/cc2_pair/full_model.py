"""Numerical gate using the native one_batch runner and eager CP8."""

import sys
from sglang.srt.server_args import prepare_server_args


def arguments():
    return prepare_server_args(
        """--model-path /model --trust-remote-code --tp-size 8
        --attn-cp-size 8 --attn-dp-size 1 --ep-size 8 --enable-prefill-cp
        --cp-strategy interleave --disable-prefill-cuda-graph --disable-decode-cuda-graph
        --page-size 256 --disable-radix-cache --disable-overlap-schedule
        --disable-flashinfer-autotune --disable-shared-experts-fusion
        --context-length 65536 --max-running-requests 8 --mem-fraction-static 0.78
        --max-total-tokens 98304 --chunked-prefill-size 32768 --moe-runner-backend humming
        --moe-a2a-backend none --fp8-gemm-backend flashinfer_cutlass
        --dsa-paged-mqa-logits-backend deepgemm --enable-deepseek-v4-fp4-indexer
        --skip-tokenizer-init --skip-server-warmup --random-seed 2457
        --port 39671 --log-level info""".split()
        + ["--engram-config", '{"placement":"cpu","replication":"per_node"}']
    )


if __name__ == "__main__" and "--check" in sys.argv:
    args = arguments()
    args.resolve_once()
    print("CONFIG_OK")

# Each stage lists (request ID, appended tokens). Stage 2 reuses the actual
# request pool rows, never a synthetic prefix hit.
CASES = {
    "fallback": [[(0, 4095)]],
    "threshold": [[(0, 4096)]],
    "odd": [[(0, 4097)]],
    "cross": [[(0, 4097)], [(0, 4097)]],
    "reorder": [[(0, 131), (1, 68)], [(1, 2021), (0, 2112)], [(0, 2051), (1, 2057)]],
    "8k": [[(0, 8192)]],
    "16k": [[(0, 16384)]],
    "32k": [[(0, 32768)]],
}
SOURCES = (2, 8, 14)
C1_SOURCE = 20


def input_ids(r, n, start=0):
    import random

    g = random.Random(2457 + r)
    return [g.randrange(1024, 60000) for _ in range(start + n)][start:]


def install_capture():
    import torch
    from sglang.srt.layers.cp.utils import cp_materialize_global_token_order
    from sglang.srt.layers.attention.deepseek_v4_backend import (
        DeepseekV4AttnBackend as B,
    )

    original = B._forward_low_ratio_sources_cp
    records = {}
    from sglang.srt.layers.attention.dsv4 import packed_c1, packed_swa

    c1_store, swa_store = packed_c1.gather_store, packed_swa.gather_store

    def track_c1(backend, layer, *args, **kwargs):
        used = c1_store(backend, layer, *args, **kwargs)
        if used:
            records.setdefault("packed_c1", set()).add(layer.layer_id)
        return used

    def track_swa(layer, *args, **kwargs):
        result = swa_store(layer, *args, **kwargs)
        records.setdefault("packed_swa", set()).add(layer.layer_id)
        return result

    packed_c1.gather_store = track_c1
    packed_swa.gather_store = track_swa

    def capture(self, **kw):
        y = original(self, **kw)
        layer = kw["layer"]
        lid = layer.layer_id
        if lid not in (*SOURCES, C1_SOURCE) or self.forward_metadata.late_layer_tail is not None:
            return y
        f = kw["forward_batch"]
        meta = f.attn_cp_metadata
        assert len(meta.per_rank_actual_token) == 8
        core = self.forward_metadata.core_metadata
        pool = self.token_to_kv_pool
        out = records.setdefault(lid, {})
        out["pair"] = meta.pair_plan is not None
        if lid in SOURCES and out["pair"] and kw["run_compressor"] and layer.compressor is not None:
            assert layer.compressor.use_fused_gate, (
                "CC2 fell back to unfused projection"
            )
        if kw["run_compressor"] and layer.compressor is not None:
            slots = core.c1_out_loc if lid == C1_SOURCE else core.c2_out_loc
            slots = slots[: int(meta.total_seq_lens)]
            slots = slots[slots > 0].long()
            assert len(slots) > 0 and pool.get_extra_key_layout(lid).value == "v4"
            page = pool.get_extra_key_page_size(lid)
            buf = pool.get_extra_key_buffer(lid).view(torch.uint8)
            pg = (slots // page)[:, None]
            off = (slots % page)[:, None]
            out["kv"] = buf[pg, off * 576 + torch.arange(576, device=buf.device)].cpu()
            out["scales"] = buf[
                pg, page * 576 + off * 8 + torch.arange(7, device=buf.device)
            ].cpu()
            k, s = pool.get_low_ratio_index_k_fp4(lid, slots)
            out["index_k"], out["index_scales"] = k.cpu(), s.cpu()
            if lid in SOURCES:
                out["ring"] = pool.get_attention_compress_states(
                    lid
                ).kv_score_buffer.kv_score.cpu()
        if lid in SOURCES and kw["run_indexer"] and layer.indexer is not None:
            # Restore logical query order before comparing across layouts.
            raw = core.sparse_raw_indices(2)
            out["topk"] = cp_materialize_global_token_order(
                raw.contiguous(), f, torch.cuda.current_stream()
            ).cpu()
        return y

    original_topk = B._low_ratio_index_topk

    def capture_decode(self, layer, x, q_lora, req, pos, forward_batch, **kw):
        y = original_topk(self, layer, x, q_lora, req, pos, forward_batch, **kw)
        if forward_batch.forward_mode.is_decode():
            indices = self.forward_metadata.core_metadata.sparse_page_indices(
                layer.compress_ratio
            )
            records.setdefault("decode", {})[layer.layer_id] = indices.clone()
        return y

    B._low_ratio_index_topk = capture_decode
    B._forward_low_ratio_sources_cp = capture
    return records


def check_bytes(label, a, b):
    import torch

    if a.shape != b.shape or a.dtype != b.dtype:
        raise RuntimeError(f"{label}: incompatible shape/dtype")
    different = a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)
    if different.any():
        raise RuntimeError(
            f"{label}: {different.sum().item()} different bytes, first flat byte {different.flatten().byte().argmax().item()}"
        )
    if "logits" in label and not torch.isfinite(a).all():
        raise RuntimeError(f"{label}: nonfinite logits")


def load_rank(args, ports, rank):
    from sglang.benchmark import one_batch as mb

    mb.publish(
        args,
        role="scheduler",
        ranks=mb.SpawnRanks(
            world_rank=mb.spawn_world_rank(args, tp_rank=rank, pp_rank=0), gpu_id=rank
        ),
    )
    mb._init_process_global_configs()
    mb.configure_logger(args, prefix=f" TP{rank}")
    return mb.load_model(args, ports, rank, rank)


def worker(rank, args, ports):
    import torch, torch.distributed as dist
    from array import array
    from sglang.benchmark import one_batch as mb
    from sglang.srt.environ import envs, lossless_low_precision

    # Input is pretokenized. one_batch always constructs an otherwise unused tokenizer.
    mb.get_tokenizer = lambda *a, **k: None
    runner, _ = load_rank(args, ports, rank)
    log = print if rank == 0 else lambda *a, **kw: None
    assert dist.get_world_size() == 8
    records = install_capture()

    swa_layers = [
        m for m in runner.torch_runner.model.modules() if hasattr(m, "cp_swa_mode")
    ]
    assert swa_layers

    def one(stages, use_pair, *, verify=False):
        mode = ("verify" if verify else "1") if use_pair else "0"
        envs.SGLANG_ENABLE_LOSSLESS_LOW_PRECISION.set(mode)
        # SWA caches its mode at model construction. This test reuses the model.
        swa_mode = lossless_low_precision().swa
        for attn in swa_layers:
            attn.cp_swa_mode = swa_mode
        result = {}
        reqs = {}
        runner.clear()
        for lid in SOURCES:
            runner.torch_runner.token_to_kv_pool.get_attention_compress_states(
                lid
            ).kv_score_buffer.clear()
        for stage, items in enumerate(stages):
            records.clear()
            for r, n in items:
                if r not in reqs:
                    ids = array("q", input_ids(r, n))
                    req = mb.Req(
                        rid=str(r),
                        origin_input_text="",
                        origin_input_ids=ids,
                        sampling_params=mb.SamplingParams(
                            temperature=0, max_new_tokens=4
                        ),
                    )
                    req.full_untruncated_fill_ids = req.origin_input_ids
                    reqs[r] = req
                else:
                    req = reqs[r]
                    req.prefix_len = len(req.full_untruncated_fill_ids)
                    req.full_untruncated_fill_ids.extend(
                        input_ids(r, n, req.prefix_len)
                    )
                req.extend_end = len(req.full_untruncated_fill_ids)
                req.logprob_start_len = -1
            seq = [reqs[r] for r, n in items]
            tokens, logits, batch = runner.extend(seq)
            result[f"{stage}/prefill_logits"] = logits.detach().cpu().clone()
            result[f"{stage}/prefill_ids"] = tokens.cpu().clone()
            rows = sum(n for _, n in items)
            expected = use_pair and rows >= 4096
            c1 = C1_SOURCE in records.get("packed_c1", ())
            swa = len(records.get("packed_swa", ()))
            if not use_pair and (c1 or swa):
                raise RuntimeError("baseline unexpectedly used a packed path")
            if use_pair and rows >= 4096 and not swa:
                raise RuntimeError(f"missing packed SWA at {rows}")
            if use_pair and rows == 32768 and not c1:
                raise RuntimeError(f"missing packed C1 at {rows}")
            if use_pair:
                log("TRANSPORT", mode, rows, "C1", c1, "SWA", swa, flush=True)
            for name in ("kv", "scales", "index_k", "index_scales"):
                result[f"{stage}/{C1_SOURCE}/{name}"] = records[C1_SOURCE][name]
            for lid in SOURCES:
                rec = records[lid]
                if rec["pair"] != expected:
                    raise RuntimeError(
                        f"layer {lid}, {items}: pair={rec['pair']} expected={expected}"
                    )
                for name in ("kv", "scales", "index_k", "index_scales", "ring", "topk"):
                    result[f"{stage}/{lid}/{name}"] = rec[name]
                if not (rec["topk"] >= 0).any():
                    raise RuntimeError(f"layer {lid} has no valid production TopK")
        for step in range(3):
            records.clear()
            tokens, logits = runner.decode(tokens, batch)
            for layer_id, idx in records["decode"].items():
                result[f"decode_topk/{step}/{layer_id}"] = idx.cpu()
            result[f"decode_logits/{step}"] = logits.detach().cpu().clone()
            result[f"decode_ids/{step}"] = tokens.cpu().clone()
        runner.cleanup(batch)
        return result

    def compare(tag, a, b):
        if a.keys() != b.keys():
            raise RuntimeError(f"{tag}: different capture keys")
        failures = []
        for key in a:
            try:
                check_bytes(f"{tag}/{key}", a[key], b[key])
            except RuntimeError as error:
                failures.append(key)
                log("DIFF", str(error), flush=True)
                if "logits" in key:
                    x, y = a[key].float(), b[key].float()
                    log(
                        "LOGITS",
                        key,
                        "max_abs",
                        (x - y).abs().max().item(),
                        "top1",
                        x.argmax(-1).tolist(),
                        y.argmax(-1).tolist(),
                        flush=True,
                    )
        failing = torch.tensor([int(bool(failures))], device="cuda")
        dist.all_reduce(failing)
        if failing.item():
            raise RuntimeError(
                f"{tag}: {failing.item()} failing ranks, rank {rank} keys={failures}"
            )

    with torch.inference_mode():
        for label, stages in CASES.items():
            log("START_CASE", label, flush=True)
            a = one(stages, False)
            repeat = one(stages, False)
            compare(label + "/baseline_repeat", a, repeat)
            del repeat
            log("BASELINE_REPEAT_PASS", label, flush=True)
            if label == "32k":
                checked = one(stages, True, verify=True)
                compare(label + "/packed_verify", a, checked)
                del checked
                log("PACKED_VERIFY_PASS", label, flush=True)
            b = one(stages, True)
            compare(label + "/toggle", a, b)
            dist.barrier()
            log("NUMERIC_PASS", label, len(a), flush=True)
            del a, b
    dist.barrier()
    log("ALL_MODEL_CHECKS_PASSED", flush=True)
    mb.destroy_distributed_environment()


def verify():
    import torch.multiprocessing as mp
    from sglang.benchmark import one_batch as mb

    a = arguments()
    a.resolve_once()
    mb._set_envs_and_config(a)
    assert a.tp_size == 8
    mp.spawn(worker, args=(a, mb.PortArgs.init_new(a)), nprocs=8, join=True)


if __name__ == "__main__" and "--verify" in sys.argv:
    verify()


def preflight():
    import torch
    from sglang.benchmark import one_batch as mb
    from sglang.srt.layers.cp.pair import build_pair_plan
    from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend

    a = arguments()
    a.resolve_once()
    mb._set_envs_and_config(a)
    assert a.tp_size == 8 and torch.cuda.device_count() == 8
    ports = mb.PortArgs.init_new(a)
    install_capture()
    assert DeepseekV4AttnBackend._forward_low_ratio_sources_cp.__name__ == "capture"
    for label, stages in CASES.items():
        pref = {}
        for stage in stages:
            lens = [l for _, l in stage]
            n = sum(lens)
            cap = (n + 63) // 64 * 8
            p = [pref.get(i, 0) for i, _ in stage]
            plans = [build_pair_plan(p, lens, r, 8, cap, 2, "cpu") for r in range(8)]
            if n >= 4096:
                x = torch.arange(n)
                out = torch.stack(
                    [
                        torch.nn.functional.pad(
                            plan.shard(x), (0, cap - sum(plan.q_lens))
                        )
                        for plan in plans
                    ]
                )
                assert torch.equal(out.flatten()[plans[0].gather_index], x)
            else:
                assert all(plan is None for plan in plans)
            for i, l in stage:
                pref[i] = pref.get(i, 0) + l
        print("PLAN_OK", label, flush=True)
    x = torch.tensor([0.0, 1.0])
    check_bytes("logits", x, x)
    try:
        check_bytes("logits", x, -x)
    except RuntimeError:
        pass
    else:
        raise AssertionError("missed mismatch")
    print("PREFLIGHT_PASS", ports.nccl_port)


if __name__ == "__main__" and "--preflight" in sys.argv:
    preflight()


# Exercise the actual one_batch worker startup, stopping at weight construction.
def startup(rank, args, ports):
    from sglang.benchmark import one_batch as mb

    class Ready(Exception):
        pass

    def check_config(**kw):
        cfg = kw["model_config"].hf_config
        if cfg.model_type != "deepseek_v41" or int(cfg.hidden_size) != 5120:
            raise ValueError(f"Unsupported CC2 runner config {cfg.model_type}")
        print("WORKER_OK", rank, cfg.model_type, flush=True)
        raise Ready

    mb.ModelRunner = check_config
    try:
        load_rank(args, ports, rank)
    except Ready:
        import torch.distributed as dist

        dist.barrier()
        mb.destroy_distributed_environment()
        return
    raise RuntimeError("Expected the CUDA ModelRunner")


if __name__ == "__main__" and "--startup" in sys.argv:
    import torch.multiprocessing as mp
    from sglang.benchmark import one_batch as mb

    args = arguments()
    args.resolve_once()
    mb._set_envs_and_config(args)
    mp.spawn(startup, args=(args, mb.PortArgs.init_new(args)), nprocs=8, join=True)
    print("STARTUP_OK", flush=True)
