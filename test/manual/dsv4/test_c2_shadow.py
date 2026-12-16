"""Run with Python from the repository root. CPU/Gloo, no model required."""

import ast
from pathlib import Path
import tempfile
from types import SimpleNamespace
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

base = Path(__file__).resolve().parents[3] / "python/sglang/srt/layers/attention"
sys.path.insert(0, str(base / "dsv4"))
import c2_shadow as shadow  # noqa: E402


def source_method(path, name):
    # Load the actual reference implementation without importing the CUDA runtime.
    node = next(
        n
        for n in ast.walk(ast.parse(path.read_text()))
        if isinstance(n, ast.FunctionDef) and n.name == name
    )
    node.decorator_list = []
    ns = {
        "torch": torch,
        "Tuple": tuple,
        "KVAndScore": SimpleNamespace(
            from_kv_score=lambda **kw: torch.cat((kw["kv"], kw["score"]), -1)
        ),
    }
    exec(compile(ast.Module([node], []), str(path), "exec"), ns)
    return ns[name]


class State:
    def __init__(self, ring, d):
        self.ring_size = ring
        self.memory = torch.randn(8, ring, 2 * d)

    def translate_from_req_position_to_state_loc(self, req, pos):
        return req, pos % self.ring_size, pos >= 0

    def get_state_by_state_loc(self, loc):
        kv, score = self.memory[loc[:2]].chunk(2, -1)
        return SimpleNamespace(kv=kv, score=score)

    def set_state_by_state_loc(self, loc, values):
        req, idx, valid = loc
        self.memory[req[valid], idx[valid]] = values[valid]


def run(rank, url):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=8, init_method=url)
    group = dist.group.WORLD
    pool = source_method(base / "dsv4/dsv41_sparse.py", "pool_pairs")
    partners = source_method(
        base / "deepseek_v4_backend.py", "_low_ratio_pair_partners"
    )
    torch.manual_seed(71)
    for lengths in ([1], [7], [8], [9], [13, 2, 1], [65, 31, 7], [4096, 4095, 1]):
        for ring in (1, 2, 8):
            n = sum(lengths)
            state = State(ring, 512)
            x = torch.randn(n, 1024)
            req = torch.arange(len(lengths)).repeat_interleave(torch.tensor(lengths))
            pos = torch.cat(
                [torch.arange(length) + 3 + j for j, length in enumerate(lengths)]
            )
            pad = torch.zeros(n, dtype=torch.bool)
            result = shadow.candidate(
                x[rank::8], req, pos, pad, lengths, state, pool, group
            )
            proposed = state.memory.clone()
            _, order, tails = result
            live = order[order >= 0]
            proposed[req[live], pos[live] % ring] = tails[order >= 0]
            backend = SimpleNamespace(
                token_to_kv_pool=SimpleNamespace(
                    get_attention_compress_states=lambda layer_id: state
                )
            )
            kv, score = x.chunk(2, -1)
            pk, ps = partners(
                backend, layer_id=2, kv=kv, score=score, req=req, pos=pos, pad=pad
            )
            assert torch.equal(
                proposed.view(torch.int32), state.memory.view(torch.int32)
            )
            pooled = pool(torch.stack([pk, kv], 1), torch.stack([ps, score], 1))

            def verify():
                shadow.verify(result, pooled, *x.chunk(2, -1), req, pad, ring, group, 2)

            verify()
            if n == 1:
                for value in (result[0].view(torch.int16), result[2].view(torch.int32)):
                    if rank == 0:
                        value[0, 0] ^= 1
                    try:
                        verify()
                    except RuntimeError as e:
                        assert "C2 mismatch" in str(e)
                    else:
                        raise AssertionError("single-bit corruption accepted")
                    if rank == 0:
                        value[0, 0] ^= 1
    dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        mp.start_processes(
            run, args=(f"file://{tmp}/init",), nprocs=8, start_method="fork"
        )
