"""Opt-in eager C2 verification. Never publish a candidate cache or mutate carry."""

import torch
import torch.distributed as dist


def _gather(x, group):
    out = x.new_empty((dist.get_world_size(group) * len(x), x.shape[1]))
    dist.all_gather_into_tensor(out, x.contiguous(), group=group)
    return out


def candidate(local, req, pos, pad, lengths, state, pool_pairs, group):
    """Exchange FP32 predecessors, then gather at finish()'s BF16 boundary.

    Return candidate norm inputs and exact FP32 carry rows. The caller keeps
    the original global Norm, Index K GEMM shape and both cache stores.
    """
    size, rank = dist.get_world_size(group), dist.get_rank(group)
    n = sum(lengths)
    rows = (n + size - 1) // size
    assert local.dtype == torch.float32 and len(pos) == n and n > 0
    send = local.new_zeros((rows, local.shape[1]))
    count = len(range(rank, n, size))
    send[:count].copy_(local[:count])
    previous = torch.empty_like(send)
    # Under interleave, row i-1 lives on the previous rank. Rank 0 also
    # needs a one-row shift. All ranks participate, including empty shards.
    peers = [dist.get_global_rank(group, (rank + step) % size) for step in (1, -1)]
    ops = [
        dist.P2POp(dist.isend, send, peers[0], group),
        dist.P2POp(dist.irecv, previous, peers[1], group),
    ]
    for work in dist.batch_isend_irecv(ops):
        work.wait()
    if not rank:
        previous = previous.roll(1, 0)
    idx = torch.arange(rows, device=pos.device)[:count] * size + rank
    prev = (idx - 1).clamp_min(0)
    adjacent = (
        (idx > 0)
        & (req[idx] == req[prev])
        & ~pad[idx]
        & ~pad[prev]
        & (pos[idx] == pos[prev] + 1)
    )
    read_pos = (pos[idx] - 1).masked_fill(pad[idx], -1)
    carry = state.get_state_by_state_loc(
        state.translate_from_req_position_to_state_loc(req[idx], read_pos)
    )
    pred = torch.where(
        adjacent[:, None], previous[:count], torch.cat((carry.kv, carry.score), dim=-1)
    )
    paired = torch.stack((pred, send[:count]), 1)
    pooled = pool_pairs(*paired.chunk(2, dim=-1))
    wire = pooled.new_zeros((rows, pooled.shape[-1]), dtype=torch.bfloat16)
    wire[:count].copy_(pooled)
    global_rows = (
        _gather(wire, group).view(size, rows, -1).transpose(0, 1).flatten(0, 1)[:n]
    )

    # Each replicated ring needs the original FP32 tail, including an
    # unmatched last token. Build the same communication plan on every rank.
    owners = [[] for _ in range(size)]
    end = 0
    for length in lengths:
        end += length
        for i in range(end - min(length, state.ring_size), end):
            owners[i % size].append(i)
    width = max(map(len, owners))
    order = torch.tensor(
        [i for part in owners for i in part + [-1] * (width - len(part))],
        device=pos.device,
        dtype=torch.long,
    )
    mine = order.view(size, width)[rank].clamp_min(0) // size
    return global_rows, order, _gather(send[mine], group)


def verify(result, pooled, kv, score, req, pad, ring, group, layer_id):
    actual, order, tails = result
    keep = ~pad
    if len(req) > ring:
        keep[:-ring] &= (req[:-ring] != req[ring:]) | pad[ring:]
    covered = torch.zeros_like(keep, dtype=torch.int32)
    covered.scatter_add_(0, order.clamp_min(0), (order >= 0).int())
    expected_tail = torch.cat((kv[order], score[order]), dim=-1)
    tail_diff = (expected_tail.view(torch.int32) != tails.view(torch.int32)).any(1)
    checks = torch.stack(
        [
            (
                actual.view(torch.int16) != pooled.to(torch.bfloat16).view(torch.int16)
            ).any(),
            (keep & (covered != 1)).any(),
            ((order >= 0) & tail_diff).any(),
        ]
    ).int()
    dist.all_reduce(checks, op=dist.ReduceOp.MAX, group=group)
    if checks.any().item():
        raise RuntimeError(
            f"C2 mismatch layer={layer_id} norm_input/coverage/carry={checks.tolist()}"
        )
    print(f"c2_shadow_pass_layer={layer_id} rows={len(req)}", flush=True)
