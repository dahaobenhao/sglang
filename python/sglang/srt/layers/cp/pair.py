"""DSV4.1 eager prefill with balanced pair work and unchanged interleaved queries."""

import functools
import logging
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class PairPlan:
    # Q rows in original batch order, followed by distinct metadata padding rows.
    local_index: torch.Tensor
    gather_index: torch.Tensor
    q_lens: list[int]
    counts: list[int]
    last_rows: list[tuple[int, int]]
    # One record per completed pair. A leading odd position uses the request ring.
    pair_local: torch.Tensor
    carried_local: torch.Tensor
    carried_global: torch.Tensor
    odd_global: torch.Tensor
    latent_index: torch.Tensor
    # Replicate the same final ring rows as _low_ratio_pair_partners, including
    # the even position pending at a chunk boundary and wider speculative rings.
    ring_size: int
    state_local: torch.Tensor
    state_global: torch.Tensor
    state_index: torch.Tensor
    packet_rows: int
    send_local: torch.Tensor
    remote_slot: torch.Tensor
    use_local_left: torch.Tensor
    send_sizes: list[int]
    recv_sizes: list[int]

    def shard(self, x):
        return x.index_select(0, self.local_index[: sum(self.q_lens)])


def build_pair_plan(prefix, extend, rank, size, capacity, ring_size, device):
    """Plan once per forward. All rank decisions depend only on CPU lengths.

    Keep original local rows and never join two requests. The first row of a
    continuation can be the second half of a pair, even at flattened row 0.
    """
    prefix = np.asarray(prefix, dtype=np.int64)
    extend = np.asarray(extend, dtype=np.int64)
    if (
        not len(extend)
        or len(prefix) != len(extend)
        or np.any(extend <= 0)
        or np.any(prefix < 0)
    ):
        return None
    ends = extend.cumsum()
    total = int(ends[-1])
    # Keep small extends outside the validated prefill range on stock CP.
    if total < 4096:
        return None
    req = np.repeat(np.arange(len(extend)), extend)
    offset = np.arange(total) - (ends - extend)[req]
    pos = prefix[req] + offset
    # Retain the original CP rank for all model operations including the
    # MoE reduce-scatter. Only exchange one projected row per completed pair.
    owner = np.arange(total) % size

    def pack(owners):
        counts = np.bincount(owners, minlength=size)
        # Stable rank-local ordinal without sorting token IDs.
        slot = np.empty_like(owners)
        for r, n in enumerate(counts):
            slot[owners == r] = np.arange(n)
        return counts, slot

    counts, slot = pack(owner)
    # Keep the original CP scratch bound and avoid an empty rank skipping a
    # collective. Tiny or very skewed batches take the original interleave path.
    if counts.min() == 0 or counts.max() > capacity:
        return None
    local = np.flatnonzero(owner == rank)
    q_lens = np.bincount(req[local], minlength=len(extend)).tolist()
    pad_start = total + rank * capacity - int(counts[:rank].sum())
    padded = np.r_[local, np.arange(pad_start, pad_start + capacity - len(local))]
    odd = np.flatnonzero(pos % 2)
    from_ring = offset[odd] == 0
    # Alternate the receiver every CP stride to balance the pair work.
    local_left = ((odd // size) % 2 == 0) & ~from_ring
    odd_owner = (odd - local_left.astype(np.int64)) % size
    other = odd - (~local_left).astype(np.int64)
    src = other % size
    mine_mask = odd_owner == rank
    send = np.flatnonzero((src == rank) & ~from_ring)
    recv = np.flatnonzero(mine_mask & ~from_ring)
    send = send[np.argsort(odd_owner[send], kind="stable")]
    recv = recv[np.argsort(src[recv], kind="stable")]
    send_sizes = np.bincount(odd_owner[send], minlength=size).tolist()
    recv_sizes = np.bincount(src[recv], minlength=size).tolist()
    remote = np.zeros(len(odd), dtype=np.int64)
    remote[recv] = np.arange(len(recv))
    n_pairs, pair_slot = pack(odd_owner)
    mine = odd[odd_owner == rank]
    carry = np.flatnonzero(offset[mine] == 0)
    tail = np.flatnonzero(offset >= (extend[req] - ring_size))
    tail_owner = owner[tail]
    n_state, state_slot = pack(tail_owner)
    # A pair consumes D BF16 values. One FP32 (KV, score) consumes 4D BF16
    # words. Both share a single all-gather; no precision loss on the ring.
    stride = int((n_pairs + 4 * n_state).max())
    # Include the additional FP32 partner exchange in the per-rank traffic bound.
    max_sends = int(np.bincount(src[~from_ring], minlength=size).max())
    if stride * (size - 1) + 4 * max_sends >= 4 * capacity * (size - 1):
        # Insufficient benefit when many requests need preserved ring rows.
        return None
    state_index = tail_owner * stride + n_pairs[tail_owner] + 4 * state_slot
    state_index = (state_index[:, None] + np.arange(4)).reshape(-1)

    # Pack all indices into one H2D transfer per forward.
    arrays = dict(
        local_index=padded,
        gather_index=owner * capacity + slot,
        pair_local=(mine - local_left[mine_mask].astype(np.int64)) // size,
        send_local=other[send] // size,
        remote_slot=remote[mine_mask],
        use_local_left=local_left[mine_mask].astype(np.int64),
        carried_local=carry,
        carried_global=mine[carry],
        odd_global=odd,
        latent_index=odd_owner * stride + pair_slot,
        state_local=slot[tail[tail_owner == rank]],
        state_global=tail,
        state_index=state_index,
    )
    indices = torch.from_numpy(np.concatenate(list(arrays.values()))).to(
        device=device, dtype=torch.long, non_blocking=True
    )
    parts = indices.split([len(v) for v in arrays.values()])
    return PairPlan(
        **dict(zip(arrays, parts)),
        q_lens=q_lens,
        counts=counts.tolist(),
        last_rows=list(zip(owner[ends - 1].tolist(), slot[ends - 1].tolist())),
        ring_size=ring_size,
        packet_rows=stride,
        send_sizes=send_sizes,
        recv_sizes=recv_sizes,
    )


@functools.lru_cache(maxsize=128)
def log_pair_transport(layer_id, rows, packet_rows):
    logging.getLogger(__name__).info(
        "CC2_PAIR_ACTIVE layer=%d rows=%d packet_rows=%d", layer_id, rows, packet_rows
    )


def gather_pair_latents(plan, compressor, projected, req, pos, state, gather):
    """Pool the existing local FP32 projection. Return only completed groups in global order."""
    assert plan.ring_size == state.ring_size
    assert projected.dtype == torch.float32
    dim = projected.shape[-1] // 2
    odd = plan.pair_local
    packet = torch.zeros(
        (plan.packet_rows, dim), dtype=torch.bfloat16, device=projected.device
    )
    import torch.distributed as dist
    from sglang.srt.layers.cp.interleave import get_parallel

    group = get_parallel().attn_cp_group
    group = getattr(group, "device_group", group)
    outgoing = projected.index_select(0, plan.send_local)
    nrecv = sum(plan.recv_sizes)
    incoming = projected.new_empty((max(nrecv, 1), 2 * dim))
    dist.all_to_all_single(
        incoming[:nrecv], outgoing, plan.recv_sizes, plan.send_sizes, group=group
    )
    if odd.numel():
        local = projected.index_select(0, odd)
        remote = incoming.index_select(0, plan.remote_slot)
        if plan.carried_local.numel():
            i = plan.carried_global
            loc = state.translate_from_req_position_to_state_loc(req[i], pos[i] - 1)
            old = state.get_state_by_state_loc(loc)
            remote.index_copy_(0, plan.carried_local, old.kv_score)
        is_left = plan.use_local_left.bool()[:, None]
        pairs = torch.stack(
            (torch.where(is_left, local, remote), torch.where(is_left, remote, local)),
            dim=1,
        )
        pooled = compressor.pool_pairs(*pairs.chunk(2, dim=-1))
        latent = compressor.finish(pooled)
        assert latent.dtype == packet.dtype
        packet[: len(odd)].copy_(latent)
    tail = projected.index_select(0, plan.state_local)
    packet[len(odd) : len(odd) + 4 * len(tail)].copy_(
        tail.view(torch.bfloat16).view(-1, dim)
    )
    full = gather(packet)
    # All reads of carried state precede any write, including across wraparound.
    i = plan.state_global
    loc = state.translate_from_req_position_to_state_loc(req[i], pos[i])
    raw = full.index_select(0, plan.state_index).view(torch.float32).view(-1, 2 * dim)
    state.kv_score_buffer.kv_score.index_copy_(0, loc, raw)
    return full.index_select(0, plan.latent_index)
