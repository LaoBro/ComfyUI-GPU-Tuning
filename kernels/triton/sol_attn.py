"""gfx906 Sol-Attn: fused sparse attention with the comfy_kitchen eager semantics.

The routing prepass works on [B,H,N,N] block statistics (N = ceil(T/64)), never
on T^2 scores. The kernel gives each query block exactly one online softmax
over routed token keys and one pooled term per unrouted key block, so the whole
sequence stays in the denominator just like the reference.
"""

import torch
import triton
import triton.language as tl

BLOCK = 64
_LOG2E = 1.4426950408889634
LOG2E = tl.constexpr(_LOG2E)


def _pad_pool(x, n, lengths, reduce_sum):
    """(B,T,H,D) -> (B,N,H,D) block sum or mean over live rows."""
    b, t, h, d = x.shape
    pos = torch.arange(t, device=x.device)
    valid = (pos % BLOCK) < lengths[pos // BLOCK]
    x = x * valid.view(1, t, 1, 1)
    pad = n * BLOCK - t
    if pad:
        x = torch.cat([x, x.new_zeros(b, pad, h, d)], dim=1)
    pooled = x.view(b, n, BLOCK, h, d).sum(2)
    return pooled if reduce_sum else pooled / lengths.view(1, n, 1, 1)


@triton.jit
def _pool_qkv_kernel(Q, K, V, LEN, OQ, OK, OV,
                     T: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                     BLOCK: tl.constexpr):
    """Centroid(Q), mean(K) and sum(V) in one pass over the live block rows.

    Reading fp16 Q/K/V directly avoids materializing three [B,T,H,D] fp32
    copies that _pad_pool would need; at H3 shapes that is ~12 ms per call.
    """
    nblk = tl.program_id(0)
    h = tl.program_id(1)
    rows = nblk * BLOCK + tl.arange(0, BLOCK)
    cols = tl.arange(0, D)
    length = tl.load(LEN + nblk)
    valid = (tl.arange(0, BLOCK) < length)[:, None]
    off = (rows[:, None] * H + h) * D + cols[None, :]
    mask = (rows[:, None] < T) & valid
    qv = tl.load(Q + off, mask=mask, other=0.).to(tl.float32)
    kv = tl.load(K + off, mask=mask, other=0.).to(tl.float32)
    vv = tl.load(V + off, mask=mask, other=0.).to(tl.float32)
    ooff = (nblk * H + h) * D + cols
    tl.store(OQ + ooff, tl.sum(qv, 0) / length)
    tl.store(OK + ooff, tl.sum(kv, 0) / length)
    tl.store(OV + ooff, tl.sum(vv, 0))


def _pool_qkv(q, k, v, n, lengths):
    b, t, h, d = q.shape
    centroid = torch.empty((b, n, h, d), device=q.device, dtype=torch.float32)
    kc = torch.empty_like(centroid)
    vc = torch.empty_like(centroid)
    _pool_qkv_kernel[(n, h)](q, k, v, lengths, centroid, kc, vc,
                             T=t, H=h, D=d, BLOCK=BLOCK, num_warps=4)
    return centroid, kc, vc


def _key_bias(bias, batch, t, device):
    if bias.device != device:
        raise ValueError("sol_attn: key_bias must be on the query device")
    if bias.dim() == 4 and bias.shape[1] == 1 and bias.shape[2] == 1:
        bias = bias[:, 0, 0, :]
    elif bias.dim() == 1:
        bias = bias.unsqueeze(0)
    if bias.dim() != 2 or bias.shape[-1] != t or bias.shape[0] not in (1, batch):
        raise ValueError(f"sol_attn: key_bias shape {tuple(bias.shape)} for (B,T)=({batch},{t})")
    if bias.dtype == torch.bool:
        bias = torch.where(bias, 0.0, float("-inf"))
    return bias.float().expand(batch, t).contiguous()


def route(q, k, v, tau, scale, sink_blocks, sink_q, key_bias, topk_ratio, block_len,
          tail=True, token_aug=0, exact_tail=False):
    """fp32 block statistics: exact map, pooled logits, pooled V, centering."""
    b, t, h, d = q.shape
    n = triton.cdiv(t, BLOCK)
    if scale is None or scale <= 0:
        scale = d ** -0.5
    log2s = scale * _LOG2E
    if block_len is None:
        lengths = torch.full((n,), float(BLOCK), device=q.device, dtype=torch.float32)
    else:
        lengths = block_len.to(device=q.device, dtype=torch.float32).clamp(1, BLOCK)
    tail_len = t - (n - 1) * BLOCK
    if tail_len < BLOCK:
        lengths = lengths.clone()
        lengths[-1] = lengths[-1].clamp(max=tail_len)

    # token_aug needs the full fp32 K rows for centroid-vs-token scoring; the
    # common path (extra_tokens=0) only needs block statistics, so pool Q/K/V
    # in one kernel straight from fp16 instead of materializing three fp32
    # [B,T,H,D] copies and reducing them separately.
    if token_aug:
        fq, fk, fv = q.float(), k.float(), v.float()
        kc = _pad_pool(fk, n, lengths, False)
        vc = _pad_pool(fv, n, lengths, True)
        centroid = _pad_pool(fq, n, lengths, False)
    else:
        centroid, kc, vc = _pool_qkv(q, k, v, n, lengths)
    k_mean = kc.mean(1, keepdim=True)
    kcc = kc - k_mean
    kc_var = kcc.pow(2).mean(1)

    # column mean of qh @ kch^T is exactly centroid @ kcc^T; do not build [B,H,T,N]
    qm = centroid.permute(0, 2, 1, 3)
    colmean = (qm @ kcc.permute(0, 2, 1, 3).transpose(-1, -2)) * log2s

    s0, s1 = (sink_blocks or [0, 0])[:2]
    q0, q1 = (sink_q or [0, 0])[:2]
    idx = torch.arange(n, device=q.device)
    if topk_ratio:
        ranked = colmean.clone()
        ranked[..., s0:s1] = float("-inf")
        sinks = max(0, min(s1, n) - min(s0, n))
        kk = max(0, min(n - 1, max(1, round(topk_ratio * (n - sinks)))))
        if kk:
            threshold = ranked.topk(kk, dim=-1).values[..., -1:]
            exact = ranked >= threshold
        else:
            exact = torch.zeros_like(ranked, dtype=torch.bool)
    else:
        var = (centroid.pow(2) * kc_var.unsqueeze(1)).sum(-1)
        threshold = tau * torch.sqrt(var * log2s * log2s + 1e-6)
        exact = colmean > threshold.permute(0, 2, 1).unsqueeze(-1)

    exact |= ((idx.view(1, -1) - idx.view(-1, 1)).abs() <= 1).view(1, 1, n, n)
    if s1 > s0:
        exact[..., s0:s1] = True
    if q1 > q0:
        exact[:, :, q0:q1, :] = True

    kb = _key_bias(key_bias, b, t, q.device) if key_bias is not None else None

    # Upstream routes extra individual tokens outside the exact blocks to
    # soften the 64-token block seams. Selection uses the query-block centroid,
    # chunked over keys so no [B,H,N,T] score tensor is ever allocated.
    if token_aug:
        # Upstream picks whole score-histogram bins so the selected set does not
        # depend on top-k tie scheduling. With exact fp32 scores a deterministic
        # top-k (index as tie-break) is the same rule without a 200 MB histogram.
        token_block = torch.arange(t, device=q.device) // BLOCK
        scores, indices = [], []
        for start in range(0, t, 2048):
            end = min(start + 2048, t)
            chunk = fk[:, start:end].permute(0, 2, 1, 3)
            score = (qm @ chunk.transpose(-1, -2)) * log2s
            score = score.masked_fill(exact[:, :, :, token_block[start:end]], float("-inf"))
            positions = torch.arange(start, end, device=q.device)
            score = score - positions.float() * 1e-7   # deterministic tie-break
            vals, ix = score.topk(min(token_aug, end - start), dim=-1)
            scores.append(vals)
            indices.append(ix + start)
        scores = torch.cat(scores, dim=-1)
        indices = torch.cat(indices, dim=-1)
        take = min(token_aug, scores.shape[-1])
        _, best = scores.topk(take, dim=-1)
        aug_idx = indices.gather(-1, best).to(torch.int32).contiguous()
        aug_count = torch.full((b, h, n), take, dtype=torch.int32, device=q.device)
    else:
        aug_idx = torch.empty((b, h, n, 1), dtype=torch.int32, device=q.device)
        aug_count = torch.zeros((b, h, n), dtype=torch.int32, device=q.device)
    # Exact per-row scoring against block centroids is what removes the
    # 64-token seams; it does not require the expensive extra-token loop.
    kc16 = kcc.permute(0, 2, 1, 3).contiguous().half()
    vc32 = vc.permute(0, 2, 1, 3).contiguous()
    # Always materialize the routing map: the 128-token query-block merge
    # rebuilds counts/packed from it even when the kernel skips the exact tail.
    exact_map = exact.to(torch.int8)

    # Pack the routed blocks so the kernel loops over the ~10% it must attend
    # token-by-token instead of branching through every block in the sequence.
    flat = exact.reshape(b * h * n, n)
    counts = flat.sum(1).to(torch.int32)
    packed = torch.full((b * h * n, n), -1, dtype=torch.int32, device=q.device)
    positions = flat.nonzero()
    if positions.numel():
        rows = positions[:, 0]
        offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
        slots = torch.arange(rows.numel(), device=q.device) - offsets[rows]
        packed[rows, slots] = positions[:, 1].to(torch.int32)

    # Pooled terms are independent of the query tokens: one exp2 reduction per
    # query block gives the whole unrouted tail as a single log-sum-exp term.
    # token_aug mode never uses them (the kernel scores centroids exactly), and
    # their [B,H,N,N,D] intermediate is large enough to OOM at H3 shapes.
    if tail and not (token_aug or exact_tail):
        # routed blocks are exact tokens, not pooled terms; excluding them is
        # what makes the two branches one softmax in the reference
        live = torch.where(exact, float("-inf"), colmean)
        m_pool = live.amax(-1)
        m_pool = torch.where(torch.isfinite(m_pool), m_pool, 0.0)
        weights = torch.exp2(colmean - m_pool[..., None]) * (~exact).float()
        l_pool = (weights * lengths.view(1, 1, 1, n)).sum(-1).contiguous()
        vc_bhnd = vc.permute(0, 2, 1, 3)
        num_pool = (weights.unsqueeze(-1) * vc_bhnd.unsqueeze(2)).sum(-2).contiguous()
        m_pool = m_pool.contiguous()
    else:
        m_pool = torch.full((b, h, n), float("-inf"), device=q.device)
        l_pool = torch.zeros((b, h, n), device=q.device)
        num_pool = torch.zeros((b, h, n, d), device=q.device)

    return {
        "n": n, "packed": packed, "counts": counts, "aug_idx": aug_idx,
        "aug_count": aug_count, "kc16": kc16, "vc32": vc32, "exact_map": exact_map,
        "m_pool": m_pool,
        "l_pool": l_pool, "num_pool": num_pool,
        "k_mean": k_mean.contiguous(), "vc": vc.contiguous(), "lengths": lengths,
        "log2s": log2s, "centroid": centroid, "kc": kc, "kb": kb,
    }


def _merge_query_blocks(info, b, h, n, d):
    """Fold pairs of 64-token query blocks into the kernel's 128-token blocks.

    Key blocks stay at 64 tokens. The HIP kernel runs NQ=128 / NT=256, so four
    warps cover two former query blocks; routing, pooled terms and the extra
    token lists must all use that grid.
    """
    n2 = (n + 1) // 2
    n_even = 2 * n2
    dev = info["exact_map"].device

    exact = info["exact_map"].bool()
    if n_even > n:
        exact = torch.cat([exact, torch.zeros((b, h, n_even - n, n), dtype=torch.bool, device=dev)], dim=2)
    exact2 = exact.view(b, h, n2, 2, n).any(3)
    flat = exact2.reshape(b * h * n2, n)
    counts = flat.sum(1).to(torch.int32)
    packed = torch.full((b * h * n2, n), -1, dtype=torch.int32, device=dev)
    positions = flat.nonzero()
    if positions.numel():
        rows = positions[:, 0]
        offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
        slots = torch.arange(rows.numel(), device=dev) - offsets[rows]
        packed[rows, slots] = positions[:, 1].to(torch.int32)

    # The two query blocks keep separate pooled terms: each half of the warps
    # has its own running max/denominator, so a single merged LSE would double
    # one half's contribution.
    m, l, num = info["m_pool"], info["l_pool"], info["num_pool"]
    if n_even > n:
        m = torch.cat([m, torch.zeros((b, h, n_even - n), device=dev)], dim=2)
        l = torch.cat([l, torch.zeros((b, h, n_even - n), device=dev)], dim=2)
        num = torch.cat([num, torch.zeros((b, h, n_even - n, d), device=dev)], dim=2)
    m2 = m.view(b, h, n2, 2).contiguous()
    l2 = l.view(b, h, n2, 2).contiguous()
    num2 = num.view(b, h, n2, 2, d).contiguous()

    aug_idx, aug_count = info["aug_idx"], info["aug_count"]
    aug_stride = aug_idx.shape[-1]
    if n_even > n:
        aug_idx = torch.cat([aug_idx, torch.zeros((b, h, n_even - n, aug_stride), dtype=torch.int32, device=dev)], dim=2)
        aug_count = torch.cat([aug_count, torch.zeros((b, h, n_even - n), dtype=torch.int32, device=dev)], dim=2)
    aug_idx2 = torch.cat([aug_idx[:, :, 0::2], aug_idx[:, :, 1::2]], dim=-1).contiguous()
    aug_count2 = (aug_count[:, :, 0::2] + aug_count[:, :, 1::2]).contiguous()

    out = dict(info)
    out.update(nqb=n2, nkb=n, aug_stride=2 * aug_stride,
               exact_map64=info["exact_map"].contiguous(),
               counts=counts, packed=packed, m_pool=m2, l_pool=l2, num_pool=num2,
               aug_idx=aug_idx2, aug_count=aug_count2)
    return out


@triton.jit
def _sol_fwd(Q, K, V, Out, IDX, COUNTS, KM, LEN, KB, MPOOL, LPOOL, NUMPOOL,
             sm, sqm, sqh, skm, skh, svm, svh, som, soh,
             skmh, skmb, skb_b, snpb, snph, snpq, snpd,
             T, N, H, LOG2S, TAIL: tl.constexpr, HAS_KB: tl.constexpr,
             BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, HEAD_DIM: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    row_mask = offs_m < T
    q = tl.load(Q + pid_b * sm + pid_h * sqh + offs_m[:, None] * sqm + offs_d[None, :],
                mask=row_mask[:, None], other=0.0)
    kmean = tl.load(KM + pid_b * skmb + pid_h * skmh + offs_d)
    kv_batch = pid_b * T * H * HEAD_DIM
    row = (pid_b * H + pid_h) * N + pid_m

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    count = tl.load(COUNTS + row)
    for slot in range(count):
        j = tl.load(IDX + row * N + slot)
        offs_n = j * BLOCK_K + tl.arange(0, BLOCK_K)
        live_len = tl.load(LEN + j)
        key_mask = (offs_n < T) & ((offs_n % BLOCK_K) < live_len)
        k = tl.load(K + kv_batch + pid_h * skh + offs_n[:, None] * skm + offs_d[None, :],
                    mask=key_mask[:, None], other=0.0).to(tl.float32) - kmean[None, :]
        v = tl.load(V + kv_batch + pid_h * svh + offs_n[:, None] * svm + offs_d[None, :],
                    mask=key_mask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k.to(tl.float16))) * LOG2S
        if HAS_KB:
            kb = tl.load(KB + pid_b * skb_b + offs_n, mask=offs_n < T, other=0.0)
            s = s + (kb * LOG2E)[None, :]
        s = tl.where(key_mask[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.math.exp2(s - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        m_i = m_new

    if TAIL:
        m_pool = tl.load(MPOOL + row)
        m = tl.maximum(m_i, m_pool + tl.zeros([BLOCK_M], tl.float32))
        alpha = tl.math.exp2(m_i - m)
        beta = tl.math.exp2(m_pool - m)
        l_pool = tl.load(LPOOL + row)
        num_pool = tl.load(NUMPOOL + pid_b * snpb + pid_h * snph
                           + pid_m * snpq + offs_d * snpd)
        den = l_i * alpha + l_pool * beta
        num = acc * alpha[:, None] + num_pool[None, :] * beta[:, None]
    else:
        den = l_i
        num = acc
    tl.store(Out + kv_batch + pid_h * soh + offs_m[:, None] * som + offs_d[None, :],
             num / tl.maximum(den, 1e-30)[:, None], mask=row_mask[:, None])


def sol_attn(q, k, v, tau=1.0, scale=None, sink_blocks=None, sink_q=None,
             key_bias=None, topk_ratio=0.0, tail=True, block_len=None,
             coarse_gate=None, token_aug=0, exact_tail=False):
    """q/k/v: [B,T,H,D] fp16/fp32 contiguous, H heads of D=128. Returns q dtype."""
    if q.dtype != k.dtype or q.dtype != v.dtype or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("sol_attn: q/k/v must have identical shape and dtype")
    b, t, h, d = q.shape
    if d != 128 or q.dim() != 4:
        raise ValueError("sol_attn: only head_dim 128 is supported")
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
        raise ValueError("sol_attn: q/k/v must be contiguous")

    info = route(q, k, v, tau, scale, sink_blocks, sink_q, key_bias, topk_ratio,
                 block_len, tail, token_aug, exact_tail)
    qh, kh, vh = q.half(), k.half(), v.half()
    n = info["n"]
    out = None
    # The 128-token query-block HIP kernel folds two routing maps and keeps
    # each half's pooled term; that path is verified for exact-tail scoring.
    # Plain pooled-tail calls stay on the original Triton kernel.
    if key_bias is None and d == 128 and (exact_tail or token_aug):
        try:
            from ..hip import sol_attn as hip_sol
        except ImportError:
            from kernels.hip import sol_attn as hip_sol
        if hip_sol.available():
            hinfo = _merge_query_blocks(info, b, h, n, d)
            k_centered = (k.float() - info["k_mean"]).half().contiguous()
            out = hip_sol.attention_fwd(qh, k_centered, vh, hinfo,
                                        info["log2s"] / _LOG2E, tail,
                                        exact_tail or bool(token_aug))
    if out is None:
        out = torch.empty_like(qh)
        kb = info["kb"] if info["kb"] is not None else torch.empty((b, t), device=q.device, dtype=torch.float32)
        grid = (triton.cdiv(t, BLOCK), h, b)
        num_pool = info["num_pool"]
        _sol_fwd[grid](
            qh, kh, vh, out, info["packed"], info["counts"], info["k_mean"], info["lengths"],
            kb, info["m_pool"], info["l_pool"], num_pool,
            qh.stride(0), qh.stride(1), qh.stride(2), kh.stride(1), kh.stride(2),
            vh.stride(1), vh.stride(2), out.stride(1), out.stride(2),
            info["k_mean"].stride(2), info["k_mean"].stride(0), kb.stride(0),
            *num_pool.stride(),
            t, n, h, info["log2s"], tail, info["kb"] is not None,
            BLOCK_M=BLOCK, BLOCK_K=BLOCK, HEAD_DIM=d, num_warps=4, num_stages=2,
        )

    result = out.to(q.dtype)
    if coarse_gate is not None:
        # VSA coarse branch, from comfy_kitchen's eager reference
        flat = lambda x: x.permute(0, 2, 1, 3).reshape(b * h, -1, d)
        qm, kc = flat(info["centroid"]), flat(info["kc"])
        vm = flat(info["vc"] / info["lengths"].view(1, -1, 1, 1))
        sc = torch.bmm(qm, kc.transpose(1, 2)) * (info["log2s"] / _LOG2E)
        oc = torch.bmm(torch.softmax(sc, dim=-1), vm).view(b, h, n, d).permute(0, 2, 1, 3)
        nfull = t // BLOCK
        if nfull:
            result[:, :nfull * BLOCK].view(b, nfull, BLOCK, h, d).addcmul_(
                coarse_gate[:, :nfull * BLOCK].view(b, nfull, BLOCK, h, d), oc[:, :nfull, None])
        if t % BLOCK:
            result[:, nfull * BLOCK:].addcmul_(coarse_gate[:, nfull * BLOCK:], oc[:, nfull:nfull + 1])
    return result.contiguous()


def available():
    return True
