"""Split independent rows of large refinement projections across two T4s."""
import json
import time

import torch

from .int8_t4 import matmul as single

_choices = {}
_MAX_TRIALS = 16


def dual(pair, weight, weight_scale, bias, out_dtype):
    values, scales = pair
    mid = (len(values) // 2) // 16 * 16
    # Queue the second half first. Both devices can then execute independently
    # until the result is copied back to the primary device.
    with torch.cuda.device(1):
        remote = lambda tensor: tensor.to("cuda:1", non_blocking=True)
        right = single((remote(values[mid:]), remote(scales[mid:])), remote(weight),
                       remote(weight_scale), remote(bias) if bias is not None else None, out_dtype)
    left = single((values[:mid], scales[:mid]), weight, weight_scale, bias, out_dtype)
    merged = left.new_empty((len(values), weight.shape[0]))
    merged[:mid].copy_(left)
    merged[mid:].copy_(right)
    return merged


def timed(fn, args):
    for device in (0, 1):
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    output = fn(*args)
    for device in (0, 1):
        torch.cuda.synchronize(device)
    return output, time.perf_counter() - start


def matmul(pair, weight, weight_scale, bias=None, out_dtype=torch.float16):
    values, _ = pair
    args = (pair, weight, weight_scale, bias, out_dtype)
    m, k = values.shape
    n = weight.shape[0]
    if values.device.index != 0 or m < 256 or m * k * n < 2**30:
        return single(*args)
    key = (m, k, n, tuple(weight.stride()), out_dtype, bias is not None)
    choice = _choices.get(key)
    if choice is False or (choice is None and len(_choices) >= _MAX_TRIALS):
        return single(*args)
    try:
        if choice is True:
            return dual(*args)
        # Leave room for both the reference and trial output during validation.
        if (torch.cuda.mem_get_info(0)[0] < (768 << 20) + 16*m*n or
                torch.cuda.mem_get_info(1)[0] < (768 << 20) + k*n + 8*m*(k+n)):
            _choices[key] = False
            return single(*args)
        baseline, _ = timed(single, args)
        trial, _ = timed(dual, args)
        equal = torch.equal(baseline, trial)
        del trial
        stats = {}
        use_dual = False
        if equal:
            # Warmed, synchronized wall times include copies and the join.
            del baseline
            sample, dual_s = timed(dual, args)
            del sample
            baseline, single_s = timed(single, args)
            stats = dict(single_ms=round(1000*single_s, 2), dual_ms=round(1000*dual_s, 2))
            use_dual = dual_s < single_s * 0.90
        _choices[key] = use_dual
        print(json.dumps(dict(event="t4_refine_projection", shape=[m,k,n], equal=equal,
                              dual=use_dual, **stats)), flush=True)
        return baseline
    except (RuntimeError, MemoryError) as error:
        _choices[key] = False
        print(json.dumps(dict(event="t4_refine_fallback", shape=[m,k,n], reason=str(error)[:200])), flush=True)
    # Leave the except block first so the traceback releases temporary tensors.
    if "baseline" in locals():
        return baseline
    return single(*args)
