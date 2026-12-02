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


def benchmark_ffn(block):
    """Benchmark a complete feed-forward module, leaving the live output in place."""
    from .int8_ops import Int8Linear

    names = {"ff", "ffn", "feed_forward", "feedforward", "mlp",
             "video_ff", "video_ffn", "video_mlp"}
    children = dict(block.named_children())
    for name, module in children.items():
        if name.lower() in names and sum(isinstance(m, Int8Linear) for m in module.modules()) >= 2:
            break
    else:
        print(json.dumps(dict(event="t4_ffn_benchmark", status="no_candidate",
                              children=list(children))), flush=True)
        return ()

    started = None

    def before(layer, args, kwargs):
        nonlocal started
        if (len(args) == 1 and not kwargs and isinstance(args[0], torch.Tensor)
                and args[0].device == torch.device("cuda:0")):
            torch.cuda.synchronize(0)
            started = time.perf_counter()

    def after(layer, args, kwargs, baseline):
        for hook in hooks:
            hook.remove()
        if started is None or not isinstance(baseline, torch.Tensor):
            print(json.dumps(dict(event="t4_ffn_benchmark", status="unsupported_forward",
                                  module=name)), flush=True)
            return
        torch.cuda.synchronize(0)
        primary_ms = (time.perf_counter() - started) * 1000
        cache = Int8Linear._last.copy()
        try:
            state = dict(layer.named_parameters()) | dict(layer.named_buffers())
            if any(value.device != args[0].device for value in state.values()):
                raise ValueError("Feed-forward weights are not all resident on GPU 0")
            weight_bytes = sum(value.nbytes for value in state.values())
            if torch.cuda.mem_get_info(1)[0] < weight_bytes + (1 << 30):
                raise ValueError("Insufficient GPU 1 memory for the trial")
            tick = time.perf_counter()
            remote_state = {key: value.to("cuda:1") for key, value in state.items()}
            torch.cuda.synchronize(1)
            weight_ms = (time.perf_counter() - tick) * 1000

            def remote_forward():
                Int8Linear._last.clear()
                value = args[0].to("cuda:1")
                output = torch.func.functional_call(layer, remote_state, (value,))
                return output.to(baseline.device)

            with torch.cuda.device(1):
                remote_forward()
                result, remote_seconds = timed(remote_forward, ())
            print(json.dumps(dict(event="t4_ffn_benchmark", status="measured", module=name,
                                  equal=torch.equal(baseline, result), primary_ms=round(primary_ms, 2),
                                  remote_resident_ms=round(remote_seconds * 1000, 2),
                                  weight_copy_ms=round(weight_ms, 2), weight_bytes=weight_bytes)), flush=True)
        except Exception as error:
            print(json.dumps(dict(event="t4_ffn_benchmark", status="skipped",
                                  module=name, reason=str(error)[:200])), flush=True)
        finally:
            Int8Linear._last.clear()
            Int8Linear._last.update(cache)

    hooks = (module.register_forward_pre_hook(before, with_kwargs=True),
             module.register_forward_hook(after, with_kwargs=True))
    return hooks
