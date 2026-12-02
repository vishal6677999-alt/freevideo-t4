"""Adaptive two-T4 execution for ordinary inference linear layers."""
import json
import os
import time


def install(stage):
    if os.environ.get("FREEVIDEO_T4_DUAL_REFINE", "1") == "0":
        return
    import torch
    import torch.nn.functional as F
    if torch.cuda.device_count() != 2 or any(torch.cuda.get_device_capability(i) != (7, 5) for i in (0, 1)):
        return
    # Let Dynamo register the native torch operators before installing the
    # eager-only wrapper. Compiled graphs continue through the original call.
    import torch._dynamo
    original = getattr(F.linear, "_t4_original", F.linear)
    decisions = {}

    def split(x, w, b):
        half = (x.shape[-2] // 2) // 16 * 16
        with torch.cuda.device(1):
            remote = original(x[..., half:, :].to("cuda:1", non_blocking=True),
                              w.to("cuda:1", non_blocking=True),
                              b.to("cuda:1", non_blocking=True) if b is not None else None)
        local = original(x[..., :half, :], w, b)
        out = local.new_empty((*x.shape[:-1], w.shape[0]))
        out[..., :half, :].copy_(local)
        out[..., half:, :].copy_(remote)
        return out

    def measure(fn, args):
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        start = time.perf_counter()
        out = fn(*args)
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        return out, time.perf_counter() - start

    def linear(input, weight, bias=None):
        x, w, b = input, weight, bias
        args = (x, w, b)
        if (torch.compiler.is_compiling() or torch.jit.is_tracing() or torch.is_grad_enabled()
                or type(x) is not torch.Tensor or type(w) not in (torch.Tensor, torch.nn.Parameter)
                or (b is not None and type(b) not in (torch.Tensor, torch.nn.Parameter))
                or x.device.type != "cuda" or x.device.index != 0 or w.device != x.device
                or x.ndim < 2 or w.ndim != 2 or x.shape[-2] < 64 or x.dtype != w.dtype
                or x.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                or torch.is_autocast_enabled() or x.numel() * w.shape[0] < 2**29
                or (b is not None and (b.device != x.device or b.dtype != x.dtype))):
            return original(*args)
        key = (tuple(x.shape), tuple(x.stride()), tuple(w.shape), tuple(w.stride()), x.dtype, b is not None)
        enabled = decisions.get(key)
        if enabled is False or (enabled is None and len(decisions) >= 12):
            return original(*args)
        try:
            if enabled:
                return split(*args)
            size = x.element_size()
            out_bytes = x.numel() // x.shape[-1] * w.shape[0] * size
            reserve = 512 << 20
            if (torch.cuda.mem_get_info(0)[0] < reserve + 3*out_bytes or
                    torch.cuda.mem_get_info(1)[0] < reserve + size*(x.numel()+w.numel()) + out_bytes):
                decisions[key] = False
            else:
                ref, _ = measure(original, args)
                trial, _ = measure(split, args)
                equal = torch.equal(ref, trial)
                del trial
                elapsed = {}
                decisions[key] = False
                if equal:
                    del ref
                    trial, dual_s = measure(split, args)
                    del trial
                    ref, single_s = measure(original, args)
                    elapsed = dict(single_ms=round(single_s*1000, 2), dual_ms=round(dual_s*1000, 2))
                    decisions[key] = dual_s < single_s * 0.90
                print(json.dumps(dict(event="t4_linear_trial", stage=stage, shape=list(x.shape),
                                      dual=decisions[key], equal=equal, **elapsed)), flush=True)
                return ref
        except (RuntimeError, MemoryError) as exc:
            decisions[key] = False
            print(json.dumps(dict(event="t4_linear_fallback", stage=stage, reason=str(exc)[:160])), flush=True)
        if "ref" in locals():
            return ref
        return original(*args)

    linear._t4_original = original
    F.linear = linear
    print(json.dumps(dict(event="t4_linear_ready", stage=stage)), flush=True)


if __name__ == "__main__":
    import runpy
    import sys
    from pathlib import Path
    script = Path(sys.argv.pop(1)).resolve()
    sys.argv[0] = str(script)
    sys.path[0] = str(script.parent)
    install("hero")
    runpy.run_path(str(script), run_name="__main__")
