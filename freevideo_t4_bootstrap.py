"""Recreate the experimental FreeVideo T4 port in a disposable Kaggle session.

This pins the upstream source and fails if its expected contents change.
The port has passed isolated INT8 math tests, not full H3 inference.
"""
from pathlib import Path
import subprocess
import sys

UPSTREAM = "https://github.com/FlashML-org/FreeVideo.git"
REVISION = "4002a29f3483165236f866242267f7b5b9fdb6c5"
ROOT = Path("/tmp/t4work/FreeVideo")


def run(*args):
    subprocess.run(args, check=True)


if not (ROOT / ".git").exists():
    ROOT.parent.mkdir(parents=True, exist_ok=True)
    run("git", "init", str(ROOT))
    run("git", "-C", str(ROOT), "remote", "add", "origin", UPSTREAM)

if subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", REVISION + "^{commit}"],
                  stderr=subprocess.DEVNULL).returncode:
    run("git", "-C", str(ROOT), "fetch", "--no-tags", "--depth=1", "origin", REVISION)

run("git", "-C", str(ROOT), "checkout", "--detach", REVISION)
actual = subprocess.check_output(
    ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
).strip()
if actual != REVISION:
    raise RuntimeError(f"Unexpected upstream revision: {actual}")

engine = ROOT / "freevideo_engine"
edits = [
    ("sampling_progress.py",
     '        handles = []\n        try:\n            for index, block in enumerate(blocks, 1):',
     """        handles = []
        profile = None
        def finish_profile():
            nonlocal profile
            if profile is None:
                return
            current, profile = profile, None
            try:
                import torch, json
                torch.cuda.synchronize()
                current.stop()
                rows = sorted(current.key_averages(), key=lambda e: e.self_device_time_total, reverse=True)
                top = [dict(op=e.key, self_gpu_ms=round(e.self_device_time_total / 1000, 2), calls=e.count)
                       for e in rows if e.self_device_time_total > 0][:12]
                print(json.dumps(dict(event='t4_refine_block_profile', block=10, top=top)), flush=True)
            except Exception as exc:
                print('T4 block profile unavailable:', str(exc)[:180], flush=True)
        try:
            for index, block in enumerate(blocks, 1):"""),
    ("sampling_progress.py",
     '                    self.layer(index)',
     """                    if self.offset and not self.completed:
                        if index == 11:
                            finish_profile()
                        elif index == 12:
                            import os
                            if os.environ.get('FREEVIDEO_T4_TRY_REFINE') == '1' and os.environ.get('FREEVIDEO_T4_BENCHMARK_FFN', '1') == '1':
                                try:
                                    from .t4_refine import benchmark_ffn
                                    handles.extend(benchmark_ffn(module))
                                except Exception as exc:
                                    print('T4 feed-forward benchmark unavailable:', str(exc)[:180], flush=True)
                        elif index == 10:
                            import os
                            if os.environ.get('FREEVIDEO_T4_TRY_REFINE') == '1' and os.environ.get('FREEVIDEO_T4_PROFILE_BLOCK', '1') == '1':
                                try:
                                    import torch
                                    activities = torch.profiler.ProfilerActivity
                                    if activities.CUDA in torch.profiler.supported_activities():
                                        torch.cuda.synchronize()
                                        candidate = torch.profiler.profile(activities=[activities.CPU, activities.CUDA])
                                        candidate.start()
                                        profile = candidate
                                except Exception as exc:
                                    print('T4 block profiler could not start:', str(exc)[:180], flush=True)
                    self.layer(index)"""),
    ("sampling_progress.py",
     '                def entered(module, inputs, index=index):',
     """                def entered(module, inputs, index=index):
                    nonlocal profile"""),
    ("sampling_progress.py",
     '            for handle in handles:\n                handle.remove()',
     """            finish_profile()
            for handle in handles:
                handle.remove()"""),
    ("generate.py",
     "                if continuation is not None:\n                    from .continuation import ADALN_TASK",
     "                helper = os.environ.get('FREEVIDEO_T4_ENCODER_GPU_UUID')\n"
     "                if helper and os.environ.get('FREEVIDEO_T4_DUAL_REFINE', '1') != '0':\n"
     "                    selected_env['CUDA_VISIBLE_DEVICES'] = env['CUDA_VISIBLE_DEVICES'] + ',' + helper\n"
     "                    selected_env['FREEVIDEO_T4_TRY_REFINE'] = '1'\n"
     "                if continuation is not None:\n                    from .continuation import ADALN_TASK"),
    ("worker.py", "def generate(request, resident=None):",
     "def generate(request, resident=None):\n"
     "    if os.environ.get('FREEVIDEO_T4_TRY_REFINE') == '1' and torch.cuda.device_count() == 2:\n"
     "        from . import int8_ops, t4_refine\n"
     "        int8_ops.matmul = t4_refine.matmul\n"
     "        t4_refine._choices.clear()"),
    ("worker.py", "                        metrics['sample_stage'] = 'refine'",
     "                        metrics['sample_stage'] = 'refine'\n"
     "                        if os.environ.get('FREEVIDEO_T4_TRY_REFINE') == '1' and torch.cuda.device_count() == 2:\n"
     "                            t4_refine._choices.clear()"),
    ("encode_worker.py", "    torch.set_num_threads(8)\n    torch.set_grad_enabled(False)",
     "    torch.set_num_threads(8)\n    torch.set_grad_enabled(False)\n"
     "    if os.environ.get('FREEVIDEO_T4_TRY_ENCODER') == '1':\n"
     "        from .t4_linear import install\n        install('encoder')"),
    ("decode.py", "    from .continuation import validate_hide_tail\n",
     "    import os\n    if os.environ.get('FREEVIDEO_T4_TRY_REFINE') == '1':\n"
     "        from .t4_linear import install\n        install('decoder')\n"
     "    from .continuation import validate_hide_tail\n"),
    ("hardware.py", "if (8, 0) <= self.capability < (8, 9):", "if (7, 5) <= self.capability < (8, 9):"),
    ("hardware.py", "admitted = known and capability >= (8, 0)", "admitted = known and capability >= (7, 5)"),
    ("hardware.py", "minimum_capability=[8, 0]", "minimum_capability=[7, 5]"),
    ("portable.py", "hardware.capability < (8, 0)", "hardware.capability < (7, 5)"),
    ("capabilities.py", "or cap[0] < 8 or not 0 <= cap[1] <= 9", "or (cap[0], cap[1]) < (7, 5) or not 0 <= cap[1] <= 9"),
    ("backends/cuda_attention.py",
     "        backend = SDPBackend.CUDNN_ATTENTION if leg == 'cudnn' else SDPBackend.FLASH_ATTENTION\n",
     "        backend = SDPBackend.CUDNN_ATTENTION if leg == 'cudnn' else SDPBackend.FLASH_ATTENTION\n"
     "        import torch as _t\n"
     "        if _t.cuda.get_device_capability()[0] < 8:\n"
     "            backend = SDPBackend.EFFICIENT_ATTENTION\n"
     "            original_dtype = q.dtype\n"
     "            q, k, v = q.half(), k.half(), v.half()\n"),
    ("backends/cuda_attention.py",
     "        return result.transpose(1, 2)\n",
     "        if _t.cuda.get_device_capability(q.device)[0] < 8:\n"
     "            result = result.to(original_dtype)\n"
     "        return result.transpose(1, 2)\n"),
    ("probe.py",
     "if backend == 'torch-flash' and not torch.backends.cuda.is_flash_attention_available():",
     "if backend == 'torch-flash' and torch.cuda.get_device_capability()[0] >= 8 and not torch.backends.cuda.is_flash_attention_available():"),
    ("generate.py",
     "    profile['engine']['steps'] = base_steps",
     "    profile['engine']['steps'] = base_steps\n"
     "    if os.environ.get('FREEVIDEO_T4_DISABLE_HOST_PIN') == '1':\n"
     "        profile['engine']['pin_host_gb'] = 0\n"
     "        profile['engine']['pin_host_weights'] = False\n"
     "        if 'engine' in profile.get('policy', {}):\n"
     "            profile['policy']['engine']['pin_host_gb'] = 0\n"
     "            profile['policy']['engine']['pin_host_weights'] = False\n"
     "        print(json.dumps({'event': 't4_host_pin_disabled'}), flush=True)"),
    ("generate.py",
     "                request.update(engine_options=selected['engine'], decoder_options=selected['decoder'],",
     "                if os.environ.get('FREEVIDEO_T4_DISABLE_HOST_PIN') == '1':\n"
     "                    selected['engine'] = dict(selected['engine'], pin_host_gb=0, pin_host_weights=False)\n"
     "                request.update(engine_options=selected['engine'], decoder_options=selected['decoder'],"),
    ("generate.py",
     "                    encoder_env = dict(env, PYTHONPATH=str(repo))",
     "                    encoder_env = dict(env, PYTHONPATH=str(repo))\n"
     "                    if os.environ.get('FREEVIDEO_T4_ENCODER_GPU_UUID'):\n"
     "                        encoder_env['CUDA_VISIBLE_DEVICES'] = os.environ['FREEVIDEO_T4_ENCODER_GPU_UUID']\n"
     "                        if os.environ.get('FREEVIDEO_T4_DUAL_REFINE', '1') != '0':\n"
     "                            encoder_env['CUDA_VISIBLE_DEVICES'] += ',' + env['CUDA_VISIBLE_DEVICES']\n"
     "                            encoder_env['FREEVIDEO_T4_TRY_ENCODER'] = '1'\n"
     "                        print(json.dumps({'event': 'encoder_device_assignment',\n"
     "                                          'gpu_uuid': encoder_env['CUDA_VISIBLE_DEVICES']}), flush=True)"),
]

originals = {}
for name, old, new in edits:
    if name not in originals:
        # Checkout keeps uncommitted changes when HEAD is already at REVISION.
        # Rebuild only files managed by this bootstrap from the pinned commit.
        originals[name] = subprocess.check_output(
            ["git", "-C", str(ROOT), "show", f"{REVISION}:freevideo_engine/{name}"]
        ).decode("utf-8")
    source = originals[name]
    if source.count(old) != 1:
        raise RuntimeError(f"Expected exactly one match in {name}: {old[:70]!r}")
    originals[name] = source.replace(old, new)

for name, source in originals.items():
    (engine / name).write_text(source, encoding="utf-8")

fallback = '''"""Experimental ConvRot fallback for T4 using torch._int_mm."""
import torch

GROUP = 256
_H16 = {}
_H16_T = {}
_TEMP_BYTES = 192 << 20


def _quantize_into(dest, y, scale):
    y.div_(scale[:, None]).round_().clamp_(-127., 127.)
    dest.copy_(y)


def _cast_into(dest, out):
    dest.copy_(out)


def verify_buffer_ops():
    # Exercise rounding boundaries, saturation, and nontrivial row scales in
    # the installed PyTorch/CUDA build. Revert to the prior ops on mismatch.
    global _quantize_into, _cast_into
    def previous_quant(dest, y, scale):
        dest[:] = torch.round(y / scale[:, None]).clamp_(-127., 127.).to(torch.int8)
    def previous_cast(dest, out):
        dest[:] = out.to(dest.dtype)
    with torch.no_grad():
        y = torch.arange(-301, 301, device="cuda", dtype=torch.float32).reshape(2, -1) / 2
        scale = torch.tensor([1., 0.37], device="cuda")
        a = torch.empty_like(y, dtype=torch.int8)
        b = torch.empty_like(a)
        previous_quant(a, y, scale)
        _quantize_into(b, y.clone(), scale)
        ok = torch.equal(a, b)
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            a = torch.empty_like(y, dtype=dtype)
            b = torch.empty_like(a)
            previous_cast(a, y / scale[:, None])
            _cast_into(b, y / scale[:, None])
            ok = ok and torch.equal(a, b)
    if not ok:
        _quantize_into, _cast_into = previous_quant, previous_cast
    print("T4 projection buffers:", "reuse verified" if ok else "using original operations", flush=True)


def hadamard16(device):
    key = str(device)
    if key not in _H16:
        h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1],
                           [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
        _H16[key] = (torch.kron(h4, h4) / 4).to(device).contiguous()
    return _H16[key]


def rotate_quantize(value):
    rows = value.reshape(-1, value.shape[-1])
    m, k = rows.shape
    if k % GROUP:
        raise ValueError("ConvRot activations need a multiple of 256 channels")
    h = hadamard16(rows.device)
    key = str(rows.device)
    if key not in _H16_T:
        _H16_T[key] = h.t().contiguous()
    ht = _H16_T[key]
    quantized = torch.empty((m, k), device=rows.device, dtype=torch.int8)
    scales = torch.empty(m, device=rows.device, dtype=torch.float32)
    step = max(16, _TEMP_BYTES // (k * 4 * 3))
    for a in range(0, m, step):
        x = rows[a:a + step].float().reshape(-1, k // GROUP, 16, 16)
        y = torch.matmul(ht, torch.matmul(x, h)).reshape(-1, k)
        scale = y.abs().amax(1).clamp_min_(1e-12) / 127.
        scales[a:a + step] = scale
        # y is a private FP32 matmul result. Reuse it after calculating scale.
        _quantize_into(quantized[a:a + step], y, scale)
    return quantized, scales


def matmul(quantized, weight, weight_scale, bias=None, out_dtype=torch.float16):
    values, scales = quantized
    m, k = values.shape
    n, weight_k = weight.shape
    if k != weight_k or k % 128:
        raise ValueError("Int8 projection widths differ or are not multiples of 128")
    weight_scale = weight_scale.reshape(-1).float()
    bias = None if bias is None else bias.float()
    output = torch.empty((m, n), device=values.device, dtype=out_dtype)
    wt = weight.t()
    step = max(32, (_TEMP_BYTES // (n * 4)) // 16 * 16)
    for a in range(0, m, step):
        b = min(a + step, m)
        chunk = values[a:b]
        if b - a <= 16:
            chunk = torch.cat([chunk, chunk.new_zeros(17 - (b - a), k)])
        try:
            acc = torch._int_mm(chunk, wt)
        except RuntimeError:
            acc = torch._int_mm(chunk, wt.contiguous())
        out = acc[:b - a].float()
        out.mul_(scales[a:b, None]).mul_(weight_scale[None, :])
        if bias is not None:
            out.add_(bias[None, :])
        _cast_into(output[a:b], out)
    return output
'''

(engine / "int8_t4.py").write_text(fallback, encoding="utf-8")
(engine / "t4_refine.py").write_bytes(Path(__file__).with_name("t4_refine.py").read_bytes())
(engine / "t4_linear.py").write_bytes(Path(__file__).with_name("t4_linear.py").read_bytes())
ops = engine / "int8_ops.py"
source = subprocess.check_output(
    ["git", "-C", str(ROOT), "show", f"{REVISION}:freevideo_engine/int8_ops.py"]
).decode("utf-8")
hook = (
    "\n# Experimental T4 fallback for unsupported Triton int8 tl.dot.\n"
    "if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8:\n"
    "    from .int8_t4 import rotate_quantize, matmul, verify_buffer_ops\n"
    "    verify_buffer_ops()\n"
)
ops.write_text(source + hook, encoding="utf-8")
for path in [engine / "int8_t4.py", ops]:
    compile(path.read_text(encoding="utf-8"), str(path), "exec")
print(f"Patched FreeVideo {actual} at {ROOT}")
