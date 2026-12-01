"""Experimental T4 fallback for the VDN depthwise spatial convolution.

Run with FreeVideo's installed Python after setup. This edits only the pinned
VDN source used by this disposable Kaggle installation.
"""
from pathlib import Path
import sys

import torch
import torch.nn.functional as F


root = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/fvroot").resolve()
source_file = root / "vendor/vdn/src/models/linear_attention/branch.py"
if not source_file.is_file():
    raise FileNotFoundError(source_file)
if torch.cuda.get_device_capability() != (7, 5):
    raise RuntimeError("This patch is only for a Tesla T4 (sm75)")

# Establish that FP16 grouped convolution has an available engine before editing.
sample = torch.randn(2, 64, 16, 16, device="cuda", dtype=torch.float16)
kernel = torch.randn(64, 1, 3, 3, device="cuda", dtype=torch.float16)
result = F.conv2d(sample, kernel, padding=1, groups=64)
torch.cuda.synchronize()
if not torch.isfinite(result).all():
    raise RuntimeError("FP16 grouped convolution returned non-finite values")

original = "        volume = F.conv2d(volume, weight_spatial, padding=self.KERNEL // 2, groups=channels)\n"
patched = (
    "        if volume.is_cuda and torch.cuda.get_device_capability(volume.device) == (7, 5):\n"
    "            original_dtype = volume.dtype\n"
    "            volume = F.conv2d(volume.half(), weight_spatial.half(),\n"
    "                              padding=self.KERNEL // 2, groups=channels).to(original_dtype)\n"
    "        else:\n"
    "            volume = F.conv2d(volume, weight_spatial,\n"
    "                              padding=self.KERNEL // 2, groups=channels)\n"
)
source = source_file.read_text(encoding="utf-8")
if patched in source:
    print("T4 spatial convolution fallback already installed")
elif source.count(original) == 1:
    updated = source.replace(original, patched)
    compile(updated, str(source_file), "exec")
    source_file.write_text(updated, encoding="utf-8")
    print(f"Patched {source_file}")
else:
    raise RuntimeError("VDN spatial convolution source differs from the pinned version")

print("FP16 depthwise convolution probe passed on T4")
