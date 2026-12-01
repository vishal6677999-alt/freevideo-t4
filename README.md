# FreeVideo T4 experiment

Pinned upstream FreeVideo revision: `4002a29f3483165236f866242267f7b5b9fdb6c5`.

This repository preserves the T4 compatibility edits and the PyTorch INT8 projection fallback used in the Kaggle probe. It does not contain model weights. The reported probe passed on both Tesla T4 cards for M=1, 16, 17, 65, K=512 and N=256. Full MiniMax H3 inference and video quality have not yet been verified.

## Recreate the patch in a Kaggle notebook

Enable GPU T4 x2 and Internet. Run:

```python
import pathlib
import subprocess
import sys

repo = pathlib.Path("/tmp/freevideo-t4")
if not (repo / ".git").exists():
    subprocess.run(
        ["git", "clone", "https://github.com/vishal6677999-alt/freevideo-t4.git", str(repo)],
        check=True,
    )
subprocess.run([sys.executable, str(repo / "freevideo_t4_bootstrap.py")], check=True)
```

This repository is public, so Kaggle can clone it without a GitHub token.

The script checks out the exact upstream revision, applies the T4 edits and writes `/tmp/t4work/FreeVideo/freevideo_engine/int8_t4.py`. Running it again resets the checkout to the pinned revision before applying the edits. Kaggle session files are temporary, so run it at the start of each new session.

## Status

The installation dry run accepted both cards after patching, but reported `probe-required`, an Ampere classification, and a local Sage2 build. A working end-to-end model generation remains to be demonstrated before this port can replace the video worker. The existing Z-Image character LoRA is for the hero image and cannot be used directly as an H3 LoRA.

## After setup on Tesla T4

If full video generation fails at VDN's BF16 grouped `F.conv2d` with `GET was unable to find an engine`, run the targeted experiment with FreeVideo's installed Python:

```bash
/tmp/fvroot/envs/unified/bin/python /tmp/freevideo-t4/patch_vdn_conv_t4.py /tmp/fvroot
```

This checks a small FP16 depthwise convolution and modifies only `vendor/vdn/src/models/linear_attention/branch.py` in that Kaggle installation. It converts that spatial convolution to FP16 on T4 and restores its output dtype. Validate full video output before treating it as a working port.

## One-command Kaggle run

The `run_kaggle.py` entry point reproduces the pinned source patch, installs/verifies the model, stops the ComfyUI server started by setup, patches the T4 depthwise convolution, generates a uniquely named clip, and writes logs and the MP4 to `/kaggle/working`. The generated clip and portrait remain local to Kaggle.

In a notebook with T4 x2 and Internet enabled, run:

```python
from pathlib import Path
import subprocess
import sys

repo = Path("/tmp/freevideo-t4")
if not (repo / ".git").exists():
    subprocess.run(["git", "clone", "https://github.com/vishal6677999-alt/freevideo-t4.git", str(repo)], check=True)
else:
    subprocess.run(["git", "-C", str(repo), "pull", "--ff-only"], check=True)

subprocess.run([
    sys.executable, str(repo / "run_kaggle.py"),
    "--image", "/kaggle/working/riya_hero.webp",
    "--prompt", "Photorealistic woman gently turning her head with a natural smile.",
    "--seconds", "3", "--width", "512", "--height", "672",
    "--accept-model-license",
], check=True)
```

Review the [MiniMax H3 model license](https://huggingface.co/OpenVDN/vdn-minimax-h3-edge/blob/main/LICENSE) before passing the acceptance flag. Omit `--image` for text-to-video. `512×672` image-to-video is the tested resolution; `576×1024` is the intended 9:16 test and has not yet been verified on T4. A fresh Kaggle session may need to download approximately 49 GiB of model files again. The one-command runner has been syntax-checked locally; its full Kaggle execution still needs verification.

The observed T4 test generated a 73-frame, 512×672 first-frame video in 12.9 minutes with a completed MP4. Visual identity quality is under review.
