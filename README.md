# FreeVideo T4 experiment

Pinned upstream FreeVideo revision: `4002a29f3483165236f866242267f7b5b9fdb6c5`.

This repository preserves the T4 compatibility edits and the PyTorch INT8 projection fallback used in the Kaggle probe. It does not contain model weights. The reported probe passed on both Tesla T4 cards for M=1, 16, 17, 65, K=512 and N=256. End-to-end MiniMax H3 video generation has succeeded on Tesla T4, including a 73-frame 1088×1920 portrait clip.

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

The T4 patch passed INT8 and attention probes on both GPUs. A 73-frame 1088×1920 image-to-video clip completed on one T4. A fresh-session dataset-backed install and longer reel lengths remain unverified. The existing Z-Image character LoRA is for the hero image and cannot be used directly as an H3 LoRA. ## After setup on Tesla T4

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

Review the [MiniMax H3 model license](https://huggingface.co/OpenVDN/vdn-minimax-h3-edge/blob/main/LICENSE) before passing the acceptance flag. Omit `--image` for text-to-video. `512×672` image-to-video is the tested resolution; `576×1024` is the intended 9:16 test and has not yet been verified on T4. A fresh Kaggle session may need to download approximately 49 GiB of model files again. The one-command runner has generated a clip in Kaggle. The new cache-backed installation path has only been syntax-checked and must be tested in a fresh session.

The observed T4 test generated a 73-frame, 512×672 first-frame video in 12.9 minutes with a completed MP4. The uploaded test video was visually reviewed: the portrait identity remains recognizable over the three-second head turn. Full-body motion and 9:16 output are still unverified.

## Fresh Kaggle session: 9:16 identity and motion test

Use GPU T4 x2 with Internet enabled. Upload a **9:16 full-body hero image** into the new notebook, for example `/kaggle/working/riya_full_body.png`. The close-up portrait tested earlier cannot show full-body motion. After reviewing and accepting the [MiniMax H3 model license](https://huggingface.co/OpenVDN/vdn-minimax-h3-edge/blob/main/LICENSE), run the following cell with the uploaded image path and your intended motion prompt:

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
    "--image", "/kaggle/working/riya_full_body.png",
    "--prompt", "Photorealistic full-body shot of the woman in the first frame. She takes a few natural steps toward the camera while preserving her facial identity, outfit and lighting. Steady camera, no text.",
    "--seconds", "3", "--width", "576", "--height", "1024",
    "--accept-model-license",
], check=True)
```

The runner prints `VIDEO_READY=/kaggle/working/...` after verifying the MP4 exists and writes logs beside it. The 576×1024 T4 run is the next experiment, not a proven capacity. On a new Kaggle session, the model download may repeat. The exact same setup can be retried safely within a session because the source bootstrap rebuilds only its managed files and the runner chooses a new output name.

## Run another clip in the same Kaggle session

After a completed setup, add `--reuse-install` to the `run_kaggle.py` command. The runner checks for the local model and environment, patches the VDN convolution if needed, and generates a new unique MP4. The normal first run remains necessary in a new Kaggle session because `/tmp/fvroot` is session storage. A persistent attached model copy would be required to avoid downloading the weights across sessions.

```python
subprocess.run([
    sys.executable, str(repo / "run_kaggle.py"),
    "--reuse-install",
    "--image", "/kaggle/working/riya_full_body.webp",
    "--prompt", "Photorealistic woman sitting on stone steps. She straightens her posture, turns toward the camera, smiles naturally, and brushes back a strand of hair. Keep her face, outfit and surroundings consistent. Fixed camera, no cuts.",
    "--seconds", "3", "--width", "1088", "--height", "1920",
    "--accept-model-license",
], check=True)
```

A 73-frame 1088×1920 image-to-video clip completed on one T4. Center-crop four pixels on each side for 1080×1920.

## Fresh-session cache preflight

With T4 x2 and Internet enabled, attach the 38 private datasets in a new Kaggle notebook via `kagglehub.dataset_download`. This is a read-only cache check; do not start the installer until all 38 are accessible and the prepared manifest is present:

```python
from pathlib import Path
import kagglehub

roots = []
for index in range(38):
    handle = f"vishal100333/freevideo-t4-cache-{index:02d}"
    root = Path(kagglehub.dataset_download(handle))
    assert root.is_dir(), f"Missing mounted dataset: {handle}"
    roots.append(root)
    if index % 5 == 0 or index == 37:
        print(f"Attached {index + 1}/38:", root)
manifests = [
    path for root in roots
    for path in root.glob("prepared/*/int8-convrot/cache/manifest.json")
]
assert len(manifests) == 1, f"Expected one prepared cache manifest, found {len(manifests)}"
print("CACHE_SHARDS_READY=38", "manifest:", manifests[0])
```

If that succeeds, clone/pull this repository and run `run_kaggle.py --setup-only --accept-model-license` with `--model-cache-root` repeated for every root. It prints `SETUP_SECONDS` and `INSTALL_READY` without generating a video. The cache-backed setup is untested until this fresh-session run completes.

## Cache upload status

The Kaggle run submitted all 38 private datasets `vishal100333/freevideo-t4-cache-00` through `-37` using the checkpointed file tokens. Each creation request returned success and the final script exited with code 0. Server-side processing, attachment of all 38 datasets, reconstruction of the model tree, and fresh-session setup timing have **not** yet been verified. Do not treat cache-backed generation as production-ready until a fresh-session run succeeds.

## Cache models between Kaggle sessions

A Kaggle notebook saves at most 20 GiB of output, too little for this installation's roughly 49 GiB of model files. Save the model directories as a **private Kaggle dataset** (up to 200 GiB) while the successful session is still open. Do not include credentials, `envs/`, or the rest of `/tmp/fvroot`.

In the completed session, the original direct Kagglehub upload created an uncompressed temporary ZIP and failed when the filesystem became read-only. A second direct attempt uploaded about 194 files and then received HTTP 404 before creating the dataset. The staged hard links remain in `/tmp/freevideo-t4-cache-upload`.

Use the checkpointed uploader from the current repository instead. It uploads one file at a time, retries temporary errors, and records blob tokens in `/kaggle/working/freevideo-cache-upload-checkpoint.json`. If it stops, run the same cell again in the **same session** to continue:

```python
from pathlib import Path
import subprocess
import sys

repo = Path("/kaggle/working/freevideo-t4-code")
if not (repo / ".git").is_dir():
    subprocess.run(["git", "clone", "https://github.com/vishal6677999-alt/freevideo-t4.git", str(repo)], check=True)
else:
    subprocess.run(["git", "-C", str(repo), "pull", "--ff-only"], check=True)
subprocess.run([
    sys.executable, str(repo / "upload_cache_resume.py"),
    "--stage", "/tmp/freevideo-t4-cache-upload",
    "--dataset", "vishal100333/freevideo-t4-model-cache",
], check=True)
```

The early successful blobs from the failed Kagglehub attempt were not checkpointed, so they are uploaded again once. This script uses Kagglehub internal file-level APIs and has only been syntax-checked; dataset creation and restoration remain unverified. Wait for Kaggle to finish processing and verify the dataset contains `models/` and `prepared/*/int8-convrot/cache/manifest.json` before stopping the session. Keep the notebook private: the checkpoint contains temporary upload tokens.

### Submit smaller datasets without uploading model bytes again

The first 1,911-file `CreateDataset` request returned HTTP 504 and a repeated final request stalled. The per-file token checkpoint still contains every uploaded blob. If the signed-in **Your Datasets** page does not show the dataset, use `finalize_cache_shards.py` to create several smaller private datasets from the existing tokens. It will upload **no model bytes**:

```python
subprocess.run(["git", "-C", str(repo), "pull", "--ff-only"], check=True)
subprocess.run([
    sys.executable, str(repo / "finalize_cache_shards.py"),
    "--stage", "/tmp/freevideo-t4-cache-upload",
    "--tokens", "/kaggle/working/freevideo-cache-upload-checkpoint.json",
], check=True)
```

It now groups at most 49 files and 8 GiB per dataset (after a 250-file shard returned HTTP 499), preserves the first three completed shards, and saves completion in `/kaggle/working/freevideo-cache-shards-checkpoint.json`, and prints each dataset link. If a create request times out, check that link in the signed-in browser before rerunning; the server may have finished after the client timed out. The first three shards were submitted. Kaggle returned HTTP 499 for shard 03 but later reported its title already in use, confirming late creation. In that exact checkpoint state, rerun with `--preserve-old-03`; this preserves its original 250 files and splits only the remaining files into 49-file groups. The command is repeatable after a later failure, and it uploads no model bytes. Confirm every dataset has finished processing before ending the session.

In a new session, attach **all** created private datasets under **Add Input**. Repeat `--model-cache-root` for every mounted shard, for example:

```python
roots = sorted(Path("/kaggle/input").glob("freevideo-t4-cache-*"))
assert roots, "Attach all cache shard datasets first"
command = [sys.executable, str(repo / "run_kaggle.py")]
for root in roots:
    command += ["--model-cache-root", str(root)]
command += [
    "--image", "/kaggle/working/riya_full_body.webp",
    "--prompt", "Photorealistic woman seated on stone steps, smiling gently.",
    "--seconds", "3", "--width", "1088", "--height", "1920",
    "--accept-model-license",
]
subprocess.run(command, check=True)
```

The runner builds a symlink union of the mounted shards before invoking FreeVideo's verified model import. Verify every shard is attached before running. If the shard backend also fails, the archive uploader below remains an untested fallback that would transfer 49 GiB again.

### If the 1,911-file dataset creation times out

The first full upload checkpointed all 1,911 blob tokens, but Kaggle returned HTTP 504 on `CreateDataset`. Retrying that final request can also stall. Confirm in the signed-in Kaggle **Your Datasets** page whether `freevideo-t4-model-cache` was created before another attempt. If not, use the smaller-archive uploader in the **same** session. This starts a new approximately 49 GiB upload, but avoids both the oversized temporary ZIP and the 1,911-token creation request:

```python
subprocess.run(["git", "-C", str(repo), "pull", "--ff-only"], check=True)
subprocess.run([
    sys.executable, str(repo / "upload_cache_archives.py"),
    "--stage", "/tmp/freevideo-t4-cache-upload",
    "--dataset", "vishal100333/freevideo-t4-model-cache",
], check=True)
```

It makes one ZIP part at a time, at most 6 GiB, on `/kaggle/working`, uploads it, checkpoints the token, and deletes that temporary part. Rerunning resumes at the next part. This path is syntax-checked but untested in Kaggle. After creation, inspect the attached dataset layout; Kaggle says ZIP contents are extracted, but verify that `models/` and `prepared/` are accessible at the path passed to `--model-cache-root`.

In a **new** Kaggle session, attach the private dataset under **Add Input**, then run the normal clone/update cell. Supply the mounted root to the runner:

```python
subprocess.run([
    sys.executable, str(repo / "run_kaggle.py"),
    "--model-cache-root", "/kaggle/input/freevideo-t4-model-cache",
    "--image", "/kaggle/working/riya_full_body.webp",
    "--prompt", "Photorealistic woman seated on stone steps, smiling and gently moving.",
    "--seconds", "3", "--width", "1088", "--height", "1920",
    "--accept-model-license",
], check=True)
```

The runner invokes the upstream installer with its existing `--cache` and `--reuse-models` options, so it verifies imported files and downloads only missing weights. The prepared INT8 transformer is read from the attached dataset; other model files may be copied into the writable installation because Kaggle inputs are read-only. It also uses `--no-launch` to skip the unused ComfyUI server, and prints `SETUP_SECONDS` after setup. Fresh-session behavior and actual time savings need a Kaggle test before relying on this path for the bot.

## Two-T4 stage assignment (experimental)

After a fresh setup with this repository's updated bootstrap, pass `--split-gpus` to `run_kaggle.py` for generation on a Kaggle T4 x2 session. The runner checks that both visible cards are Tesla T4s, binds the controller and video worker to GPU 0, and binds the separate native text-encoder worker to GPU 1. It prints `GPU_ASSIGNMENT video=GPU0 text_encoder=GPU1 (sequential stages)`, and the encoder prints an `encoder_device_assignment` event. An existing installation prepared before this update needs a fresh setup; `--reuse-install --split-gpus` fails clearly if the patch is missing.

These stages are sequential: video generation requires completed text conditioning. This is device assignment, not model parallelism or a promise of higher throughput. Reading the 14.61 GiB encoder from an attached Kaggle dataset can leave both GPUs idle while loading. The split has passed Python syntax and CLI help checks locally, but has not yet been run end to end in Kaggle. The 30-second test is still unverified.

## Unattended 30-second experiment

For an attached 38-shard Kaggle T4 x2 session, run `run_kaggle.py --setup-only --localize-cache --accept-model-license` with every `--model-cache-root`. After setup, run `run_kaggle.py --reuse-install --split-gpus --no-host-pin --seconds 30 --width 384 --height 672 --image PATH --prompt TEXT --accept-model-license`. The first command compares the 14.61 GiB installed encoder byte-for-byte with its mounted copy, links it, then copies all 50 prepared blocks (20.1 GiB) to `/tmp`, preserving more than 5 GiB under the observed 57.6 GiB Kaggle disk limit. A preflight aborts if the known installation and staged files would exceed 52 GiB. Both stage operations are resumable in the same session. `--no-host-pin` prevents an additional large pinned-memory pass, and `--split-gpus` assigns the encoder worker to GPU 1 and video worker to GPU 0. Their stages remain sequential.

This combination has passed Python syntax and CLI checks but has **not** completed a 30-second Kaggle generation. Long-video runtime and quality are unknown. The model cache shards survive sessions; the installation and local copies in `/tmp` do not.
