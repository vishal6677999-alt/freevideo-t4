"""Install the pinned T4 port and generate one FreeVideo clip in Kaggle.

The model license must be accepted explicitly by the person running this script.
The image and all generated files remain in the Kaggle session.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid


ROOT = Path(__file__).resolve().parent
FREEVIDEO = Path("/tmp/t4work/FreeVideo")
INSTALL = Path("/tmp/fvroot")
OUTPUT = Path("/kaggle/working")


def run(command, *, cwd=None, env=None, log_path=None):
    print("Running:", " ".join(map(str, command)), flush=True)
    with (log_path.open("w", encoding="utf-8") if log_path else open(os.devnull, "w")) as log:
        process = subprocess.Popen(command, cwd=cwd, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        for line in process.stdout:
            print(line, end="", flush=True)
            if log_path:
                log.write(line)
        result = process.wait()
    if result:
        raise RuntimeError(f"Command exited {result}; log: {log_path or 'shown above'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", help="Description for video generation")
    parser.add_argument("--setup-only", action="store_true", help="Install and verify models without generating a video")
    parser.add_argument("--image", type=Path, help="Existing local portrait/hero image for image-to-video")
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=672)
    parser.add_argument("--reuse-install", action="store_true",
                        help="Use a completed installation from this same Kaggle session")
    parser.add_argument("--split-gpus", action="store_true",
                        help="Encode on the second T4 and generate video on the first T4")
    parser.add_argument("--profile", type=Path,
                        help="Experimental explicit FreeVideo generation profile; use only after reviewing the selected policy")
    parser.add_argument("--model-cache-root", type=Path, action="append",
                        help="Attached Kaggle model cache root; repeat for a cache split across datasets")
    parser.add_argument("--accept-model-license", action="store_true", required=True,
                        help="Confirm you have reviewed and accepted the MiniMax H3 model license")
    args = parser.parse_args()

    if not args.setup_only and not args.prompt:
        parser.error("--prompt is required for generation")
    if args.seconds <= 0 or any(n < 256 or n % 32 for n in (args.width, args.height)):
        parser.error("Seconds must be positive; width/height must be multiples of 32 and at least 256")
    if args.image and (not args.image.is_file() or not args.image.stat().st_size):
        parser.error(f"Input image is missing or empty: {args.image}")
    if not args.accept_model_license:
        parser.error("Read the MiniMax H3 license, then pass --accept-model-license")
    if args.reuse_install and args.model_cache_root:
        parser.error("--reuse-install and --model-cache-root cannot be combined")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, FREEVIDEO_HOME=str(INSTALL))
    if args.reuse_install:
        required = [FREEVIDEO / "freevideo_engine/int8_t4.py",
                    INSTALL / "envs/unified/bin/python",
                    INSTALL / "vendor/vdn/src/models/linear_attention/branch.py",
                    INSTALL / "models/vdn/h3-base",
                    INSTALL / "models/vdn/stage-dmd-step-250"]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            parser.error("No completed session installation at: " + ", ".join(missing))
        print("Reusing this Kaggle session's FreeVideo installation", flush=True)
    else:
        started = time.monotonic()
        run([sys.executable, str(ROOT / "freevideo_t4_bootstrap.py")])
        setup = ["bash", "setup.sh", "--root", str(INSTALL), "--yes",
                 "--accept-model-license", "--no-launch"]
        if args.model_cache_root:
            roots = [root.resolve() for root in args.model_cache_root]
            if len(roots) == 1:
                cache_root = roots[0]
            else:
                cache_root = Path("/tmp/freevideo-t4-cache-union")
                cache_root.mkdir(parents=True, exist_ok=True)
                for root in roots:
                    if not root.is_dir():
                        parser.error("Cache root missing: " + str(root))
                    for source in root.rglob("*"):
                        if not source.is_file():
                            continue
                        target = cache_root / source.relative_to(root)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        if target.is_symlink():
                            if target.resolve() != source.resolve():
                                parser.error("Conflicting cache file: " + str(target))
                        elif target.exists():
                            parser.error("Conflicting cache file: " + str(target))
                        else:
                            target.symlink_to(source.resolve())
            model_library = cache_root / "models"
            prepared_root = cache_root / "prepared"
            candidates = sorted(prepared_root.glob("*/int8-convrot/cache/manifest.json"))
            if not model_library.is_dir() or len(candidates) != 1:
                parser.error("Cache must contain models/ and exactly one "
                             "prepared/*/int8-convrot/cache/manifest.json: " + str(cache_root))
            # FreeVideo validates AdaLN assets using Path.resolve() and requires
            # them to stay inside the prepared cache. Dataset symlinks resolve
            # outside the union, so materialize only the tables in its manifest.
            prepared_cache = candidates[0].parent
            manifest = json.loads(candidates[0].read_text(encoding="utf-8"))
            for table in manifest.get("adaln_tables", []):
                for row in table["files"]:
                    relative = Path(row["file"])
                    if relative.is_absolute() or ".." in relative.parts:
                        parser.error("Unsafe AdaLN asset path: " + str(relative))
                    asset = prepared_cache / relative
                    if asset.is_symlink():
                        original = asset.resolve(strict=True)
                        if not any(original.is_relative_to(root) for root in roots):
                            parser.error("AdaLN asset outside the attached datasets: " + str(asset))
                        asset.unlink()
                        shutil.copy2(original, asset)
                    elif not asset.is_file():
                        parser.error("AdaLN asset missing: " + str(asset))
            setup += ["--cache", str(prepared_cache), "--reuse-models",
                      str(model_library), "--prepared-format", "int8"]
            print("Using attached model cache:", cache_root, flush=True)
        run(setup, cwd=FREEVIDEO, env=env, log_path=OUTPUT / "freevideo_setup.log")
        print(f"SETUP_SECONDS={time.monotonic() - started:.1f}", flush=True)
    run([str(INSTALL / "envs/unified/bin/python"), str(ROOT / "patch_vdn_conv_t4.py"), str(INSTALL)],
        log_path=OUTPUT / "freevideo_patch.log")
    if args.setup_only:
        print(f"INSTALL_READY={INSTALL}", flush=True)
        return

    if args.split_gpus:
        if "FREEVIDEO_T4_ENCODER_GPU_UUID" not in (FREEVIDEO / "freevideo_engine/generate.py").read_text(encoding="utf-8"):
            parser.error("This installation predates GPU splitting; run a fresh setup with the updated repository")
        device_rows = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], text=True
        ).splitlines()
        devices = [row.split(",", 1) for row in device_rows if "," in row]
        if len(devices) < 2 or any(name.strip() != "Tesla T4" for _, name in devices[:2]):
            parser.error("--split-gpus requires two visible Tesla T4 GPUs")
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = devices[0][0].strip()
        env["FREEVIDEO_T4_ENCODER_GPU_UUID"] = devices[1][0].strip()
        print("GPU_ASSIGNMENT video=GPU0 text_encoder=GPU1 (sequential stages)", flush=True)

    tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    clip = OUTPUT / f"freevideo_t4_{tag}.mp4"
    prompt_file = OUTPUT / f"freevideo_t4_{tag}.prompt.txt"
    prompt_file.write_text(args.prompt, encoding="utf-8")
    command = ["bash", "./freevideo", "generate", "--prompt-file", str(prompt_file),
               "--out", str(clip), "--seconds", str(args.seconds),
               "--width", str(args.width), "--height", str(args.height)]
    if args.profile:
        if not args.profile.is_file():
            parser.error("Generation profile missing: " + str(args.profile))
        command += ["--profile", str(args.profile.resolve())]
    if args.image:
        media_file = OUTPUT / f"freevideo_t4_{tag}.media.json"
        media_file.write_text(json.dumps({"version": 1, "first": str(args.image.resolve())}), encoding="utf-8")
        command += ["--media", str(media_file), "--task", "i2va"]
    run(command, cwd=FREEVIDEO, env=env, log_path=OUTPUT / f"freevideo_t4_{tag}.run.log")
    if not clip.is_file() or not clip.stat().st_size:
        raise RuntimeError("Generation returned success without a nonempty MP4")
    print(f"VIDEO_READY={clip}", flush=True)


if __name__ == "__main__":
    main()

