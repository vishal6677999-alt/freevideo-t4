"""Install the pinned T4 port and generate one FreeVideo clip in Kaggle.

The model license must be accepted explicitly by the person running this script.
The image and all generated files remain in the Kaggle session.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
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
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image", type=Path, help="Existing local portrait/hero image for image-to-video")
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=672)
    parser.add_argument("--reuse-install", action="store_true",
                        help="Use a completed installation from this same Kaggle session")
    parser.add_argument("--model-cache-root", type=Path,
                        help="Attached private Kaggle dataset root with models/ and prepared/ directories")
    parser.add_argument("--accept-model-license", action="store_true", required=True,
                        help="Confirm you have reviewed and accepted the MiniMax H3 model license")
    args = parser.parse_args()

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
            cache_root = args.model_cache_root.resolve()
            model_library = cache_root / "models"
            prepared_root = cache_root / "prepared"
            candidates = sorted(prepared_root.glob("*/int8-convrot/cache/manifest.json"))
            if not model_library.is_dir() or len(candidates) != 1:
                parser.error("Cache must contain models/ and exactly one "
                             "prepared/*/int8-convrot/cache/manifest.json: " + str(cache_root))
            setup += ["--cache", str(candidates[0].parent), "--reuse-models",
                      str(model_library), "--prepared-format", "int8"]
            print("Using attached model cache:", cache_root, flush=True)
        run(setup, cwd=FREEVIDEO, env=env, log_path=OUTPUT / "freevideo_setup.log")
        print(f"SETUP_SECONDS={time.monotonic() - started:.1f}", flush=True)
    run([str(INSTALL / "envs/unified/bin/python"), str(ROOT / "patch_vdn_conv_t4.py"), str(INSTALL)],
        log_path=OUTPUT / "freevideo_patch.log")

    tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    clip = OUTPUT / f"freevideo_t4_{tag}.mp4"
    prompt_file = OUTPUT / f"freevideo_t4_{tag}.prompt.txt"
    prompt_file.write_text(args.prompt, encoding="utf-8")
    command = ["bash", "./freevideo", "generate", "--prompt-file", str(prompt_file),
               "--out", str(clip), "--seconds", str(args.seconds),
               "--width", str(args.width), "--height", str(args.height)]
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
