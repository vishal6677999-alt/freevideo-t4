"""Install the pinned T4 port and generate one FreeVideo clip in Kaggle.

The model license must be accepted explicitly by the person running this script.
The image and all generated files remain in the Kaggle session.
"""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import uuid


ROOT = Path(__file__).resolve().parent
FREEVIDEO = Path("/tmp/t4work/FreeVideo")
INSTALL = Path("/tmp/fvroot")
OUTPUT = Path("/kaggle/working")


HEARTBEAT_SECONDS = 30


def _worker_status():
    try:
        output = subprocess.check_output(["ps", "-eo", "pid=,pcpu=,rss=,args="],
                                         text=True, timeout=5)
        workers = []
        for line in output.splitlines():
            if ("freevideo_engine.encode_worker" not in line
                    and "freevideo_engine.worker" not in line):
                continue
            pid, cpu, rss, _ = line.split(None, 3)
            workers.append(dict(pid=int(pid), cpu_percent=float(cpu),
                                ram_mib=round(int(rss) / 1024)))
        return workers
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def _gpu_status():
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"], text=True, timeout=5)
        return [line.strip() for line in output.splitlines()]
    except (OSError, subprocess.SubprocessError):
        return []


def run(command, *, cwd=None, env=None, log_path=None, watch_logs=()):
    print("Running:", " ".join(map(str, command)), flush=True)
    with (log_path.open("w", encoding="utf-8") if log_path else open(os.devnull, "w")) as log:
        process = subprocess.Popen(command, cwd=cwd, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        started = time.monotonic()
        stop = threading.Event()
        state = dict(stage="starting", last_change=started)
        positions = {}

        def tail_logs():
            for label, path in watch_logs:
                try:
                    identity = path.stat()
                    previous_inode, offset = positions.get(path, (None, 0))
                    if previous_inode != identity.st_ino or identity.st_size < offset:
                        offset = 0
                    with path.open("r", encoding="utf-8", errors="replace") as stream:
                        stream.seek(offset)
                        lines = stream.readlines()
                        positions[path] = (identity.st_ino, stream.tell())
                    for line in lines:
                        value = line.rstrip()
                        if not value:
                            continue
                        print(f"[{label}] {value}", flush=True)
                        try:
                            event = json.loads(value)
                            state["stage"] = f"{label}:{event.get('stage') or event.get('phase') or event.get('event')}"
                        except (ValueError, AttributeError):
                            state["stage"] = label
                        state["last_change"] = time.monotonic()
                except FileNotFoundError:
                    continue
                except OSError as error:
                    print(f"[log_watch] {label}: {error}", flush=True)

        def watch():
            next_heartbeat = started + HEARTBEAT_SECONDS
            while True:
                tail_logs()
                now = time.monotonic()
                if now >= next_heartbeat:
                    print(json.dumps(dict(
                        event="notebook_heartbeat", elapsed_seconds=round(now - started),
                        seconds_since_log=round(now - state["last_change"]),
                        last_stage=state["stage"], process_alive=process.poll() is None,
                        workers=_worker_status(), gpu=_gpu_status(),
                        note="Alive does not prove progress; check the stage and time since last log."
                    )), flush=True)
                    next_heartbeat = now + HEARTBEAT_SECONDS
                if stop.wait(2):
                    tail_logs()
                    return

        watcher = threading.Thread(target=watch, name="notebook-log-watch", daemon=True)
        watcher.start()
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                if log_path:
                    log.write(line)
                try:
                    event = json.loads(line)
                    state["stage"] = event.get("stage") or event.get("phase") or event.get("event", "parent_output")
                except (ValueError, AttributeError):
                    state["stage"] = "parent_output"
                state["last_change"] = time.monotonic()
            result = process.wait()
        finally:
            stop.set()
            watcher.join(timeout=5)
    if result:
        raise RuntimeError(f"Command exited {result}; log: {log_path or 'shown above'}")


def mount_decoder_shards(model_library):
    """Use the two large, immutable Kaggle VAE shards from the start of setup."""
    manifest = json.loads((FREEVIDEO / "freevideo_engine/model_files.json").read_text())
    by_name = {row["file"]: row for row in manifest if row["repo"] == "OpenVDN/vdn-minimax-h3"}
    for number in (1, 2):
        name = f"h3-base/vae/diffusion_pytorch_model-{number:05d}-of-00003.safetensors"
        dest = INSTALL / "models/vdn" / name
        if dest.exists() or dest.is_symlink():
            continue  # Existing installations keep the original verification path.
        source = (model_library / "vdn" / name).resolve(strict=True)
        if not source.is_relative_to(Path("/kaggle/input")):
            raise RuntimeError(f"Decoder shard outside attached datasets: {name}")
        row = by_name[name]
        if source.stat().st_size != row["bytes"]:
            raise RuntimeError(f"Decoder shard size mismatch: {name}")
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != row["sha256"]:
            raise RuntimeError(f"Decoder shard checksum mismatch: {name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(source)
        print(f"MOUNTED_DECODER_BYTES={row['bytes']} {name}", flush=True)


def localize_cache():
    """Keep encoder and prepared blocks local; link two verified VAE duplicates to mounted cache."""
    union = Path("/tmp/freevideo-t4-cache-union")
    manifests = list((union / "prepared").glob("*/int8-convrot/cache/manifest.json"))
    if len(manifests) != 1:
        raise RuntimeError("Expected one mounted prepared cache in " + str(union))
    for number in (1, 2):
        relative = Path("vdn/h3-base/vae") / f"diffusion_pytorch_model-{number:05d}-of-00003.safetensors"
        installed = INSTALL / "models" / relative
        mounted = (union / "models" / relative).resolve(strict=True)
        if not mounted.is_relative_to(Path("/kaggle/input")):
            raise RuntimeError("VAE source is outside attached Kaggle datasets")
        if installed.resolve(strict=True) == mounted:
            continue
        if installed.stat().st_size != mounted.stat().st_size:
            raise RuntimeError("Mounted VAE and installed VAE have different sizes: " + str(relative))
        print("Comparing installed and mounted VAE:", relative, flush=True)
        with installed.open("rb") as left, mounted.open("rb") as right:
            while True:
                a, b = left.read(8 * 2**20), right.read(8 * 2**20)
                if a != b:
                    raise RuntimeError("Mounted VAE differs; installed copy retained: " + str(relative))
                if not a:
                    break
        temporary = installed.with_name(installed.name + ".mounted-link")
        temporary.unlink(missing_ok=True)
        temporary.symlink_to(mounted)
        os.replace(temporary, installed)
        print("VAE_MOUNT_LINK_READY=", relative, flush=True)
    installed_encoder = list((INSTALL / "models/encoder").rglob("*.safetensors"))
    if len(installed_encoder) != 1 or installed_encoder[0].is_symlink():
        raise RuntimeError("Text encoder must remain a local regular file")
    print("LOCAL_ENCODER_READY", flush=True)

    blocks = sorted((manifests[0].parent / "blocks").glob("*.safetensors"))
    if len(blocks) != 50:
        raise RuntimeError(f"Expected 50 prepared blocks; found {len(blocks)}")
    local_dir = Path("/tmp/freevideo-t4-local-blocks")
    local_dir.mkdir(exist_ok=True)
    remaining = sum(link.stat().st_size for link in blocks
                    if link.resolve() != local_dir / link.name)
    used = sum(int(line.split()[0]) for line in subprocess.check_output(
        ["du", "-s", "-B1", str(INSTALL), str(local_dir)], text=True).splitlines())
    if used + remaining > 52 * 2**30:
        raise RuntimeError("Localizing all blocks would exceed the 52 GiB session safety budget")
    def stage(link):
        local = local_dir / link.name
        if link.resolve() == local:
            return
        source = link.resolve(strict=True)
        if not link.is_symlink() or not source.is_relative_to(Path("/kaggle/input")):
            raise RuntimeError("Unexpected prepared block source: " + str(link))
        temporary = local.with_suffix(".copying")
        temporary.unlink(missing_ok=True)
        shutil.copy2(source, temporary)
        if temporary.stat().st_size != source.stat().st_size:
            raise RuntimeError("Incomplete local block copy: " + link.name)
        os.replace(temporary, local)
        new_link = link.with_name(link.name + ".new")
        new_link.unlink(missing_ok=True)
        new_link.symlink_to(local)
        os.replace(new_link, link)
        print("Staged:", link.name, flush=True)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(stage, blocks))
    if not all(link.resolve() == local_dir / link.name for link in blocks):
        raise RuntimeError("A prepared block was not localized")
    print("LOCAL_BLOCKS_READY=50", flush=True)
    print(f"BLOCK_STAGE_SECONDS={time.monotonic() - started:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", help="Description for video generation")
    parser.add_argument("--setup-only", action="store_true", help="Install and verify models without generating a video")
    parser.add_argument("--image", type=Path, help="Existing local portrait/hero image for image-to-video")
    parser.add_argument("--lora", type=Path, help="MiniMax H3 character LoRA safetensors for the video model")
    parser.add_argument("--lora-strength", type=float, default=1.0, help="H3 character LoRA strength")
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=672)
    parser.add_argument("--reuse-install", action="store_true",
                        help="Use a completed installation from this same Kaggle session")
    parser.add_argument("--split-gpus", action="store_true",
                        help="Encode on the second T4 and generate video on the first T4")
    parser.add_argument("--localize-cache", action="store_true",
                        help="Link the identical mounted encoder and stage prepared blocks on local disk")
    parser.add_argument("--no-host-pin", action="store_true",
                        help="Disable optional host weight pinning on this T4 experiment")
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
    if args.lora and (args.lora.suffix.lower() != ".safetensors" or not args.lora.is_file() or not args.lora.stat().st_size):
        parser.error("--lora needs a nonempty MiniMax H3 .safetensors file")
    if not -2 <= args.lora_strength <= 2:
        parser.error("--lora-strength must be between -2 and 2")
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
            if args.localize_cache:
                mount_decoder_shards(model_library)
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
    if args.localize_cache:
        localize_cache()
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
        print("GPU_ASSIGNMENT video_primary=GPU0 encoder_primary=GPU1; per-shape trial logs report actual dual use",
              flush=True)

    if args.no_host_pin:
        if "FREEVIDEO_T4_DISABLE_HOST_PIN" not in (FREEVIDEO / "freevideo_engine/generate.py").read_text(encoding="utf-8"):
            parser.error("This installation predates --no-host-pin; run a fresh setup with the updated repository")
        env["FREEVIDEO_T4_DISABLE_HOST_PIN"] = "1"
        print("HOST_PIN_DISABLED", flush=True)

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
    if args.image or args.lora:
        media_file = OUTPUT / f"freevideo_t4_{tag}.media.json"
        media = {"version": 1}
        if args.image:
            media["first"] = str(args.image.resolve())
        if args.lora:
            media["loras"] = [{"path": str(args.lora.resolve()), "strength": args.lora_strength}]
            print(f"H3_LORA_READY={args.lora.name} strength={args.lora_strength}", flush=True)
        media_file.write_text(json.dumps(media), encoding="utf-8")
        command += ["--media", str(media_file)]
        if args.image:
            command += ["--task", "i2va"]
    run(command, cwd=FREEVIDEO, env=env, log_path=OUTPUT / f"freevideo_t4_{tag}.run.log",
        watch_logs=[("encoder", clip.with_suffix(".encoding.log")),
                    ("video", clip.with_suffix(".engine.log"))])
    if not clip.is_file() or not clip.stat().st_size:
        raise RuntimeError("Generation returned success without a nonempty MP4")
    print(f"VIDEO_READY={clip}", flush=True)


if __name__ == "__main__":
    main()


