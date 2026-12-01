"""Upload staged FreeVideo weights using small, temporary ZIP parts.

The ZIP parts are created one at a time on Kaggle's writable working volume,
uploaded, and removed. A checkpoint allows interrupted uploads to resume.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import zipfile

from kagglesdk.blobs.types.blob_api_service import ApiBlobType
from kagglehub import datasets_helpers, gcs_upload
from kagglehub.handle import parse_dataset_handle


GIB = 1 << 30


def save(path, value):
    temporary = path.with_name(path.name + ".new")
    temporary.write_text(json.dumps(value), encoding="utf-8")
    os.replace(temporary, path)


def plan(stage, max_bytes):
    files = sorted(p for p in stage.rglob("*") if p.is_file())
    if len(files) < 1000 or not (stage / "models").is_dir() or not (stage / "prepared").is_dir():
        raise ValueError("Staged model files are missing")
    parts = []
    current = []
    used = 0
    identity = hashlib.sha256()
    for path in files:
        stat = path.stat()
        relative = path.relative_to(stage).as_posix()
        identity.update(f"{relative}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
        if stat.st_size > max_bytes:
            raise ValueError(f"Single file exceeds ZIP part size: {relative}")
        if current and used + stat.st_size > max_bytes:
            parts.append(current)
            current, used = [], 0
        current.append(path)
        used += stat.st_size
    if current:
        parts.append(current)
    return parts, identity.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=Path("/tmp/freevideo-t4-cache-upload"))
    parser.add_argument("--dataset", default="vishal100333/freevideo-t4-model-cache")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("/kaggle/working/freevideo-cache-archives-checkpoint.json"))
    parser.add_argument("--working", type=Path, default=Path("/kaggle/working"))
    args = parser.parse_args()
    stage = args.stage.resolve()
    free = shutil.disk_usage(args.working).free
    max_bytes = min(6 * GIB, free - 2 * GIB)
    if max_bytes < 2 * GIB:
        parser.error("Need at least 4 GiB free in the working volume")
    parts, signature = plan(stage, max_bytes)
    checkpoint = json.loads(args.checkpoint.read_text(encoding="utf-8")) if args.checkpoint.is_file() else {}
    if checkpoint and checkpoint.get("signature") != signature:
        parser.error("Staged files changed after the previous archive upload")
    if checkpoint and checkpoint.get("part_size") != max_bytes:
        # Disk free space changes as each temporary ZIP is created/removed. Keep
        # the original split boundary across resumed runs.
        max_bytes = checkpoint["part_size"]
        parts, new_signature = plan(stage, max_bytes)
        if new_signature != signature:
            parser.error("Staged files changed")
    checkpoint.setdefault("signature", signature)
    checkpoint.setdefault("part_size", max_bytes)
    checkpoint.setdefault("tokens", {})
    print(f"Planned {len(parts)} ZIP parts (at most {max_bytes / GIB:.1f} GiB each)", flush=True)
    for index, files in enumerate(parts):
        name = f"part-{index:03d}.zip"
        if name in checkpoint["tokens"]:
            print(f"Reusing uploaded {name}", flush=True)
            continue
        archive = args.working / name
        if not archive.is_file():
            print(f"Creating {name}: {len(files)} files", flush=True)
            temporary = archive.with_name(name + ".partial")
            if temporary.exists():
                temporary.unlink()
            with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as output:
                for path in files:
                    output.write(path, path.relative_to(stage).as_posix())
            os.replace(temporary, archive)
        for attempt in range(5):
            try:
                token = gcs_upload._upload_blob(str(archive), ApiBlobType.DATASET)
                if not token:
                    raise RuntimeError("No upload token returned")
                break
            except Exception as exc:
                if attempt == 4:
                    print(f"Upload paused at {name}; rerun this command to continue", flush=True)
                    raise
                delay = 5 * 2**attempt
                print(f"{type(exc).__name__} at {name}; retrying in {delay}s", flush=True)
                time.sleep(delay)
        checkpoint["tokens"][name] = token
        save(args.checkpoint, checkpoint)
        archive.unlink()
        print(f"Uploaded {index + 1}/{len(parts)} ZIP parts", flush=True)
    tree = gcs_upload.UploadDirectoryInfo(name="root", files=[
        checkpoint["tokens"][f"part-{index:03d}.zip"] for index in range(len(parts))
    ])
    print("ZIP parts uploaded; creating private dataset...", flush=True)
    datasets_helpers.create_dataset_or_version(parse_dataset_handle(args.dataset), tree)
    print(f"DATASET_SUBMITTED=https://www.kaggle.com/datasets/{args.dataset}", flush=True)


if __name__ == "__main__":
    main()
