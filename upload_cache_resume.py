"""Upload a FreeVideo model cache as a private Kaggle dataset with a checkpoint.

Run inside the original Kaggle session after staging models/ and prepared/.
The file-level Kagglehub API is used to avoid its large automatic temporary ZIP.
"""
import argparse
import json
import os
from pathlib import Path
import time

from kagglesdk.blobs.types.blob_api_service import ApiBlobType
from kagglehub import datasets_helpers, gcs_upload
from kagglehub.handle import parse_dataset_handle


def save_checkpoint(path, entries):
    temporary = path.with_name(path.name + ".new")
    temporary.write_text(json.dumps(entries), encoding="utf-8")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=Path("/tmp/freevideo-t4-cache-upload"))
    parser.add_argument("--dataset", default="vishal100333/freevideo-t4-model-cache")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("/kaggle/working/freevideo-cache-upload-checkpoint.json"))
    args = parser.parse_args()
    stage = args.stage.resolve()
    files = sorted(p for p in stage.rglob("*") if p.is_file())
    if not (stage / "models").is_dir() or not (stage / "prepared").is_dir() or len(files) < 1000:
        parser.error("Staged models/ and prepared/ are missing or incomplete")
    entries = json.loads(args.checkpoint.read_text(encoding="utf-8")) if args.checkpoint.is_file() else {}
    if not isinstance(entries, dict):
        parser.error("Upload checkpoint is invalid")
    print(f"Staged {len(files)} files, {sum(p.stat().st_size for p in files) / 1024**3:.1f} GiB", flush=True)
    for index, path in enumerate(files, 1):
        relative = path.relative_to(stage).as_posix()
        stat = path.stat()
        recorded = entries.get(relative)
        if recorded and recorded.get("size") == stat.st_size and recorded.get("mtime_ns") == stat.st_mtime_ns:
            continue
        for attempt in range(5):
            try:
                token = gcs_upload._upload_blob(str(path), ApiBlobType.DATASET)
                if not token:
                    raise RuntimeError("Blob upload did not return a token")
                break
            except Exception as exc:
                if attempt == 4:
                    print(f"Upload paused at {index}/{len(files)}: {relative}", flush=True)
                    raise
                delay = 5 * 2**attempt
                print(f"Upload error at {index}/{len(files)} ({type(exc).__name__}); "
                      f"retrying in {delay}s", flush=True)
                time.sleep(delay)
        entries[relative] = {"token": token, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        save_checkpoint(args.checkpoint, entries)
        if index % 20 == 0 or index == len(files):
            print(f"Uploaded/checkpointed {index}/{len(files)} files", flush=True)

    tree = gcs_upload.UploadDirectoryInfo(name="root")
    for path in files:
        relative = path.relative_to(stage).as_posix()
        parent = os.path.dirname(relative)
        node = gcs_upload._get_or_create_upload_directory(tree, parent)
        node.files.append(entries[relative]["token"])
    print("All files uploaded; creating private dataset...", flush=True)
    datasets_helpers.create_dataset_or_version(parse_dataset_handle(args.dataset), tree)
    print(f"DATASET_SUBMITTED=https://www.kaggle.com/datasets/{args.dataset}", flush=True)


if __name__ == "__main__":
    main()
