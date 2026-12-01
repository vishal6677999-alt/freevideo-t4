"""Create smaller Kaggle datasets from already-uploaded FreeVideo blob tokens.

No model bytes are uploaded by this script. Run in the original Kaggle session
after upload_cache_resume.py checkpointed every staged file.
"""
import argparse
from http import HTTPStatus
import json
from pathlib import Path

from kagglehub import datasets_helpers, gcs_upload
from kagglehub.clients import BackendError
from kagglehub.handle import parse_dataset_handle


GIB = 1 << 30


def save(path, data):
    temporary = path.with_name(path.name + ".new")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=Path("/tmp/freevideo-t4-cache-upload"))
    parser.add_argument("--tokens", type=Path,
                        default=Path("/kaggle/working/freevideo-cache-upload-checkpoint.json"))
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("/kaggle/working/freevideo-cache-shards-checkpoint.json"))
    parser.add_argument("--owner", default="vishal100333")
    parser.add_argument("--name", default="freevideo-t4-cache")
    parser.add_argument("--preserve-old-03", action="store_true",
                        help="Keep the original 250-file shard 03 after Kaggle confirmed its title exists")
    args = parser.parse_args()
    stage = args.stage.resolve()
    tokens = json.loads(args.tokens.read_text(encoding="utf-8"))
    files = sorted(p for p in stage.rglob("*") if p.is_file())
    if len(files) < 1000 or not (stage / "models").is_dir() or not (stage / "prepared").is_dir():
        parser.error("Staged models/ and prepared/ are missing")
    groups = []
    group = []
    size = 0
    for path in files:
        relative = path.relative_to(stage).as_posix()
        stat = path.stat()
        record = tokens.get(relative)
        if not record or record.get("size") != stat.st_size or record.get("mtime_ns") != stat.st_mtime_ns:
            parser.error("Incomplete or changed file token: " + relative)
        if group and (len(group) >= 49 or size + stat.st_size > 8 * GIB):
            groups.append(group)
            group, size = [], 0
        group.append((relative, stat.st_size, record["token"]))
        size += stat.st_size
    if group:
        groups.append(group)
    if args.preserve_old_03:
        rows = [row for part in groups for row in part]
        legacy, group, size = [], [], 0
        for row in rows:
            if group and (len(group) >= 250 or size + row[1] > 8 * GIB):
                legacy.append(group)
                group, size = [], 0
            group.append(row)
            size += row[1]
        if group:
            legacy.append(group)
        if [len(part) for part in legacy[:4]] != [5, 1, 49, 250]:
            parser.error("Original shard layout differs; refusing to remap shard 03")
        offset = sum(len(part) for part in legacy[:4])
        groups = legacy[:4]
        group, size = [], 0
        for row in rows[offset:]:
            if group and (len(group) >= 49 or size + row[1] > 8 * GIB):
                groups.append(group)
                group, size = [], 0
            group.append(row)
            size += row[1]
        if group:
            groups.append(group)
    if len(groups) > 80:
        parser.error("Unexpected number of shards")
    done = json.loads(args.checkpoint.read_text(encoding="utf-8")) if args.checkpoint.is_file() else {}
    if args.preserve_old_03:
        expected = [f"{args.name}-{index:02d}" for index in range(3)]
        completed = done.get("completed", [])
        if completed == expected:
            done["completed"].append(f"{args.name}-03")
            done["count"] = len(groups)
            save(args.checkpoint, done)
        elif completed[:4] != expected + [f"{args.name}-03"]:
            parser.error("Expected shards 00-03 checkpointed before preserving 03")
    if done.get("count", len(groups)) != len(groups):
        # The first run completed shards 00, 01, and 02 before the 250-file
        # shard 03 timed out. A 49-file limit leaves those first three groups
        # unchanged, so only the remaining files need a new plan.
        expected = [f"{args.name}-{index:02d}" for index in range(3)]
        if done.get("completed") != expected or [len(g) for g in groups[:3]] != [5, 1, 49]:
            parser.error("Shard plan changed; existing completed datasets cannot be remapped safely")
        done["count"] = len(groups)
        save(args.checkpoint, done)
    done.setdefault("count", len(groups))
    done.setdefault("completed", [])
    print(f"Creating {len(groups)} private datasets from existing blob tokens; no file reupload", flush=True)
    for index, group in enumerate(groups):
        slug = f"{args.name}-{index:02d}"
        handle = f"{args.owner}/{slug}"
        if slug in done["completed"]:
            print("Already completed:", handle, flush=True)
            continue
        tree = gcs_upload.UploadDirectoryInfo(name="root")
        for relative, _, token in group:
            parent = str(Path(relative).parent)
            node = gcs_upload._get_or_create_upload_directory(tree, parent)
            node.files.append(token)
        total = sum(row[1] for row in group) / GIB
        print(f"Submitting {handle}: {len(group)} files, {total:.1f} GiB", flush=True)
        try:
            datasets_helpers._create_dataset(parse_dataset_handle(handle), tree)
        except BackendError as exc:
            if exc.error_code != HTTPStatus.CONFLICT:
                raise
            print("Already exists:", handle, flush=True)
        except Exception:
            print("Submission status unknown. Check this URL before retrying:",
                  f"https://www.kaggle.com/datasets/{handle}", flush=True)
            raise
        done["completed"].append(slug)
        save(args.checkpoint, done)
        print("Submitted:", f"https://www.kaggle.com/datasets/{handle}", flush=True)
    print("SHARDS_SUBMITTED=" + ",".join(f"{args.owner}/{slug}" for slug in done["completed"]), flush=True)


if __name__ == "__main__":
    main()
