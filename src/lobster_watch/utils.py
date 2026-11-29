from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Iterator

import numpy as np


def make_temp_path(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest.parent / f".{dest.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"


def atomic_write_bytes(dest: Path, data: bytes) -> None:
    tmp = make_temp_path(dest)
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_text(dest: Path, text: str, encoding: str = "utf-8") -> None:
    atomic_write_bytes(dest, text.encode(encoding))


def atomic_write_json(dest: Path, obj: Any, indent: int = 2) -> None:
    payload = json.dumps(obj, indent=indent, ensure_ascii=False) + "\n"
    atomic_write_text(dest, payload)


def atomic_save_npz(dest: Path, **arrays: np.ndarray) -> None:
    tmp = make_temp_path(dest)
    try:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def compute_job_id(video_path: Path) -> str:
    norm = str(Path(os.path.abspath(video_path)))
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", video_path.stem)[:48].strip("_") or "video"
    return f"{safe_stem}_{digest}"


def resolve_package_dir(video_path: Path, media_root: Path, packages_root: Path) -> Path:
    abs_video = Path(os.path.abspath(video_path))
    abs_media_root = Path(os.path.abspath(media_root))
    try:
        rel = abs_video.relative_to(abs_media_root)
        return packages_root / rel.with_suffix("")
    except ValueError:
        return packages_root / "_external" / compute_job_id(abs_video)


@contextlib.contextmanager
def job_lock(locks_dir: Path, job_id: str, blocking: bool = True) -> Iterator[Path]:
    locks_dir.mkdir(parents=True, exist_ok=True)
    lock_path = locks_dir / f"{job_id}.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o664)
    try:
        flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
        fcntl.flock(fd, flags)
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        yield lock_path
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def slugify(value: str) -> str:
    s = value.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    return s.strip("-") or "unknown"


def format_timestamp(seconds: float, always_hours: bool = False) -> str:
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0 or always_hours:
        return f"{hrs}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def format_timestamp_ms(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    secs_total, ms = divmod(ms_total, 1000)
    hrs, rem = divmod(secs_total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}.{ms:03d}"
