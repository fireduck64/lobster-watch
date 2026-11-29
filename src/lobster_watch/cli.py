from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

from lobster_watch import PROCESSING_VERSION, get_manifest_processing_version
from lobster_watch.config import load_config
from lobster_watch.pipeline import STAGES, process_video
from lobster_watch.render import rerender_package_from_speakers
from lobster_watch.utils import compute_job_id, resolve_package_dir
from lobster_watch.voicebank import VoiceBank


def _is_job_locked(locks_dir: Path, job_id: str) -> bool:
    lock_path = locks_dir / f"{job_id}.lock"
    if not lock_path.is_file():
        return False
    fd = os.open(str(lock_path), os.O_RDWR)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True
    finally:
        os.close(fd)


def cmd_process(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    videos: List[str] = list(args.video)
    if args.output_dir and len(videos) > 1:
        print("Error: --output-dir can only be used with a single video file.", file=sys.stderr)
        return 2

    out_dir = Path(args.output_dir) if args.output_dir else None
    results = []
    for vid in videos:
        res = process_video(
            video_path=vid,
            config=cfg,
            output_dir=out_dir,
            force=args.force,
            from_stage=args.from_stage,
            keep_scratch=args.keep_scratch,
            quiet=args.json,
        )
        results.append(res)

    if args.json:
        print(json.dumps(results[0] if len(results) == 1 else results, indent=2))
    return 0


def cmd_rerender(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    target = Path(args.target).expanduser().resolve()
    if target.is_dir() and (target / "manifest.json").is_file():
        pkg_dir = target
    else:
        pkg_dir = resolve_package_dir(target, cfg.paths.media_root, cfg.packages_root)

    manifest = rerender_package_from_speakers(pkg_dir)
    if args.json:
        print(
            json.dumps(
                {
                    "status": "rerendered",
                    "package_dir": str(pkg_dir),
                    "manifest_path": str(pkg_dir / "manifest.json"),
                    "html_path": str(pkg_dir / "index.html"),
                    "total_pages": manifest.get("total_pages", 0),
                },
                indent=2,
            )
        )
    else:
        print(f"Re-rendered {manifest.get('display_label')} ({manifest.get('total_pages')} pages) -> {pkg_dir / 'index.html'}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    abs_video = Path(args.video).expanduser().resolve()
    job_id = compute_job_id(abs_video)
    pkg_dir = resolve_package_dir(abs_video, cfg.paths.media_root, cfg.packages_root)
    manifest_path = pkg_dir / "manifest.json"
    locked = _is_job_locked(cfg.locks_dir, job_id)

    if manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        pkg_ver = get_manifest_processing_version(data)
        if locked:
            state = "processing"
        elif pkg_ver < PROCESSING_VERSION:
            state = "outdated"
        else:
            state = "ready"
        payload = {
            "state": state,
            "processing_version": pkg_ver,
            "current_processing_version": PROCESSING_VERSION,
            "source_path": str(abs_video),
            "package_dir": str(pkg_dir),
            "manifest_path": str(manifest_path),
            "html_path": str(pkg_dir / "index.html"),
            "display_label": data.get("display_label"),
            "total_pages": data.get("total_pages", 0),
        }
    elif locked:
        payload = {
            "state": "processing",
            "current_processing_version": PROCESSING_VERSION,
            "source_path": str(abs_video),
            "package_dir": str(pkg_dir),
            "manifest_path": str(manifest_path),
        }
    else:
        payload = {
            "state": "unprocessed",
            "current_processing_version": PROCESSING_VERSION,
            "source_path": str(abs_video),
            "package_dir": str(pkg_dir),
            "manifest_path": str(manifest_path),
        }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"State:   {payload['state']}")
        if "processing_version" in payload:
            print(
                f"Version: v{payload['processing_version']} "
                f"(current: v{payload['current_processing_version']})"
            )
        print(f"Package: {payload['package_dir']}")
        if payload.get("total_pages"):
            print(f"Pages:   {payload['total_pages']} ({payload.get('display_label')})")
    return 0


def cmd_voicebank(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    vb = VoiceBank(cfg.voicebank_path)

    if args.vb_action == "list":
        records = vb.list_voiceprints(series_slug=args.series)
        if args.json:
            print(
                json.dumps(
                    [
                        {
                            "id": r.id,
                            "series_slug": r.series_slug,
                            "series_name": r.series_name,
                            "character_name": r.character_name,
                            "sample_count": r.sample_count,
                            "confidence": r.confidence,
                            "source_episode": r.source_episode,
                            "updated_at": r.updated_at,
                        }
                        for r in records
                    ],
                    indent=2,
                )
            )
            return 0

        if not records:
            print(f"No voiceprints stored in {cfg.voicebank_path}")
            return 0

        print(f"Voiceprints in {cfg.voicebank_path}:")
        for r in records:
            print(
                f"  [{r.id:3d}] {r.series_slug} | {r.character_name:<24} "
                f"| samples={r.sample_count} | conf={r.confidence:.2f} | from: {r.source_episode}"
            )
        return 0

    if args.vb_action == "delete":
        removed = vb.delete_voiceprint(args.id)
        if removed:
            print(f"Deleted voiceprint #{args.id}")
            return 0
        print(f"Voiceprint #{args.id} not found", file=sys.stderr)
        return 1

    return 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lobster-watch",
        description="Convert TV episodes and movies into graphic-novel packages for LLM agents and humans.",
    )
    p.add_argument("-c", "--config", help="Path to config.toml (default: ./config.toml)")

    sub = p.add_subparsers(dest="command", required=True)

    p_proc = sub.add_parser("process", help="Process one or more video files into graphic-novel packages")
    p_proc.add_argument("video", nargs="+", help="Path(s) to input video file(s) (.mkv, .mp4, etc.)")
    p_proc.add_argument("-o", "--output-dir", help="Override output package directory")
    p_proc.add_argument("--force", action="store_true", help="Re-run all stages from scratch")
    p_proc.add_argument(
        "--from-stage",
        choices=STAGES,
        help="Resume/re-run starting from a specific pipeline stage",
    )
    p_proc.add_argument(
        "--keep-scratch",
        action="store_true",
        help="Keep intermediate scratch files in /var/tmp/lobster-watch",
    )
    p_proc.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary")
    p_proc.set_defaults(func=cmd_process)

    p_rer = sub.add_parser(
        "rerender",
        help="Instantly re-render markdown/HTML/manifest after editing speakers.json",
    )
    p_rer.add_argument("target", help="Video file path or output package directory")
    p_rer.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary")
    p_rer.set_defaults(func=cmd_rerender)

    p_stat = sub.add_parser("status", help="Check processing status of a video file")
    p_stat.add_argument("video", help="Path to input video file")
    p_stat.add_argument("--json", action="store_true", help="Emit machine-readable JSON status")
    p_stat.set_defaults(func=cmd_status)

    p_vb = sub.add_parser("voicebank", help="Inspect or manage stored series voiceprints")
    vb_sub = p_vb.add_subparsers(dest="vb_action", required=True)

    p_vb_ls = vb_sub.add_parser("list", help="List stored character voiceprints")
    p_vb_ls.add_argument("--series", help="Filter by series_slug (e.g. star-trek-deep-space-nine)")
    p_vb_ls.add_argument("--json", action="store_true", help="Emit JSON")
    p_vb_ls.set_defaults(func=cmd_voicebank)

    p_vb_rm = vb_sub.add_parser("delete", help="Delete a voiceprint entry by ID")
    p_vb_rm.add_argument("id", type=int, help="Voiceprint ID to remove")
    p_vb_rm.set_defaults(func=cmd_voicebank)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
