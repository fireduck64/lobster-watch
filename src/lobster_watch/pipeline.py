from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from lobster_watch import PROCESSING_VERSION, get_manifest_processing_version
from lobster_watch.config import AppConfig
from lobster_watch.diarize import (
    SpeakerTurn,
    align_subtitles_to_diarization,
    run_diarization,
)
from lobster_watch.metadata import MediaMetadata, probe_media
from lobster_watch.panels import SelectedPanel, extract_and_select_panels
from lobster_watch.render import build_package
from lobster_watch.speaker_id import SpeakerAssignment, identify_episode_speakers
from lobster_watch.subtitles import (
    SubtitleEntry,
    extract_audio_wav,
    obtain_subtitles,
)
from lobster_watch.utils import (
    atomic_save_npz,
    atomic_write_json,
    compute_job_id,
    job_lock,
    resolve_package_dir,
)
from lobster_watch.voicebank import VoiceBank


STAGES = ("ingest", "diarize", "speakers", "panels", "render")


def _invalidate_from_stage(scratch_dir: Path, from_stage: str) -> None:
    if from_stage not in STAGES:
        raise ValueError(f"Unknown stage '{from_stage}'. Valid stages: {', '.join(STAGES)}")
    idx = STAGES.index(from_stage)
    stage_files = {
        "ingest": ["stage1_ingest.json", "audio.wav"],
        "diarize": ["stage2_diarization.json", "stage2_embeddings.npz"],
        "speakers": ["stage3_speakers.json"],
        "panels": ["stage4_panels.json"],
        "render": [],
    }
    for st in STAGES[idx:]:
        for fname in stage_files[st]:
            (scratch_dir / fname).unlink(missing_ok=True)
        if st == "panels":
            shutil.rmtree(scratch_dir / "panels_cache", ignore_errors=True)


def process_video(
    video_path: str | Path,
    config: AppConfig,
    output_dir: Optional[Path] = None,
    force: bool = False,
    from_stage: Optional[str] = None,
    keep_scratch: bool = False,
    quiet: bool = False,
    target_version: int = PROCESSING_VERSION,
) -> Dict[str, Any]:
    abs_video = Path(video_path).expanduser().resolve()
    if not abs_video.is_file():
        raise FileNotFoundError(f"Input video not found: {abs_video}")

    job_id = compute_job_id(abs_video)
    pkg_dir = (
        output_dir.expanduser().resolve()
        if output_dir is not None
        else resolve_package_dir(abs_video, config.paths.media_root, config.packages_root)
    )
    manifest_path = pkg_dir / "manifest.json"
    scratch_dir = config.scratch_jobs_dir / job_id

    def log(msg: str) -> None:
        if not quiet:
            print(msg, flush=True)

    with job_lock(config.locks_dir, job_id, blocking=True):
        upgrading_from: Optional[int] = None
        if manifest_path.is_file() and not force and from_stage is None:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            pkg_ver = get_manifest_processing_version(data)
            if pkg_ver >= target_version:
                log(f"[lobster-watch] Already processed (v{pkg_ver}): {manifest_path}")
                return {
                    "status": "already_processed",
                    "processing_version": pkg_ver,
                    "package_dir": str(pkg_dir),
                    "manifest_path": str(manifest_path),
                    "html_path": str(pkg_dir / "index.html"),
                    "total_pages": data.get("total_pages", 0),
                    "display_label": data.get("display_label", abs_video.stem),
                }
            upgrading_from = pkg_ver
            log(
                f"[lobster-watch] Upgrading outdated package (v{pkg_ver} -> v{target_version}): "
                f"{abs_video.name}"
            )

        t0 = time.monotonic()
        scratch_dir.mkdir(parents=True, exist_ok=True)
        scratch_meta_path = scratch_dir / "scratch_meta.json"
        scratch_ver = 0
        if scratch_meta_path.is_file():
            try:
                scratch_ver = int(
                    json.loads(scratch_meta_path.read_text(encoding="utf-8")).get(
                        "processing_version", 0
                    )
                )
            except Exception:
                scratch_ver = 0

        if force or upgrading_from is not None or scratch_ver != target_version:
            _invalidate_from_stage(scratch_dir, "ingest")
            atomic_write_json(scratch_meta_path, {"processing_version": int(target_version)})
        elif from_stage is not None:
            _invalidate_from_stage(scratch_dir, from_stage)

        # ---------------- Stage 1: Ingest & Subtitles ----------------
        s1_path = scratch_dir / "stage1_ingest.json"
        wav_path = scratch_dir / "audio.wav"
        if s1_path.is_file() and wav_path.is_file():
            log("[1/5] Loading cached ingest & subtitles...")
            s1_data = json.loads(s1_path.read_text(encoding="utf-8"))
            metadata = MediaMetadata.from_dict(s1_data["metadata"])
            subtitle_source = str(s1_data["subtitle_source"])
            raw_subtitles = [SubtitleEntry.from_dict(x) for x in s1_data["subtitles"]]
        else:
            log(f"[1/5] Probing media & extracting audio/subtitles: {abs_video.name}")
            metadata = probe_media(abs_video)
            extract_audio_wav(abs_video, metadata.audio_stream_index, wav_path)
            raw_subtitles, subtitle_source = obtain_subtitles(
                metadata=metadata,
                wav_path=wav_path,
                whisper_model=config.models.whisper_model,
                device=config.models.device,
                whisper_compute_type=config.models.whisper_compute_type,
            )
            atomic_write_json(
                s1_path,
                {
                    "metadata": metadata.to_dict(),
                    "subtitle_source": subtitle_source,
                    "subtitles": [e.to_dict() for e in raw_subtitles],
                },
            )
            log(
                f"      {metadata.display_label} ({metadata.display_width}x{metadata.display_height}, "
                f"{len(raw_subtitles)} cues via {subtitle_source})"
            )

        # ---------------- Stage 2: Diarization & Alignment ----------------
        s2_path = scratch_dir / "stage2_diarization.json"
        s2_emb_path = scratch_dir / "stage2_embeddings.npz"
        if s2_path.is_file() and s2_emb_path.is_file():
            log("[2/5] Loading cached speaker diarization...")
            s2_data = json.loads(s2_path.read_text(encoding="utf-8"))
            raw_turns = [SpeakerTurn.from_dict(t) for t in s2_data["turns"]]
            cluster_clean_sec = {
                str(k): float(v) for k, v in s2_data.get("cluster_clean_speech_sec", {}).items()
            }
            aligned_subtitles = [
                SubtitleEntry.from_dict(x) for x in s2_data["aligned_subtitles"]
            ]
            with np.load(s2_emb_path) as npz:
                cluster_embeddings = {k: npz[k].astype(np.float32) for k in npz.files}
        else:
            log(f"[2/5] Running speaker diarization ({config.models.diarization_model})...")
            diar = run_diarization(
                wav_path=wav_path,
                model_name=config.models.diarization_model,
                hf_token=config.credentials.hf_token,
                device=config.models.device,
                min_clean_segment_sec=config.speaker_id.min_clean_segment_sec,
                subtitles=raw_subtitles,
            )
            aligned_subtitles = (
                diar.aligned_subtitles
                if diar.aligned_subtitles is not None
                else align_subtitles_to_diarization(
                    raw_subtitles, diar.exclusive_turns, diar.turns
                )
            )
            raw_turns = diar.turns
            cluster_clean_sec = diar.cluster_clean_speech_sec
            cluster_embeddings = diar.embeddings

            atomic_save_npz(s2_emb_path, **cluster_embeddings)
            atomic_write_json(
                s2_path,
                {
                    "turns": [t.to_dict() for t in diar.turns],
                    "exclusive_turns": [t.to_dict() for t in diar.exclusive_turns],
                    "cluster_clean_speech_sec": cluster_clean_sec,
                    "aligned_subtitles": [e.to_dict() for e in aligned_subtitles],
                },
            )
            log(
                f"      Found {len(cluster_embeddings)} speaker voice clusters across "
                f"{len(diar.exclusive_turns)} turns "
                f"(refined {diar.cue_reassignments} short-turn cues via direct voice embeddings)"
            )

        # ---------------- Stage 3: Voice Bank + Gemini Speaker ID ----------------
        s3_path = scratch_dir / "stage3_speakers.json"
        if s3_path.is_file():
            log("[3/5] Loading cached speaker identifications...")
            s3_data = json.loads(s3_path.read_text(encoding="utf-8"))
            speaker_map = {
                cid: SpeakerAssignment.from_dict(val) for cid, val in s3_data.items()
            }
        else:
            log("[3/5] Identifying speakers (VoiceBank + Gemini contact sheets)...")
            voicebank = VoiceBank(config.voicebank_path)
            speaker_map = identify_episode_speakers(
                config=config,
                metadata=metadata,
                aligned_entries=aligned_subtitles,
                raw_turns=raw_turns,
                cluster_clean_speech_sec=cluster_clean_sec,
                cluster_embeddings=cluster_embeddings,
                voicebank=voicebank,
                scratch_dir=scratch_dir,
            )
            atomic_write_json(
                s3_path,
                {cid: assign.to_dict() for cid, assign in speaker_map.items()},
            )
            by_method: Dict[str, int] = {}
            for a in speaker_map.values():
                by_method[a.method] = by_method.get(a.method, 0) + 1
            log(f"      Speaker summary: {by_method}")

        # ---------------- Stage 4: Shot Detection & Key Panels ----------------
        s4_path = scratch_dir / "stage4_panels.json"
        panel_cache_dir = scratch_dir / "panels_cache"
        if s4_path.is_file() and panel_cache_dir.is_dir():
            log("[4/5] Loading cached key panels...")
            s4_data = json.loads(s4_path.read_text(encoding="utf-8"))
            panels: List[SelectedPanel] = [SelectedPanel.from_dict(p) for p in s4_data]
            if any(not (panel_cache_dir / p.image_rel_path).is_file() for p in panels):
                panels = []
        else:
            panels = []

        if not panels:
            log("[4/5] Detecting camera cuts & selecting graphic-novel panels...")
            panels = extract_and_select_panels(
                metadata=metadata,
                subtitles=aligned_subtitles,
                panels_cfg=config.panels,
                panel_cache_dir=panel_cache_dir,
            )
            atomic_write_json(s4_path, [p.to_dict() for p in panels])
            log(f"      Selected {len(panels)} key panels")

        # ---------------- Stage 5: Render Graphic Novel Package ----------------
        log(f"[5/5] Rendering graphic-novel pages & HTML viewer -> {pkg_dir}")
        manifest = build_package(
            package_dir=pkg_dir,
            metadata=metadata,
            subtitles=aligned_subtitles,
            subtitle_source=subtitle_source,
            speaker_map=speaker_map,
            panels=panels,
            panel_cache_dir=panel_cache_dir,
            panels_cfg=config.panels,
            processing_version=target_version,
        )

        if not keep_scratch:
            shutil.rmtree(scratch_dir, ignore_errors=True)

        elapsed = round(time.monotonic() - t0, 1)
        log(
            f"[lobster-watch] Done in {elapsed}s (v{manifest['processing_version']}): "
            f"{manifest['total_pages']} pages ({manifest['total_panels']} panels) -> "
            f"{pkg_dir / 'index.html'}"
        )

        return {
            "status": "upgraded" if upgrading_from is not None else "completed",
            "processing_version": manifest["processing_version"],
            "previous_version": upgrading_from,
            "elapsed_sec": elapsed,
            "package_dir": str(pkg_dir),
            "manifest_path": str(manifest_path),
            "html_path": str(pkg_dir / "index.html"),
            "total_pages": manifest["total_pages"],
            "total_panels": manifest["total_panels"],
            "display_label": manifest["display_label"],
        }
