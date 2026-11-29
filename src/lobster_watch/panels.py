from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import imagehash
import numpy as np
from PIL import Image
from scenedetect import AdaptiveDetector, SceneManager, open_video

from lobster_watch.config import PanelsConfig
from lobster_watch.metadata import ChapterInfo, MediaMetadata
from lobster_watch.subtitles import SubtitleEntry


@dataclass
class ShotInterval:
    start_sec: float
    end_sec: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


@dataclass
class SelectedPanel:
    panel_id: int
    timestamp_sec: float
    shot_start_sec: float
    shot_end_sec: float
    sharpness: float
    dhash_hex: str
    is_silent_beat: bool
    image_rel_path: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SelectedPanel":
        return cls(**data)


def detect_camera_shots(
    video_path: Path,
    duration_sec: float,
    max_shot_len_sec: float = 16.0,
) -> List[ShotInterval]:
    video = open_video(str(video_path))
    scene_manager = SceneManager()
    scene_manager.add_detector(AdaptiveDetector(adaptive_threshold=3.0, min_scene_len=15))
    scene_manager.detect_scenes(video=video, show_progress=False)
    scene_list = scene_manager.get_scene_list()

    raw_shots: List[ShotInterval] = []
    if not scene_list:
        raw_shots.append(ShotInterval(0.0, max(1.0, duration_sec)))
    else:
        for start_tc, end_tc in scene_list:
            s = float(start_tc.seconds)
            e = float(end_tc.seconds)
            if e - s >= 0.30:
                raw_shots.append(ShotInterval(round(s, 3), round(e, 3)))

    if not raw_shots:
        raw_shots.append(ShotInterval(0.0, max(1.0, duration_sec)))

    # Split very long continuous takes so visual pacing never stalls
    final_shots: List[ShotInterval] = []
    for sh in raw_shots:
        if sh.duration <= max_shot_len_sec:
            final_shots.append(sh)
        else:
            n_parts = max(2, int(np.ceil(sh.duration / (max_shot_len_sec * 0.75))))
            step = sh.duration / n_parts
            for k in range(n_parts):
                sub_s = round(sh.start_sec + k * step, 3)
                sub_e = round(sh.end_sec if k == n_parts - 1 else sh.start_sec + (k + 1) * step, 3)
                final_shots.append(ShotInterval(sub_s, sub_e))

    return final_shots


def _has_dialogue_overlap(
    start_sec: float, end_sec: float, dialogue_intervals: List[Tuple[float, float]]
) -> bool:
    for ds, de in dialogue_intervals:
        if de < start_sec:
            continue
        if ds > end_sec:
            break
        if min(end_sec, de) - max(start_sec, ds) > 0.15:
            return True
    return False


def _chapter_for_ts(ts: float, chapters: List[ChapterInfo]) -> int:
    for ch in chapters:
        if ch.start_sec <= ts < ch.end_sec:
            return ch.index
    return 0


def _hex_hamming(h1: str, h2: str) -> int:
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def extract_and_select_panels(
    metadata: MediaMetadata,
    subtitles: List[SubtitleEntry],
    panels_cfg: PanelsConfig,
    panel_cache_dir: Path,
) -> List[SelectedPanel]:
    """
    Detects camera shots, samples sharp SAR-corrected frames in a single forward OpenCV pass,
    deduplicates repetitive shot-reverse-shot angles within each scene while preserving silent
    visual action beats, paces to target comic density, and saves per-panel JPEGs in scratch.
    """
    video_path = Path(metadata.source_path)
    panel_cache_dir.mkdir(parents=True, exist_ok=True)

    max_shot = max(10.0, panels_cfg.max_visual_gap_sec * 1.4)
    shots = detect_camera_shots(video_path, metadata.duration_sec, max_shot_len_sec=max_shot)

    dialogue_intervals = sorted(
        [(e.start_sec, e.end_sec) for e in subtitles if e.kind == "dialogue"]
    )

    cell_w = max(256, panels_cfg.page_width_px // 2)
    aspect = metadata.display_height / float(max(1, metadata.display_width))
    cell_h = max(160, int(round(cell_w * aspect)))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")

    raw_candidates: List[Tuple[ShotInterval, float, float, str, bool, np.ndarray]] = []
    try:
        for sh in shots:
            margin = min(0.15, sh.duration * 0.2)
            inner_s = sh.start_sec + margin
            inner_e = max(inner_s, sh.end_sec - margin)
            if sh.duration >= 2.2:
                probe_times = [
                    inner_s + 0.30 * (inner_e - inner_s),
                    inner_s + 0.65 * (inner_e - inner_s),
                ]
            else:
                probe_times = [0.5 * (sh.start_sec + sh.end_sec)]

            best_rgb: Optional[np.ndarray] = None
            best_ts = probe_times[0]
            best_score = -1e9
            best_sharp = 0.0

            for ts in probe_times:
                cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, ts * 1000.0))
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    continue
                resized_bgr = cv2.resize(
                    bgr, (cell_w, cell_h), interpolation=cv2.INTER_AREA
                )
                gray = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)
                mean_luma = float(gray.mean())
                std_luma = float(gray.std())
                sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

                # Penalize near-black fade frames or solid-color slates
                penalty = 0.0
                if mean_luma < 12.0 or std_luma < 6.0:
                    penalty = 500.0
                score = sharpness - penalty
                if score > best_score:
                    best_score = score
                    best_sharp = sharpness
                    best_ts = ts
                    best_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)

            if best_rgb is None:
                continue

            # Skip pure black transition shots unless video has almost nothing else
            if best_score < -250.0 and len(shots) > 4:
                continue

            pil_img = Image.fromarray(best_rgb)
            dhash_hex = str(imagehash.dhash(pil_img))
            is_silent = not _has_dialogue_overlap(sh.start_sec, sh.end_sec, dialogue_intervals)
            raw_candidates.append(
                (sh, round(best_ts, 3), round(best_sharp, 2), dhash_hex, is_silent, best_rgb)
            )
    finally:
        cap.release()

    if not raw_candidates:
        # Fallback: extract single frame near start via OpenCV/PIL black placeholder
        placeholder = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
        raw_candidates.append(
            (ShotInterval(0.0, max(1.0, metadata.duration_sec)), 0.0, 0.0, "0" * 16, True, placeholder)
        )

    # Pass 1: Deduplicate repetitive shot-reverse-shot camera angles within the same scene
    deduped: List[Tuple[ShotInterval, float, float, str, bool, np.ndarray]] = []
    recent_window: List[Tuple[float, str, int]] = []  # (ts, dhash, chapter_idx)

    for cand in raw_candidates:
        sh, ts, sharp, dhash_hex, is_silent, rgb = cand
        chap_idx = _chapter_for_ts(ts, metadata.chapters)

        if not deduped:
            deduped.append(cand)
            recent_window.append((ts, dhash_hex, chap_idx))
            continue

        prev_ts = deduped[-1][1]
        prev_hash = deduped[-1][3]
        gap = ts - prev_ts
        dist_from_prev = _hex_hamming(dhash_hex, prev_hash)

        # Force keep on chapter change, or on max_visual_gap_sec (unless nearly identical to the immediately preceding panel)
        effective_max_gap = (
            panels_cfg.max_visual_gap_sec * 2.0
            if dist_from_prev <= 6
            else panels_cfg.max_visual_gap_sec
        )
        if gap >= effective_max_gap or chap_idx != recent_window[-1][2]:
            deduped.append(cand)
            recent_window.append((ts, dhash_hex, chap_idx))
            recent_window = [r for r in recent_window if ts - r[0] <= 45.0 and r[2] == chap_idx][-6:]
            continue

        recent_window = [r for r in recent_window if ts - r[0] <= 45.0 and r[2] == chap_idx][-6:]
        # Silent beats use a stricter threshold so visual action cuts aren't over-collapsed
        thresh = (
            max(5, panels_cfg.scene_dedup_hash_distance - 4)
            if is_silent
            else panels_cfg.scene_dedup_hash_distance
        )

        min_dist = min((_hex_hamming(dhash_hex, r[1]) for r in recent_window), default=64)
        if min_dist <= thresh:
            continue

        deduped.append(cand)
        recent_window.append((ts, dhash_hex, chap_idx))

    # Pass 2: Gentle density cap if rapid-cut montages produced far above target panel count
    sec_per_panel = max(3.0, panels_cfg.target_seconds_per_page / 4.0)
    target_panels = max(4, int(round(metadata.duration_sec / sec_per_panel)))
    max_panels = max(8, int(round(target_panels * 1.28)))

    while len(deduped) > max_panels and len(deduped) > 4:
        # Find the most visually redundant interior panel with small time gap to neighbors
        worst_idx = -1
        worst_importance = 1e12
        for idx in range(1, len(deduped) - 1):
            prev_ts, prev_hash = deduped[idx - 1][1], deduped[idx - 1][3]
            cur_ts, cur_sharp, cur_hash, cur_silent = (
                deduped[idx][1],
                deduped[idx][2],
                deduped[idx][3],
                deduped[idx][4],
            )
            next_ts, next_hash = deduped[idx + 1][1], deduped[idx + 1][3]
            span = next_ts - prev_ts
            # Don't create a visual gap larger than max_visual_gap_sec
            if span > panels_cfg.max_visual_gap_sec * 1.15:
                continue
            novelty = min(_hex_hamming(cur_hash, prev_hash), _hex_hamming(cur_hash, next_hash))
            silent_bonus = 8.0 if cur_silent else 0.0
            importance = novelty * 2.0 + span * 1.5 + silent_bonus + min(cur_sharp, 200.0) * 0.01
            if importance < worst_importance:
                worst_importance = importance
                worst_idx = idx

        if worst_idx == -1:
            break
        deduped.pop(worst_idx)

    # Save panel thumbnails to scratch panel_cache_dir
    selected: List[SelectedPanel] = []
    for idx, (sh, ts, sharp, dhash_hex, is_silent, rgb) in enumerate(deduped, start=1):
        rel_name = f"panel_{idx:04d}.jpg"
        out_path = panel_cache_dir / rel_name
        Image.fromarray(rgb).save(out_path, format="JPEG", quality=90)
        selected.append(
            SelectedPanel(
                panel_id=idx,
                timestamp_sec=ts,
                shot_start_sec=sh.start_sec,
                shot_end_sec=sh.end_sec,
                sharpness=sharp,
                dhash_hex=dhash_hex,
                is_silent_beat=is_silent,
                image_rel_path=rel_name,
            )
        )

    return selected
