from __future__ import annotations

import io
import json
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

from lobster_watch.config import AppConfig
from lobster_watch.diarize import (
    SpeakerTurn,
    find_clean_utterances_for_cluster,
)
from lobster_watch.metadata import MediaMetadata
from lobster_watch.subtitles import SubtitleEntry
from lobster_watch.utils import format_timestamp
from lobster_watch.voicebank import VoiceBank


class GeminiSpeakerPrediction(BaseModel):
    character_name: str = Field(
        description="Canonical character name (e.g. 'Benjamin Sisko', 'Hawkeye Pierce'), a descriptive role if unnamed minor character (e.g. 'P.A. Announcer'), or 'Unknown'."
    )
    is_named_character: bool = Field(
        description="True ONLY if character_name is a specific named character (recurring cast or named guest character), False for generic roles like 'Guard', 'Doctor', 'Man on P.A.', or 'Unknown'."
    )
    confidence: float = Field(
        description="Confidence from 0.0 to 1.0 that this speaker cluster belongs to character_name."
    )
    reasoning: str = Field(
        description="Brief 1-sentence explanation citing visual cues and/or dialogue context."
    )


@dataclass
class SpeakerAssignment:
    cluster_id: str
    name: str
    method: str  # "voicebank", "gemini", "cc_hint", "unmatched"
    confidence: float
    line_count: int
    spoken_duration_sec: float
    enrolled_voiceprint_id: Optional[int] = None
    reasoning: str = ""
    cc_hints: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SpeakerAssignment":
        return cls(**data)


def _load_face_detector() -> Optional[cv2.CascadeClassifier]:
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if cascade_path.is_file():
        det = cv2.CascadeClassifier(str(cascade_path))
        if not det.empty():
            return det
    return None


def extract_display_frame_rgb(
    video_path: Path,
    timestamp_sec: float,
    display_width: int,
    display_height: int,
) -> Optional[np.ndarray]:
    ts = max(0.0, timestamp_sec)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{ts:.3f}",
        "-i",
        str(video_path),
        "-vf",
        f"scale={display_width}:{display_height}",
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        return None
    with Image.open(io.BytesIO(proc.stdout)) as img:
        return np.asarray(img.convert("RGB"))


def _score_speaker_candidate_frame(
    rgb: np.ndarray, face_detector: Optional[cv2.CascadeClassifier]
) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    brightness = float(gray.mean())
    if brightness < 14.0:
        return -1000.0
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    face_bonus = 0.0
    if face_detector is not None:
        faces = face_detector.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=4, minSize=(36, 36)
        )
        n_faces = len(faces)
        if n_faces == 1:
            # Ideal: single clear character on screen
            face_bonus = 500.0
        elif n_faces == 2:
            face_bonus = 250.0
        elif n_faces > 2:
            face_bonus = 100.0
    return face_bonus + min(sharpness, 400.0)


def select_diverse_utterances(
    candidates: List[SubtitleEntry],
    fallback_entries: List[SubtitleEntry],
    max_samples: int = 4,
    min_separation_sec: float = 25.0,
) -> List[SubtitleEntry]:
    pool = sorted(
        candidates if candidates else fallback_entries,
        key=lambda e: (e.end_sec - e.start_sec),
        reverse=True,
    )
    chosen: List[SubtitleEntry] = []
    for entry in pool:
        mid = 0.5 * (entry.start_sec + entry.end_sec)
        if all(abs(mid - 0.5 * (c.start_sec + c.end_sec)) >= min_separation_sec for c in chosen):
            chosen.append(entry)
            if len(chosen) >= max_samples:
                break

    if len(chosen) < max_samples:
        for entry in pool:
            if entry not in chosen:
                chosen.append(entry)
                if len(chosen) >= max_samples:
                    break

    chosen.sort(key=lambda e: e.start_sec)
    return chosen


def build_candidate_contact_sheet(
    video_path: Path,
    metadata: MediaMetadata,
    samples: List[SubtitleEntry],
    max_width: int = 1024,
) -> Optional[bytes]:
    face_detector = _load_face_detector()
    frames: List[Tuple[SubtitleEntry, Image.Image]] = []

    for entry in samples[:4]:
        dur = max(0.2, entry.end_sec - entry.start_sec)
        probe_offsets = [0.5] if dur < 1.4 else [0.3, 0.55, 0.75]
        best_rgb: Optional[np.ndarray] = None
        best_score = -1e9
        for frac in probe_offsets:
            ts = entry.start_sec + dur * frac
            rgb = extract_display_frame_rgb(
                video_path, ts, metadata.display_width, metadata.display_height
            )
            if rgb is None:
                continue
            sc = _score_speaker_candidate_frame(rgb, face_detector)
            if sc > best_score:
                best_score = sc
                best_rgb = rgb
        if best_rgb is not None:
            frames.append((entry, Image.fromarray(best_rgb)))

    if not frames:
        return None

    cell_w = max_width // 2
    aspect = metadata.display_height / float(max(1, metadata.display_width))
    cell_h = max(180, int(round(cell_w * aspect)))
    rows = 1 if len(frames) <= 2 else 2
    cols = 1 if len(frames) == 1 else 2

    canvas_w = cell_w * cols
    canvas_h = cell_h * rows
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for idx, (entry, img) in enumerate(frames):
        r, c = divmod(idx, 2)
        x0, y0 = c * cell_w, r * cell_h
        resized = img.resize((cell_w - 4, cell_h - 4), Image.Resampling.LANCZOS)
        canvas.paste(resized, (x0 + 2, y0 + 2))

        badge = f"Sample {idx + 1} @ {format_timestamp(entry.start_sec)}"
        bbox = draw.textbbox((0, 0), badge, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        bx, by = x0 + 8, y0 + 8
        draw.rectangle([bx - 4, by - 3, bx + tw + 6, by + th + 4], fill=(0, 0, 0))
        draw.text((bx + 1, by), badge, fill=(255, 230, 120), font=font)

    out = io.BytesIO()
    canvas.save(out, format="JPEG", quality=85, optimize=True)
    return out.getvalue()


def _format_dialogue_context_for_samples(
    target_cluster: str,
    samples: List[SubtitleEntry],
    all_entries: List[SubtitleEntry],
    known_names: Dict[str, str],
    window: int = 3,
) -> str:
    pos_by_idx = {e.index: pos for pos, e in enumerate(all_entries)}
    blocks: List[str] = []

    for s_num, sample in enumerate(samples, start=1):
        center = pos_by_idx.get(sample.index, 0)
        lo = max(0, center - window)
        hi = min(len(all_entries), center + window + 1)
        lines = [f"--- Sample {s_num} (around {format_timestamp(sample.start_sec)}) ---"]
        for e in all_entries[lo:hi]:
            ts = format_timestamp(e.start_sec)
            if e.kind == "cue":
                lines.append(f"  [{ts}] {e.text}")
                continue
            if e.cluster_id == target_cluster:
                prefix = f">>> TARGET SPEAKER ({target_cluster})"
                if e.speaker_hint:
                    prefix += f" [CC tag: {e.speaker_hint}]"
            elif e.cluster_id and e.cluster_id in known_names:
                prefix = f"    {known_names[e.cluster_id]}"
            elif e.speaker_hint:
                prefix = f"    {e.cluster_id or 'Other'} [CC tag: {e.speaker_hint}]"
            else:
                prefix = f"    {e.cluster_id or 'Other Speaker'}"
            lines.append(f"{prefix} [{ts}]: {e.text}")
        blocks.append("\n".join(lines))

    return "\n\n".join(blocks)


def query_gemini_for_speaker(
    config: AppConfig,
    metadata: MediaMetadata,
    cluster_id: str,
    contact_sheet_jpeg: Optional[bytes],
    dialogue_context: str,
    cc_hints: Dict[str, int],
    known_cast: Dict[str, str],
) -> Optional[GeminiSpeakerPrediction]:
    if not config.credentials.gemini_api_key:
        return None

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=config.credentials.gemini_api_key)

    known_list = (
        ", ".join(sorted(set(known_cast.values()))) if known_cast else "None identified yet"
    )
    hints_str = (
        ", ".join(f"{k} (x{v})" for k, v in cc_hints.items()) if cc_hints else "None"
    )

    prompt = (
        "You are identifying an unknown voice-diarized speaker cluster in a TV episode or movie.\n"
        f"Media: {metadata.display_label}\n"
        f"Series/Movie: {metadata.series_name}\n"
    )
    if metadata.synopsis:
        prompt += f"Synopsis: {metadata.synopsis}\n"
    prompt += (
        f"Already identified speakers in this episode: {known_list}\n"
        f"Closed-caption speaker hints attached to {cluster_id}: {hints_str}\n\n"
        "IMPORTANT:\n"
        "- TV/movie editors sometimes show a reaction shot of the listener while the speaker is talking.\n"
        "- The attached image shows up to 4 frames taken from DIFFERENT moments where TARGET SPEAKER talks. "
        "Cross-reference the recurring face/costume across samples with the dialogue lines, how other characters "
        "address them, and your knowledge of this show/movie.\n"
        "- Use the character's canonical full/common name (e.g. 'Benjamin Sisko', 'Kira Nerys', 'Hawkeye Pierce', "
        "'Radar O\\'Reilly').\n"
        "- Set is_named_character=true ONLY for specific named characters, false for generic roles like 'P.A. Announcer' or 'Guard'.\n\n"
        f"Dialogue context for {cluster_id}:\n{dialogue_context}\n"
    )

    contents: List[Any] = []
    if contact_sheet_jpeg is not None:
        contents.append(
            types.Part.from_bytes(data=contact_sheet_jpeg, mime_type="image/jpeg")
        )
    contents.append(prompt)

    gen_cfg_kwargs: Dict[str, Any] = {
        "temperature": 0.1,
    }
    if config.models.gemini_google_search:
        gen_cfg_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]
        prompt_json_suffix = (
            '\nRespond ONLY with a JSON object matching: '
            '{"character_name": "...", "is_named_character": true, "confidence": 0.9, "reasoning": "..."}'
        )
        contents[-1] = prompt + prompt_json_suffix
    else:
        gen_cfg_kwargs["response_mime_type"] = "application/json"
        gen_cfg_kwargs["response_schema"] = GeminiSpeakerPrediction

    resp = client.models.generate_content(
        model=config.models.gemini_model,
        contents=contents,
        config=types.GenerateContentConfig(**gen_cfg_kwargs),
    )

    if getattr(resp, "parsed", None) is not None and isinstance(
        resp.parsed, GeminiSpeakerPrediction
    ):
        return resp.parsed

    raw_text = (resp.text or "").strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        if raw_text.lower().startswith("json"):
            raw_text = raw_text[4:].strip()
    data = json.loads(raw_text)
    return GeminiSpeakerPrediction.model_validate(data)


def identify_episode_speakers(
    config: AppConfig,
    metadata: MediaMetadata,
    aligned_entries: List[SubtitleEntry],
    raw_turns: List[SpeakerTurn],
    cluster_clean_speech_sec: Dict[str, float],
    cluster_embeddings: Dict[str, np.ndarray],
    voicebank: VoiceBank,
    scratch_dir: Optional[Path] = None,
) -> Dict[str, SpeakerAssignment]:
    video_path = Path(metadata.source_path)

    # Gather per-cluster stats
    line_counts: Counter[str] = Counter()
    spoken_dur: Dict[str, float] = {}
    specific_hints: Dict[str, Counter[str]] = {}
    all_hints: Dict[str, Counter[str]] = {}
    entries_by_cluster: Dict[str, List[SubtitleEntry]] = {}

    for e in aligned_entries:
        if e.kind != "dialogue" or not e.cluster_id:
            continue
        cid = e.cluster_id
        line_counts[cid] += 1
        spoken_dur[cid] = round(spoken_dur.get(cid, 0.0) + max(0.0, e.end_sec - e.start_sec), 3)
        entries_by_cluster.setdefault(cid, []).append(e)
        if e.speaker_hint:
            all_hints.setdefault(cid, Counter())[e.speaker_hint] += 1
            if not e.is_generic_hint:
                specific_hints.setdefault(cid, Counter())[e.speaker_hint] += 1

    # Step 1: Match against Series Voice Bank
    vb_matches = voicebank.match_episode_clusters(
        series_slug=metadata.series_slug,
        cluster_embeddings=cluster_embeddings,
        threshold=config.speaker_id.voicebank_match_threshold,
    )

    assignments: Dict[str, SpeakerAssignment] = {}
    known_names: Dict[str, str] = {}

    for cid, match in vb_matches.items():
        assignments[cid] = SpeakerAssignment(
            cluster_id=cid,
            name=match.character_name,
            method="voicebank",
            confidence=match.similarity,
            line_count=line_counts[cid],
            spoken_duration_sec=spoken_dur.get(cid, 0.0),
            enrolled_voiceprint_id=match.voiceprint_id,
            reasoning=f"Matched series voiceprint #{match.voiceprint_id} (cosine={match.similarity:.3f})",
            cc_hints=dict(all_hints.get(cid, {})),
        )
        known_names[cid] = match.character_name

    # Sort remaining clusters by line_count descending so major characters are resolved first
    remaining_clusters = sorted(
        [cid for cid in line_counts if cid not in assignments],
        key=lambda c: (line_counts[c], spoken_dur.get(c, 0.0)),
        reverse=True,
    )

    unmatched_counter = 1
    for cid in remaining_clusters:
        n_lines = line_counts[cid]
        c_hints = dict(all_hints.get(cid, {}))
        spec_hints = specific_hints.get(cid, Counter())

        should_ask_gemini = (
            bool(config.credentials.gemini_api_key)
            and (n_lines >= config.speaker_id.min_lines_for_gemini or bool(spec_hints))
        )

        pred: Optional[GeminiSpeakerPrediction] = None
        if should_ask_gemini:
            clean_utts = find_clean_utterances_for_cluster(
                cid, aligned_entries, raw_turns, min_duration_sec=1.1
            )
            samples = select_diverse_utterances(
                clean_utts, entries_by_cluster.get(cid, []), max_samples=4
            )
            sheet_jpeg = build_candidate_contact_sheet(
                video_path, metadata, samples, max_width=config.panels.page_width_px
            )
            if scratch_dir is not None and sheet_jpeg is not None:
                sheets_dir = scratch_dir / "speaker_sheets"
                sheets_dir.mkdir(parents=True, exist_ok=True)
                (sheets_dir / f"{cid}.jpg").write_bytes(sheet_jpeg)

            dlg_ctx = _format_dialogue_context_for_samples(
                cid, samples, aligned_entries, known_names
            )
            try:
                pred = query_gemini_for_speaker(
                    config=config,
                    metadata=metadata,
                    cluster_id=cid,
                    contact_sheet_jpeg=sheet_jpeg,
                    dialogue_context=dlg_ctx,
                    cc_hints=c_hints,
                    known_cast=known_names,
                )
            except Exception as exc:
                print(f"[speaker_id] Warning: Gemini lookup failed for {cid}: {exc}")
                pred = None

        if (
            pred is not None
            and pred.character_name.strip()
            and pred.character_name.strip().lower() != "unknown"
            and pred.confidence >= 0.45
        ):
            chosen_name = pred.character_name.strip()
            enrolled_id: Optional[int] = None
            clean_dur = cluster_clean_speech_sec.get(cid, 0.0)
            if (
                pred.is_named_character
                and pred.confidence >= config.speaker_id.voicebank_enroll_confidence
                and cid in cluster_embeddings
                and clean_dur >= max(3.0, config.speaker_id.min_clean_segment_sec * 2)
            ):
                enrolled_id = voicebank.enroll(
                    series_slug=metadata.series_slug,
                    series_name=metadata.series_name,
                    character_name=chosen_name,
                    embedding=cluster_embeddings[cid],
                    confidence=pred.confidence,
                    source_episode=metadata.display_label,
                )

            assignments[cid] = SpeakerAssignment(
                cluster_id=cid,
                name=chosen_name,
                method="gemini",
                confidence=round(float(pred.confidence), 4),
                line_count=n_lines,
                spoken_duration_sec=spoken_dur.get(cid, 0.0),
                enrolled_voiceprint_id=enrolled_id,
                reasoning=pred.reasoning,
                cc_hints=c_hints,
            )
            known_names[cid] = chosen_name
            continue

        # Fallback to specific or generic CC hints ONLY if dominant for this cluster
        total_hint_occurrences = sum(c_hints.values())
        if spec_hints:
            top_hint, top_count = spec_hints.most_common(1)[0]
            if top_count / float(max(1, n_lines)) >= 0.25 and top_count >= 0.5 * total_hint_occurrences:
                assignments[cid] = SpeakerAssignment(
                    cluster_id=cid,
                    name=top_hint,
                    method="cc_hint",
                    confidence=0.65,
                    line_count=n_lines,
                    spoken_duration_sec=spoken_dur.get(cid, 0.0),
                    reasoning="Derived from dominant closed-caption speaker prefix",
                    cc_hints=c_hints,
                )
                known_names[cid] = top_hint
                continue

        if c_hints:
            top_hint, top_count = Counter(c_hints).most_common(1)[0]
            if top_count / float(max(1, n_lines)) >= 0.25 and top_count >= 0.5 * total_hint_occurrences:
                assignments[cid] = SpeakerAssignment(
                    cluster_id=cid,
                    name=top_hint,
                    method="cc_hint",
                    confidence=0.5,
                    line_count=n_lines,
                    spoken_duration_sec=spoken_dur.get(cid, 0.0),
                    reasoning="Derived from dominant closed-caption tag",
                    cc_hints=c_hints,
                )
                known_names[cid] = top_hint
                continue

        fallback_label = f"Speaker {unmatched_counter}"
        unmatched_counter += 1
        assignments[cid] = SpeakerAssignment(
            cluster_id=cid,
            name=fallback_label,
            method="unmatched",
            confidence=0.0,
            line_count=n_lines,
            spoken_duration_sec=spoken_dur.get(cid, 0.0),
            reasoning="Minor/mixed background speakers or below threshold",
            cc_hints=c_hints,
        )

    return assignments
