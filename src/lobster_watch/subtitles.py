from __future__ import annotations

import gc
import html
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from lobster_watch.metadata import MediaMetadata
from lobster_watch.utils import make_temp_path


SRT_TIMESTAMP_RE = re.compile(
    r"(?P<sh>\d{1,2}):(?P<sm>\d{2}):(?P<ss>\d{2})[,.](?P<sms>\d{1,3})\s*-->\s*"
    r"(?P<eh>\d{1,2}):(?P<em_>\d{2}):(?P<es>\d{2})[,.](?P<ems>\d{1,3})"
)
HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
ASS_TAG_RE = re.compile(r"\{\\[^}]*\}")
DOUBLE_APOS_RE = re.compile(r"['’]{2,}")

# Matches leading "PICARD: Resistance is futile." or "DR. BASHIR:\nHello."
SPEAKER_COLON_RE = re.compile(
    r"^(?P<speaker>[A-Z][A-Za-z0-9 .'\-]{1,28}):\s*(?P<rest>.+)$",
    re.DOTALL,
)

# Bracketed cue at start of block followed by spoken text, e.g. "[ Man On P.A. ]\nATTENTION..."
LEADING_BRACKET_RE = re.compile(
    r"^[\[(]\s*(?P<bracket>[^\]\)\n]{2,40}?)\s*[\])]\s*\n+(?P<rest>.+)$",
    re.DOTALL,
)

SOUND_EFFECT_WORDS = {
    "alarm",
    "applause",
    "beep",
    "beeping",
    "bell",
    "blaring",
    "boom",
    "breathing",
    "buzzing",
    "cheering",
    "chuckles",
    "chuckling",
    "clanging",
    "clicking",
    "clattering",
    "cough",
    "coughing",
    "crash",
    "crashing",
    "creaking",
    "crying",
    "door",
    "engine",
    "explosion",
    "exhales",
    "footsteps",
    "gasp",
    "gasping",
    "gasps",
    "giggles",
    "groan",
    "groaning",
    "groans",
    "grunt",
    "grunts",
    "gunfire",
    "gunshot",
    "hissing",
    "horn",
    "hum",
    "humming",
    "inhales",
    "instrumental",
    "knock",
    "knocking",
    "laugh",
    "laughing",
    "laughs",
    "laughter",
    "moan",
    "moans",
    "murmuring",
    "music",
    "noise",
    "panting",
    "popping",
    "rain",
    "rattling",
    "ringing",
    "roar",
    "roaring",
    "rotors",
    "rumbling",
    "rustling",
    "scream",
    "screaming",
    "screams",
    "shouting",
    "sigh",
    "sighing",
    "sighs",
    "singing",
    "siren",
    "sirens",
    "sniffs",
    "sobbing",
    "sound",
    "static",
    "theme",
    "thunder",
    "thud",
    "tone",
    "water",
    "whimpering",
    "whirring",
    "whispering",
    "whistles",
    "wind",
    "yelling",
}

GENERIC_SPEAKER_HINTS = {
    "man",
    "woman",
    "boy",
    "girl",
    "voice",
    "all",
    "both",
    "crowd",
    "men",
    "women",
    "announcer",
    "narrator",
    "captain",
    "commander",
    "doctor",
    "lieutenant",
    "ensign",
    "major",
    "officer",
    "guard",
    "soldier",
    "pilot",
    "operator",
}


@dataclass
class SubtitleEntry:
    index: int
    start_sec: float
    end_sec: float
    kind: str  # "dialogue" or "cue"
    text: str
    speaker_hint: Optional[str] = None
    is_generic_hint: bool = False
    split_from_dual_cue: bool = False
    cluster_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SubtitleEntry":
        return cls(**data)


def _parse_ts(h: str, m: str, s: str, ms: str) -> float:
    ms_padded = ms.ljust(3, "0")[:3]
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms_padded) / 1000.0


def clean_subtitle_markup(raw_text: str) -> str:
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = ASS_TAG_RE.sub("", text)
    text = HTML_TAG_RE.sub("", text)
    text = html.unescape(text)
    text = DOUBLE_APOS_RE.sub("'", text)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines).strip()


def normalize_speaker_hint(raw_hint: str) -> Tuple[str, bool]:
    hint = re.sub(r"\s+", " ", raw_hint).strip(" []:()-")
    # Remove trailing modifiers like "(on comm)" or "(over radio)" for generic check
    core = re.sub(r"\s*\([^)]*\)\s*", "", hint).strip()
    if core.isupper() and len(core) > 2 and "." not in core:
        display = core.title()
    else:
        display = hint

    lower_words = set(re.findall(r"[a-z]+", core.lower()))
    is_generic = (
        core.lower() in GENERIC_SPEAKER_HINTS
        or bool(lower_words) and lower_words.issubset(
            GENERIC_SPEAKER_HINTS | {"on", "over", "in", "the", "p", "a", "pa", "comm", "radio", "tv", "1", "2", "3"}
        )
    )
    return display, is_generic


def _is_pure_cue_or_music(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    # Pure music lines with ♪ or ♫
    no_notes = re.sub(r"[♪♫]+", "", stripped).strip()
    if not no_notes:
        return True
    if "♪" in stripped or "♫" in stripped:
        # Often theme songs or "[ Man Singing ... ]"
        if stripped.startswith(("♪", "♫", "[", "(")) and stripped.endswith(("♪", "♫", "]", ")")):
            return True
    # Entire text wrapped in [...] or (...) with no text outside brackets
    without_brackets = re.sub(r"\[[^\]]*\]|\([^)]*\)", "", no_notes).strip(" -–—♪♫")
    return without_brackets == ""


def _split_dual_dialogue_lines(text: str) -> List[str]:
    lines = text.split("\n")
    turns: List[List[str]] = []
    hyphen_starts = sum(1 for ln in lines if re.match(r"^[-–—]\s*\S", ln))
    if hyphen_starts < 2:
        return [text]

    for ln in lines:
        if re.match(r"^[-–—]\s*\S", ln):
            cleaned_ln = re.sub(r"^[-–—]\s*", "", ln).strip()
            turns.append([cleaned_ln])
        elif turns:
            turns[-1].append(ln.strip())
        else:
            turns.append([ln.strip()])

    joined = [" ".join(part for part in t if part).strip() for t in turns]
    return [j for j in joined if j]


def _parse_single_turn(
    turn_text: str,
) -> Tuple[str, str, Optional[str], bool]:
    """Returns (kind, final_text, speaker_hint, is_generic_hint)."""
    if _is_pure_cue_or_music(turn_text):
        # Format cue cleanly in brackets if not already
        cue = re.sub(r"\s+", " ", turn_text).strip()
        return ("cue", cue, None, False)

    speaker_hint: Optional[str] = None
    is_generic = False
    working = turn_text.strip()

    # Check leading bracket like "[ Man On P.A. ]\nATTENTION..."
    bm = LEADING_BRACKET_RE.match(working)
    if bm:
        b_text = bm.group("bracket").strip()
        rest = bm.group("rest").strip()
        b_words = set(re.findall(r"[a-z]+", b_text.lower()))
        if rest and not (b_words & SOUND_EFFECT_WORDS):
            speaker_hint, is_generic = normalize_speaker_hint(b_text)
            working = rest

    # Check "PICARD: Resistance is futile."
    cm = SPEAKER_COLON_RE.match(working)
    if cm:
        cand = cm.group("speaker").strip()
        rest = cm.group("rest").strip()
        # Avoid false positives like "TIME: 0400" or "WARNING: Breach" when ALL CAPS isn't a person
        if cand.lower() not in {"warning", "caution", "note", "time", "date", "location", "status", "rule"}:
            speaker_hint, is_generic = normalize_speaker_hint(cand)
            working = rest

    # Collapse multi-line single-speaker subtitle cues into a single readable line
    one_line = re.sub(r"\s+", " ", working).strip()
    if not one_line or _is_pure_cue_or_music(one_line):
        return ("cue", one_line or turn_text.strip(), None, False)

    return ("dialogue", one_line, speaker_hint, is_generic)


def parse_srt_text(srt_content: str) -> List[SubtitleEntry]:
    normalized = srt_content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", normalized)
    entries: List[SubtitleEntry] = []
    next_idx = 0

    for block in blocks:
        lines = [ln.strip() for ln in block.strip().split("\n") if ln.strip()]
        if len(lines) < 2:
            continue

        ts_line_idx = 0
        ts_match = SRT_TIMESTAMP_RE.search(lines[0])
        if not ts_match and len(lines) >= 2:
            ts_match = SRT_TIMESTAMP_RE.search(lines[1])
            ts_line_idx = 1
        if not ts_match:
            continue

        start_sec = _parse_ts(
            ts_match.group("sh"),
            ts_match.group("sm"),
            ts_match.group("ss"),
            ts_match.group("sms"),
        )
        end_sec = _parse_ts(
            ts_match.group("eh"),
            ts_match.group("em_"),
            ts_match.group("es"),
            ts_match.group("ems"),
        )
        if end_sec <= start_sec:
            end_sec = start_sec + 1.0

        body_raw = "\n".join(lines[ts_line_idx + 1 :])
        cleaned = clean_subtitle_markup(body_raw)
        if not cleaned:
            continue

        turns = _split_dual_dialogue_lines(cleaned)
        is_dual = len(turns) > 1
        total_chars = max(1, sum(len(t) for t in turns))
        dur = end_sec - start_sec
        cursor = start_sec

        for idx_in_cue, turn in enumerate(turns):
            share = len(turn) / float(total_chars)
            t_start = cursor
            t_end = end_sec if idx_in_cue == len(turns) - 1 else (cursor + dur * share)
            cursor = t_end

            kind, final_text, speaker_hint, is_generic = _parse_single_turn(turn)
            if not final_text:
                continue

            entries.append(
                SubtitleEntry(
                    index=next_idx,
                    start_sec=round(t_start, 3),
                    end_sec=round(t_end, 3),
                    kind=kind,
                    text=final_text,
                    speaker_hint=speaker_hint,
                    is_generic_hint=is_generic,
                    split_from_dual_cue=is_dual,
                )
            )
            next_idx += 1

    return entries


def extract_text_subtitles(video_path: Path, stream_index: int) -> List[SubtitleEntry]:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-map",
        f"0:{stream_index}",
        "-f",
        "srt",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    srt_text = proc.stdout.decode("utf-8", errors="replace")
    return parse_srt_text(srt_text)


def extract_audio_wav(
    video_path: Path, audio_stream_index: int, dest_wav: Path
) -> Path:
    if dest_wav.is_file() and dest_wav.stat().st_size > 1024:
        return dest_wav

    tmp_wav = make_temp_path(dest_wav)
    try:
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-map",
            f"0:{audio_stream_index}",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            str(tmp_wav),
        ]
        subprocess.run(cmd, check=True)
        tmp_wav.replace(dest_wav)
    except BaseException:
        tmp_wav.unlink(missing_ok=True)
        raise
    return dest_wav


def _load_wav_mono_float32(wav_path: Path) -> "np.ndarray":
    import numpy as np
    from scipy.io import wavfile

    sr, data = wavfile.read(str(wav_path))
    if sr != 16000:
        raise ValueError(f"Expected 16000 Hz WAV for Whisper, got {sr} Hz: {wav_path}")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        return (data.astype(np.float32) / float(np.iinfo(data.dtype).max)).reshape(-1)
    return data.astype(np.float32).reshape(-1)


def transcribe_with_whisper(
    wav_path: Path,
    model_name: str = "medium.en",
    device: str = "cuda",
    compute_type: str = "int8_float16",
) -> List[SubtitleEntry]:
    import torch
    from faster_whisper import WhisperModel

    actual_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    actual_compute = compute_type if actual_device == "cuda" else "int8"

    # Load 16kHz mono float32 waveform directly to bypass PyAV version incompatibilities
    audio_arr = _load_wav_mono_float32(wav_path)

    model = WhisperModel(model_name, device=actual_device, compute_type=actual_compute)
    entries: List[SubtitleEntry] = []
    try:
        segments, _ = model.transcribe(
            audio_arr,
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
        )
        idx = 0
        for seg in segments:
            text = clean_subtitle_markup(seg.text or "")
            if not text:
                continue
            kind, final_text, speaker_hint, is_generic = _parse_single_turn(text)
            if not final_text:
                continue
            entries.append(
                SubtitleEntry(
                    index=idx,
                    start_sec=round(float(seg.start), 3),
                    end_sec=round(max(float(seg.end), float(seg.start) + 0.3), 3),
                    kind=kind,
                    text=final_text,
                    speaker_hint=speaker_hint,
                    is_generic_hint=is_generic,
                )
            )
            idx += 1
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return entries


def obtain_subtitles(
    metadata: MediaMetadata,
    wav_path: Path,
    whisper_model: str = "medium.en",
    device: str = "cuda",
    whisper_compute_type: str = "int8_float16",
) -> Tuple[List[SubtitleEntry], str]:
    """
    Returns (entries, source_kind) where source_kind is 'embedded_text' or 'whisper'.
    """
    video_path = Path(metadata.source_path)
    if metadata.selected_subtitle_stream is not None:
        entries = extract_text_subtitles(
            video_path, metadata.selected_subtitle_stream.stream_index
        )
        min_expected = 5 if metadata.duration_sec >= 120.0 else 1
        dialogue_count = sum(1 for e in entries if e.kind == "dialogue")
        if dialogue_count >= min_expected:
            return entries, "embedded_text"

    entries = transcribe_with_whisper(
        wav_path=wav_path,
        model_name=whisper_model,
        device=device,
        compute_type=whisper_compute_type,
    )
    return entries, "whisper"
