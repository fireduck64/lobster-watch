from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from lobster_watch.utils import slugify


TEXT_SUBTITLE_CODECS = {
    "subrip",
    "srt",
    "mov_text",
    "tx3g",
    "ass",
    "ssa",
    "webvtt",
    "text",
}

BITMAP_SUBTITLE_CODECS = {
    "dvd_subtitle",
    "dvdsub",
    "hdmv_pgs_subtitle",
    "pgssub",
    "dvb_subtitle",
    "xsub",
}

ENGLISH_LANG_CODES = {"eng", "en", "en-us", "en-gb", "en-ca", "en-au"}

SOURCE_PREFIX_RE = re.compile(
    r"^(?:dvd|bd|bluray|prime|amzn|nf|netflix|hulu|max|disney|web|tv|rip|remux)[-_]+",
    re.IGNORECASE,
)
SXXEXX_RE = re.compile(
    r"(?P<pre>.*?)(?:[._\s-]+|^)[Ss](?P<season>\d{1,2})[Ee](?P<episode>\d{1,3})(?:[-_]?[Ee](?P<episode_end>\d{1,3}))?(?:[._\s-]+(?P<post>.*))?$"
)
ALT_X_EP_RE = re.compile(
    r"(?P<pre>.*?)(?:[._\s-]+|^)(?P<season>\d{1,2})x(?P<episode>\d{2,3})(?:[._\s-]+(?P<post>.*))?$"
)
GENERIC_TITLE_RE = re.compile(r"^(?:title\s*\d+|track\s*\d+|episode\s*\d+|video)$", re.IGNORECASE)


@dataclass
class ChapterInfo:
    index: int
    start_sec: float
    end_sec: float
    title: str = ""


@dataclass
class SubtitleStreamInfo:
    stream_index: int
    codec_name: str
    language: str
    title: str
    is_text: bool
    is_forced: bool
    is_default: bool
    is_hearing_impaired: bool
    num_frames_hint: int


@dataclass
class MediaMetadata:
    source_path: str
    media_type: str  # "episode" or "movie"
    series_name: str
    series_slug: str
    season: Optional[int]
    episode: Optional[int]
    episode_end: Optional[int]
    title: str
    synopsis: str
    duration_sec: float
    video_stream_index: int
    video_codec: str
    coded_width: int
    coded_height: int
    sar: str
    display_width: int
    display_height: int
    fps: float
    audio_stream_index: int
    audio_codec: str
    selected_subtitle_stream: Optional[SubtitleStreamInfo]
    subtitle_streams: List[SubtitleStreamInfo] = field(default_factory=list)
    chapters: List[ChapterInfo] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MediaMetadata":
        sub_sel = data.get("selected_subtitle_stream")
        subs = [SubtitleStreamInfo(**s) for s in data.get("subtitle_streams", [])]
        chaps = [ChapterInfo(**c) for c in data.get("chapters", [])]
        return cls(
            source_path=data["source_path"],
            media_type=data["media_type"],
            series_name=data["series_name"],
            series_slug=data["series_slug"],
            season=data.get("season"),
            episode=data.get("episode"),
            episode_end=data.get("episode_end"),
            title=data.get("title", ""),
            synopsis=data.get("synopsis", ""),
            duration_sec=float(data["duration_sec"]),
            video_stream_index=int(data["video_stream_index"]),
            video_codec=data.get("video_codec", ""),
            coded_width=int(data["coded_width"]),
            coded_height=int(data["coded_height"]),
            sar=data.get("sar", "1:1"),
            display_width=int(data["display_width"]),
            display_height=int(data["display_height"]),
            fps=float(data.get("fps", 24.0)),
            audio_stream_index=int(data["audio_stream_index"]),
            audio_codec=data.get("audio_codec", ""),
            selected_subtitle_stream=SubtitleStreamInfo(**sub_sel) if sub_sel else None,
            subtitle_streams=subs,
            chapters=chaps,
        )

    @property
    def display_label(self) -> str:
        if self.media_type == "episode" and self.season is not None and self.episode is not None:
            ep_code = f"S{self.season:02d}E{self.episode:02d}"
            if self.episode_end and self.episode_end != self.episode:
                ep_code += f"-E{self.episode_end:02d}"
            base = f"{self.series_name} {ep_code}"
            if self.title:
                base += f" - {self.title}"
            return base
        if self.title and self.title != self.series_name:
            return f"{self.series_name} - {self.title}" if self.series_name else self.title
        return self.title or self.series_name or Path(self.source_path).stem


def _clean_series_display_name(raw_name: str) -> str:
    cleaned = SOURCE_PREFIX_RE.sub("", raw_name.strip())
    # Folder names like "Star Trek- Deep Space Nine" use "- " in place of ": "
    cleaned = re.sub(r"(?<=\w)-\s+", ": ", cleaned)
    cleaned = cleaned.replace("_", " ").strip()
    return cleaned


def _parse_ratio(ratio_str: Optional[str]) -> Optional[Tuple[int, int]]:
    if not ratio_str or ratio_str in ("0:1", "N/A", "0:0"):
        return None
    parts = re.split(r"[:/]", ratio_str.strip())
    if len(parts) != 2:
        return None
    try:
        num, den = int(parts[0]), int(parts[1])
        if num > 0 and den > 0:
            return num, den
    except ValueError:
        return None
    return None


def compute_display_dimensions(
    coded_width: int, coded_height: int, sar_str: Optional[str]
) -> Tuple[int, int, str]:
    ratio = _parse_ratio(sar_str)
    if not ratio or ratio[0] == ratio[1]:
        w = coded_width + (coded_width % 2)
        h = coded_height + (coded_height % 2)
        return w, h, "1:1"
    sar_num, sar_den = ratio
    scaled_w = int(round(coded_width * (sar_num / float(sar_den))))
    # Keep even dimensions for ffmpeg/PIL consistency
    if scaled_w % 2 == 1:
        scaled_w += 1
    even_h = coded_height + (coded_height % 2)
    return max(2, scaled_w), max(2, even_h), f"{sar_num}:{sar_den}"


def _parse_fps(rate_str: Optional[str]) -> float:
    if not rate_str:
        return 24.0
    if "/" in rate_str:
        parts = rate_str.split("/", 1)
        try:
            num, den = float(parts[0]), float(parts[1])
            if den > 0 and num > 0:
                return round(num / den, 4)
        except ValueError:
            return 24.0
    try:
        val = float(rate_str)
        return val if val > 0 else 24.0
    except ValueError:
        return 24.0


def _extract_tag_int(tags: Dict[str, Any], prefix: str) -> int:
    for k, v in tags.items():
        if k.upper() == prefix or k.upper().startswith(prefix + "-"):
            try:
                return int(v)
            except (TypeError, ValueError):
                pass
    return 0


def parse_path_identity(
    video_path: Path, format_tags: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    format_tags = format_tags or {}
    abs_path = Path(os.path.abspath(video_path))
    parts = abs_path.parts
    stem = abs_path.stem

    series_folder: Optional[str] = None
    for idx, part in enumerate(parts):
        if part.lower() == "shows" and idx + 1 < len(parts) - 1:
            series_folder = parts[idx + 1]
            break

    season: Optional[int] = None
    episode: Optional[int] = None
    episode_end: Optional[int] = None
    pre_stem = ""
    post_stem = ""

    m = SXXEXX_RE.match(stem)
    if not m:
        m = ALT_X_EP_RE.match(stem)
    if m:
        season = int(m.group("season"))
        episode = int(m.group("episode"))
        if "episode_end" in m.groupdict() and m.group("episode_end"):
            episode_end = int(m.group("episode_end"))
        pre_stem = (m.group("pre") or "").strip()
        post_stem = (m.group("post") or "").strip()

    if season is None:
        # Check parent folder like "Season 01"
        parent_name = abs_path.parent.name
        sm = re.match(r"^Season\s+(\d{1,2})$", parent_name, re.IGNORECASE)
        if sm:
            season = int(sm.group(1))

    if series_folder:
        series_name = _clean_series_display_name(series_folder)
        series_slug = slugify(series_folder)
        media_type = "episode"
    elif season is not None and episode is not None and pre_stem:
        series_name = _clean_series_display_name(pre_stem)
        series_slug = slugify(series_name)
        media_type = "episode"
    else:
        media_type = "movie"
        clean_stem = _clean_series_display_name(stem)
        series_name = clean_stem
        series_slug = f"movie-{slugify(clean_stem)}"

    # Determine title and synopsis
    tag_title = str(format_tags.get("title") or format_tags.get("TITLE") or "").strip()
    if GENERIC_TITLE_RE.match(tag_title):
        tag_title = ""

    file_title = post_stem.replace("_", " ").strip(" -._")
    if file_title.lower() == "clip":
        file_title = ""

    title = tag_title or file_title
    if media_type == "movie" and not title:
        title = series_name

    synopsis = str(
        format_tags.get("comment")
        or format_tags.get("COMMENT")
        or format_tags.get("description")
        or format_tags.get("synopsis")
        or ""
    ).strip()

    return {
        "media_type": media_type,
        "series_name": series_name,
        "series_slug": series_slug,
        "season": season,
        "episode": episode,
        "episode_end": episode_end,
        "title": title,
        "synopsis": synopsis,
    }


def select_best_subtitle_stream(
    sub_streams: List[SubtitleStreamInfo],
) -> Optional[SubtitleStreamInfo]:
    text_subs = [s for s in sub_streams if s.is_text]
    if not text_subs:
        return None

    def score(s: SubtitleStreamInfo) -> Tuple[int, int, int, int, int]:
        lang = s.language.lower()
        if lang in ENGLISH_LANG_CODES:
            lang_rank = 2
        elif lang in ("", "und"):
            lang_rank = 1
        else:
            lang_rank = 0

        not_forced = 0 if s.is_forced else 1
        # Avoid tiny forced/foreign-only tracks (< 25 cues) when full tracks exist
        has_substantial_cues = 1 if (s.num_frames_hint == 0 or s.num_frames_hint >= 25) else 0
        # Prefer CC/SDH slightly because speaker prefixes ("PICARD:") and sound cues help agents
        cc_bonus = 1 if ("cc" in s.title.lower() or "sdh" in s.title.lower() or s.is_hearing_impaired) else 0
        return (lang_rank, not_forced, has_substantial_cues, cc_bonus, s.num_frames_hint)

    english_or_und = [
        s for s in text_subs if s.language.lower() in ENGLISH_LANG_CODES or s.language.lower() in ("", "und")
    ]
    pool = english_or_und if english_or_und else text_subs
    return max(pool, key=score)


def probe_media(video_path: str | Path) -> MediaMetadata:
    abs_path = Path(os.path.abspath(video_path))
    if not abs_path.is_file():
        raise FileNotFoundError(f"Video file not found: {abs_path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-show_chapters",
        str(abs_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)

    fmt = info.get("format", {})
    fmt_tags = fmt.get("tags", {}) or {}
    streams = info.get("streams", []) or []
    raw_chapters = info.get("chapters", []) or []

    duration_sec = float(fmt.get("duration") or 0.0)

    # 1. Video stream (skip attached cover art)
    video_streams = [
        s
        for s in streams
        if s.get("codec_type") == "video"
        and int((s.get("disposition") or {}).get("attached_pic", 0)) == 0
    ]
    if not video_streams:
        raise ValueError(f"No video stream found in {abs_path}")
    v_stream = video_streams[0]
    coded_w = int(v_stream.get("width") or 640)
    coded_h = int(v_stream.get("height") or 480)
    disp_w, disp_h, sar = compute_display_dimensions(
        coded_w, coded_h, v_stream.get("sample_aspect_ratio")
    )
    fps = _parse_fps(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate"))
    if duration_sec <= 0 and v_stream.get("duration"):
        duration_sec = float(v_stream["duration"])

    # 2. Audio stream (prefer English, non-commentary, default)
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not audio_streams:
        raise ValueError(f"No audio stream found in {abs_path}")

    def audio_score(s: Dict[str, Any]) -> Tuple[int, int, int, int]:
        tags = s.get("tags") or {}
        disp = s.get("disposition") or {}
        lang = str(tags.get("language") or "und").lower()
        title = str(tags.get("title") or "").lower()
        lang_rank = 2 if lang in ENGLISH_LANG_CODES else (1 if lang == "und" else 0)
        not_commentary = 0 if (disp.get("comment", 0) or "commentary" in title) else 1
        is_default = int(disp.get("default", 0))
        return (lang_rank, not_commentary, is_default, -int(s.get("index", 0)))

    a_stream = max(audio_streams, key=audio_score)

    # 3. Subtitle streams
    sub_infos: List[SubtitleStreamInfo] = []
    for s in streams:
        if s.get("codec_type") != "subtitle":
            continue
        codec = str(s.get("codec_name") or "").lower()
        tags = s.get("tags") or {}
        disp = s.get("disposition") or {}
        lang = str(tags.get("language") or "und").lower()
        title = str(tags.get("title") or tags.get("handler_name") or "").strip()
        frames_hint = int(s.get("nb_frames") or 0) or _extract_tag_int(tags, "NUMBER_OF_FRAMES")
        sub_infos.append(
            SubtitleStreamInfo(
                stream_index=int(s["index"]),
                codec_name=codec,
                language=lang,
                title=title,
                is_text=codec in TEXT_SUBTITLE_CODECS,
                is_forced=bool(disp.get("forced", 0)) or "forced" in title.lower(),
                is_default=bool(disp.get("default", 0)),
                is_hearing_impaired=bool(disp.get("hearing_impaired", 0)),
                num_frames_hint=frames_hint,
            )
        )

    best_sub = select_best_subtitle_stream(sub_infos)

    # 4. Chapters
    chapters: List[ChapterInfo] = []
    for idx, ch in enumerate(raw_chapters):
        c_tags = ch.get("tags") or {}
        chapters.append(
            ChapterInfo(
                index=idx,
                start_sec=float(ch.get("start_time", 0.0)),
                end_sec=float(ch.get("end_time", 0.0)),
                title=str(c_tags.get("title") or ""),
            )
        )

    identity = parse_path_identity(abs_path, fmt_tags)

    return MediaMetadata(
        source_path=str(abs_path),
        media_type=identity["media_type"],
        series_name=identity["series_name"],
        series_slug=identity["series_slug"],
        season=identity["season"],
        episode=identity["episode"],
        episode_end=identity["episode_end"],
        title=identity["title"],
        synopsis=identity["synopsis"],
        duration_sec=duration_sec,
        video_stream_index=int(v_stream["index"]),
        video_codec=str(v_stream.get("codec_name") or ""),
        coded_width=coded_w,
        coded_height=coded_h,
        sar=sar,
        display_width=disp_w,
        display_height=disp_h,
        fps=fps,
        audio_stream_index=int(a_stream["index"]),
        audio_codec=str(a_stream.get("codec_name") or ""),
        selected_subtitle_stream=best_sub,
        subtitle_streams=sub_infos,
        chapters=chapters,
    )
