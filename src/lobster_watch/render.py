from __future__ import annotations

import html
import io
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from lobster_watch import PROCESSING_VERSION, get_manifest_processing_version
from lobster_watch.config import PanelsConfig
from lobster_watch.metadata import ChapterInfo, MediaMetadata
from lobster_watch.panels import SelectedPanel
from lobster_watch.speaker_id import SpeakerAssignment
from lobster_watch.subtitles import SubtitleEntry
from lobster_watch.utils import (
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    format_timestamp,
)


SPEAKER_PALETTE = [
    "#60a5fa",  # blue
    "#f472b6",  # pink
    "#34d399",  # emerald
    "#fbbf24",  # amber
    "#a78bfa",  # violet
    "#fb7185",  # rose
    "#2dd4bf",  # teal
    "#f97316",  # orange
    "#38bdf8",  # sky
    "#a3e635",  # lime
]


def _load_badge_font(size: int = 16) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _chapter_for_timestamp(ts: float, chapters: List[ChapterInfo]) -> Optional[ChapterInfo]:
    for ch in chapters:
        if ch.start_sec <= ts < ch.end_sec:
            return ch
    return None


def group_panels_into_pages(
    panels: List[SelectedPanel],
    chapters: List[ChapterInfo],
    max_per_page: int = 4,
) -> List[List[SelectedPanel]]:
    if not panels:
        return []

    pages: List[List[SelectedPanel]] = []
    current: List[SelectedPanel] = []
    current_chap_idx: Optional[int] = None

    for p in panels:
        ch = _chapter_for_timestamp(p.timestamp_sec, chapters)
        ch_idx = ch.index if ch else None

        # Break early on chapter transitions if current page already has >= 2 panels
        if (
            current
            and len(current) >= 2
            and ch_idx is not None
            and current_chap_idx is not None
            and ch_idx != current_chap_idx
        ):
            pages.append(current)
            current = []

        current.append(p)
        current_chap_idx = ch_idx

        if len(current) >= max_per_page:
            pages.append(current)
            current = []

    if current:
        pages.append(current)

    return pages


def compute_page_time_windows(
    page_groups: List[List[SelectedPanel]],
    subtitles: List[SubtitleEntry],
    total_duration_sec: float,
) -> List[Tuple[float, float]]:
    n_pages = len(page_groups)
    if n_pages == 0:
        return []
    if n_pages == 1:
        return [(0.0, round(max(1.0, total_duration_sec), 3))]

    boundaries: List[float] = [0.0]
    for k in range(n_pages - 1):
        last_panel_k = page_groups[k][-1]
        first_panel_next = page_groups[k + 1][0]
        raw_cut = first_panel_next.shot_start_sec
        if not (last_panel_k.timestamp_sec < raw_cut <= first_panel_next.timestamp_sec + 0.05):
            raw_cut = 0.5 * (last_panel_k.timestamp_sec + first_panel_next.timestamp_sec)

        # Snap cut slightly if a subtitle cue straddles raw_cut
        snapped = raw_cut
        for e in subtitles:
            if e.start_sec < raw_cut < e.end_sec:
                # Assign cue to whichever side contains more of its duration
                mid_e = 0.5 * (e.start_sec + e.end_sec)
                snapped = e.start_sec if mid_e >= raw_cut else e.end_sec
                break
        snapped = max(boundaries[-1] + 0.05, snapped)
        boundaries.append(round(snapped, 3))

    boundaries.append(round(max(boundaries[-1] + 0.1, total_duration_sec), 3))
    return [(boundaries[i], boundaries[i + 1]) for i in range(n_pages)]


def compose_page_grid_jpeg(
    page_panels: List[SelectedPanel],
    panel_cache_dir: Path,
    metadata: MediaMetadata,
    panels_cfg: PanelsConfig,
    always_hours: bool = False,
) -> bytes:
    page_w = panels_cfg.page_width_px
    gutter = 4
    cell_w = (page_w - gutter * 3) // 2
    aspect = metadata.display_height / float(max(1, metadata.display_width))
    cell_h = max(160, int(round(cell_w * aspect)))

    rows = 1 if len(page_panels) <= 2 else 2
    canvas_h = cell_h * rows + gutter * (rows + 1)
    canvas = Image.new("RGB", (page_w, canvas_h), (14, 16, 22))
    draw = ImageDraw.Draw(canvas)
    font = _load_badge_font(size=max(14, cell_w // 28))

    for idx, panel in enumerate(page_panels[:4]):
        r, c = divmod(idx, 2)
        x0 = gutter + c * (cell_w + gutter)
        y0 = gutter + r * (cell_h + gutter)

        img_path = panel_cache_dir / panel.image_rel_path
        with Image.open(img_path) as p_img:
            resized = p_img.convert("RGB").resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        canvas.paste(resized, (x0, y0))

        badge_text = f"[{idx + 1}] {format_timestamp(panel.timestamp_sec, always_hours=always_hours)}"
        bbox = draw.textbbox((0, 0), badge_text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        bx, by = x0 + 10, y0 + 10
        draw.rounded_rectangle(
            [bx - 6, by - 4, bx + tw + 8, by + th + 6],
            radius=5,
            fill=(10, 12, 18),
            outline=(245, 200, 90),
            width=1,
        )
        draw.text((bx + 1, by), badge_text, fill=(255, 244, 196), font=font)

    out = io.BytesIO()
    canvas.save(out, format="JPEG", quality=panels_cfg.jpeg_quality, optimize=True)
    return out.getvalue()


def _resolve_speaker_label(
    entry: SubtitleEntry, speaker_map: Dict[str, SpeakerAssignment]
) -> str:
    if entry.cluster_id and entry.cluster_id in speaker_map:
        assign = speaker_map[entry.cluster_id]
        # For unmatched catch-all clusters, prefer a per-line CC speaker tag when present
        if assign.method == "unmatched" and entry.speaker_hint:
            return entry.speaker_hint
        return assign.name
    if entry.speaker_hint:
        return entry.speaker_hint
    if entry.cluster_id:
        return entry.cluster_id
    return "Speaker"


def _build_page_events(
    page_panels: List[SelectedPanel],
    page_entries: List[SubtitleEntry],
    speaker_map: Dict[str, SpeakerAssignment],
    always_hours: bool,
) -> List[Dict[str, Any]]:
    combined: List[Tuple[float, int, Dict[str, Any]]] = []

    for p_idx, p in enumerate(page_panels, start=1):
        ts_str = format_timestamp(p.timestamp_sec, always_hours=always_hours)
        combined.append(
            (
                p.timestamp_sec,
                0,  # Panel marker appears right before dialogue at the exact same timestamp
                {
                    "type": "panel",
                    "panel_index": p_idx,
                    "timestamp_sec": p.timestamp_sec,
                    "timestamp": ts_str,
                    "label": f"[Panel {p_idx} — {ts_str}]",
                },
            )
        )

    for e in page_entries:
        ts_str = format_timestamp(e.start_sec, always_hours=always_hours)
        if e.kind == "cue":
            combined.append(
                (
                    e.start_sec,
                    1,
                    {
                        "type": "cue",
                        "timestamp_sec": e.start_sec,
                        "end_sec": e.end_sec,
                        "timestamp": ts_str,
                        "text": e.text,
                    },
                )
            )
        else:
            spk = _resolve_speaker_label(e, speaker_map)
            combined.append(
                (
                    e.start_sec,
                    2,
                    {
                        "type": "dialogue",
                        "timestamp_sec": e.start_sec,
                        "end_sec": e.end_sec,
                        "timestamp": ts_str,
                        "cluster_id": e.cluster_id,
                        "speaker_hint": e.speaker_hint,
                        "speaker": spk,
                        "text": e.text,
                    },
                )
            )

    combined.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in combined]


def format_page_markdown(
    media_label: str,
    page_data: Dict[str, Any],
    total_pages: int,
) -> str:
    p_num = page_data["page_number"]
    t_range = f"{page_data['start_timestamp']} – {page_data['end_timestamp']}"
    chap = page_data.get("chapter_title") or ""
    header = f"# {media_label} — Page {p_num}/{total_pages} ({t_range})"
    if chap:
        header += f" · {chap}"

    lines = [
        header,
        f"Image: `{page_data['image_path']}`",
        "",
    ]

    has_spoken_or_cue = False
    for ev in page_data["events"]:
        if ev["type"] == "panel":
            lines.append(f"### {ev['label']}")
        elif ev["type"] == "cue":
            has_spoken_or_cue = True
            lines.append(f"*[{ev['timestamp']}] {ev['text']}*")
        elif ev["type"] == "dialogue":
            has_spoken_or_cue = True
            lines.append(f"**{ev['speaker']}** [{ev['timestamp']}]: {ev['text']}")

    if not has_spoken_or_cue:
        lines.append("*(Visual sequence — no spoken dialogue)*")

    return "\n".join(lines) + "\n"


def render_html_viewer(manifest: Dict[str, Any]) -> str:
    title = html.escape(manifest["display_label"])
    series = html.escape(manifest.get("series_name") or "")
    synopsis = html.escape(manifest.get("synopsis") or "")
    duration_str = format_timestamp(
        float(manifest.get("duration_sec", 0.0)),
        always_hours=float(manifest.get("duration_sec", 0.0)) >= 3600,
    )
    sub_src = html.escape(manifest.get("subtitle_source", "embedded_text"))
    proc_ver = get_manifest_processing_version(manifest)
    pages = manifest.get("pages", [])
    cast = manifest.get("cast", [])

    # Assign stable color per speaker name
    speaker_colors: Dict[str, str] = {}
    for idx, c in enumerate(cast):
        speaker_colors[c["name"]] = SPEAKER_PALETTE[idx % len(SPEAKER_PALETTE)]

    cast_rows_html: List[str] = []
    for c in cast:
        name = c["name"]
        color = speaker_colors.get(name, "#94a3b8")
        method = c.get("method", "unmatched")
        conf = int(round(float(c.get("confidence", 0.0)) * 100))
        badge_cls = f"badge-{html.escape(method)}"
        reason = html.escape(c.get("reasoning") or "")
        cast_rows_html.append(
            f'<div class="cast-chip" title="{reason}">'
            f'<span class="dot" style="background:{color}"></span>'
            f'<strong>{html.escape(name)}</strong> '
            f'<span class="meta">({c.get("line_count", 0)} lines)</span> '
            f'<span class="badge {badge_cls}">{html.escape(method)}{f" {conf}%" if conf > 0 else ""}</span>'
            f"</div>"
        )

    pages_html: List[str] = []
    total_pages = len(pages)
    for p in pages:
        p_num = p["page_number"]
        chap = f' · <span class="chap">{html.escape(p["chapter_title"])}</span>' if p.get("chapter_title") else ""
        ev_lines: List[str] = []
        spoken_count = 0
        for ev in p.get("events", []):
            if ev["type"] == "panel":
                ev_lines.append(
                    f'<div class="ev-panel">{html.escape(ev["label"])}</div>'
                )
            elif ev["type"] == "cue":
                spoken_count += 1
                ev_lines.append(
                    f'<div class="ev-cue"><span class="ts">{html.escape(ev["timestamp"])}</span> '
                    f'{html.escape(ev["text"])}</div>'
                )
            elif ev["type"] == "dialogue":
                spoken_count += 1
                spk = ev["speaker"]
                color = speaker_colors.get(spk, "#e2e8f0")
                ev_lines.append(
                    f'<div class="ev-dlg">'
                    f'<span class="ts">{html.escape(ev["timestamp"])}</span> '
                    f'<span class="spk" style="color:{color}">{html.escape(spk)}:</span> '
                    f'<span class="txt">{html.escape(ev["text"])}</span>'
                    f"</div>"
                )
        if spoken_count == 0:
            ev_lines.append('<div class="ev-cue"><em>(Silent visual sequence)</em></div>')

        pages_html.append(
            f'<section class="page-card" id="page-{p_num}">'
            f'<div class="page-hdr">'
            f'<span class="page-num">Page {p_num} / {total_pages}</span>'
            f'<span class="page-time">{html.escape(p["start_timestamp"])} – {html.escape(p["end_timestamp"])}{chap}</span>'
            f"</div>"
            f'<div class="page-body">'
            f'<div class="panel-col">'
            f'<a href="{html.escape(p["image_path"])}" target="_blank">'
            f'<img loading="lazy" src="{html.escape(p["image_path"])}" alt="Page {p_num} panels" />'
            f"</a>"
            f"</div>"
            f'<div class="script-col">{"".join(ev_lines)}</div>'
            f"</div>"
            f"</section>"
        )

    synopsis_block = f'<p class="synopsis">{synopsis}</p>' if synopsis else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title} — Lobster Watch</title>
<style>
  :root {{
    --bg: #0b0d13;
    --card: #131722;
    --border: #232a3b;
    --text: #e5e9f0;
    --muted: #8b95a7;
    --accent: #f5c85a;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 0;
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  header {{
    max-width: 1380px;
    margin: 0 auto;
    padding: 28px 24px 18px;
    border-bottom: 1px solid var(--border);
  }}
  h1 {{ margin: 0 0 6px; font-size: 1.7rem; color: #fff; }}
  .sub-hdr {{ color: var(--muted); font-size: 0.92rem; margin-bottom: 12px; }}
  .synopsis {{ color: #cbd5e1; max-width: 900px; margin: 8px 0 14px; font-size: 0.95rem; }}
  .cast-bar {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }}
  .cast-chip {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 4px 11px;
    font-size: 0.83rem;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }}
  .dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
  .meta {{ color: var(--muted); }}
  .badge {{
    font-size: 0.72rem;
    padding: 1px 6px;
    border-radius: 4px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }}
  .badge-voicebank {{ background: #064e3b; color: #6ee7b7; }}
  .badge-gemini {{ background: #1e3a8a; color: #93c5fd; }}
  .badge-cc_hint {{ background: #4c1d95; color: #ddd6fe; }}
  .badge-unmatched {{ background: #334155; color: #cbd5e1; }}
  .badge-manual {{ background: #78350f; color: #fde68a; }}
  main {{ max-width: 1380px; margin: 0 auto; padding: 20px 24px 60px; }}
  .page-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    margin-bottom: 24px;
    overflow: hidden;
  }}
  .page-hdr {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 10px 18px;
    background: #181d2b;
    border-bottom: 1px solid var(--border);
    font-size: 0.9rem;
  }}
  .page-num {{ font-weight: 700; color: var(--accent); }}
  .page-time {{ color: var(--muted); font-family: ui-monospace, monospace; }}
  .chap {{ color: #cbd5e1; font-family: sans-serif; }}
  .page-body {{
    display: grid;
    grid-template-columns: minmax(340px, 56%) 1fr;
    gap: 0;
  }}
  @media (max-width: 960px) {{
    .page-body {{ grid-template-columns: 1fr; }}
  }}
  .panel-col {{ padding: 14px; background: #0d1018; display: flex; align-items: flex-start; justify-content: center; }}
  .panel-col img {{ width: 100%; height: auto; border-radius: 6px; display: block; }}
  .script-col {{
    padding: 14px 18px;
    border-left: 1px solid var(--border);
    max-height: 680px;
    overflow-y: auto;
  }}
  .ev-panel {{
    margin: 10px 0 6px;
    padding: 3px 8px;
    display: inline-block;
    background: #1e2436;
    border-left: 3px solid var(--accent);
    color: var(--accent);
    font-size: 0.78rem;
    font-family: ui-monospace, monospace;
    border-radius: 3px;
  }}
  .ev-panel:first-child {{ margin-top: 0; }}
  .ev-dlg {{ margin: 5px 0; font-size: 0.93rem; }}
  .ev-cue {{ margin: 5px 0; font-size: 0.85rem; color: var(--muted); font-style: italic; }}
  .ts {{ color: #64748b; font-family: ui-monospace, monospace; font-size: 0.78rem; margin-right: 4px; }}
  .spk {{ font-weight: 650; }}
</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <div class="sub-hdr">
    Series/Collection: <strong>{series}</strong> · Duration: <strong>{duration_str}</strong> ·
    Pages: <strong>{total_pages}</strong> · Subtitles: <strong>{sub_src}</strong> ·
    Pipeline: <strong>v{proc_ver}</strong>
  </div>
  {synopsis_block}
  <div class="cast-bar">
    {"".join(cast_rows_html)}
  </div>
</header>
<main>
  {"".join(pages_html)}
</main>
</body>
</html>
"""


def build_package(
    package_dir: Path,
    metadata: MediaMetadata,
    subtitles: List[SubtitleEntry],
    subtitle_source: str,
    speaker_map: Dict[str, SpeakerAssignment],
    panels: List[SelectedPanel],
    panel_cache_dir: Path,
    panels_cfg: PanelsConfig,
    processing_version: int = PROCESSING_VERSION,
) -> Dict[str, Any]:
    package_dir.mkdir(parents=True, exist_ok=True)
    pages_dir = package_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    always_hours = metadata.duration_sec >= 3600.0
    page_groups = group_panels_into_pages(panels, metadata.chapters, max_per_page=4)
    windows = compute_page_time_windows(page_groups, subtitles, metadata.duration_sec)

    # Partition every subtitle entry into exactly one page by midpoint timestamp
    entries_by_page: List[List[SubtitleEntry]] = [[] for _ in range(len(page_groups))]
    for e in subtitles:
        mid = 0.5 * (e.start_sec + e.end_sec)
        placed = False
        for p_idx, (w_start, w_end) in enumerate(windows):
            if w_start <= mid < w_end or p_idx == len(windows) - 1:
                entries_by_page[p_idx].append(e)
                placed = True
                break
        if not placed and entries_by_page:
            entries_by_page[-1].append(e)

    # Save speakers.json first (editable by human operator)
    speakers_payload = {
        cid: assign.to_dict()
        for cid, assign in sorted(
            speaker_map.items(), key=lambda kv: kv[1].line_count, reverse=True
        )
    }
    atomic_write_json(package_dir / "speakers.json", speakers_payload)

    pages_manifest: List[Dict[str, Any]] = []
    total_pages = len(page_groups)

    for idx, (p_panels, (w_start, w_end), p_entries) in enumerate(
        zip(page_groups, windows, entries_by_page), start=1
    ):
        img_rel = f"pages/page_{idx:03d}.jpg"
        md_rel = f"pages/page_{idx:03d}.md"

        grid_jpeg = compose_page_grid_jpeg(
            page_panels=p_panels,
            panel_cache_dir=panel_cache_dir,
            metadata=metadata,
            panels_cfg=panels_cfg,
            always_hours=always_hours,
        )
        atomic_write_bytes(package_dir / img_rel, grid_jpeg)

        ch = _chapter_for_timestamp(p_panels[0].timestamp_sec, metadata.chapters)
        events = _build_page_events(p_panels, p_entries, speaker_map, always_hours)

        page_obj: Dict[str, Any] = {
            "page_number": idx,
            "start_sec": w_start,
            "end_sec": w_end,
            "start_timestamp": format_timestamp(w_start, always_hours=always_hours),
            "end_timestamp": format_timestamp(w_end, always_hours=always_hours),
            "chapter_title": ch.title if ch else "",
            "image_path": img_rel,
            "markdown_path": md_rel,
            "panels": [
                {
                    "panel_index": k,
                    "timestamp_sec": p.timestamp_sec,
                    "timestamp": format_timestamp(p.timestamp_sec, always_hours=always_hours),
                    "label": f"[{k}] {format_timestamp(p.timestamp_sec, always_hours=always_hours)}",
                    "is_silent_beat": p.is_silent_beat,
                }
                for k, p in enumerate(p_panels, start=1)
            ],
            "events": events,
        }
        md_text = format_page_markdown(metadata.display_label, page_obj, total_pages)
        atomic_write_text(package_dir / md_rel, md_text)
        pages_manifest.append(page_obj)

    cast_summary = [
        assign.to_dict()
        for assign in sorted(
            speaker_map.values(),
            key=lambda a: (a.line_count, a.spoken_duration_sec),
            reverse=True,
        )
    ]

    manifest: Dict[str, Any] = {
        "version": 1,
        "processing_version": int(processing_version),
        "processed_at": datetime.now(timezone.utc).isoformat(),
        "source_path": metadata.source_path,
        "media_type": metadata.media_type,
        "display_label": metadata.display_label,
        "series_name": metadata.series_name,
        "series_slug": metadata.series_slug,
        "season": metadata.season,
        "episode": metadata.episode,
        "episode_end": metadata.episode_end,
        "title": metadata.title,
        "synopsis": metadata.synopsis,
        "duration_sec": metadata.duration_sec,
        "display_width": metadata.display_width,
        "display_height": metadata.display_height,
        "subtitle_source": subtitle_source,
        "total_pages": total_pages,
        "total_panels": len(panels),
        "cast": cast_summary,
        "pages": pages_manifest,
    }

    html_doc = render_html_viewer(manifest)
    atomic_write_text(package_dir / "index.html", html_doc)

    # Write manifest.json LAST so its presence atomically seals package completion
    atomic_write_json(package_dir / "manifest.json", manifest)
    return manifest


def rerender_package_from_speakers(package_dir: Path) -> Dict[str, Any]:
    """
    Zero-decode instant re-render: reads `speakers.json` and `manifest.json` in `package_dir`,
    updates all dialogue speaker names across `pages/page_NNN.md`, `index.html`, and `manifest.json`
    atomically without touching the source video or panel JPEGs.
    """
    manifest_path = package_dir / "manifest.json"
    speakers_path = package_dir / "speakers.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest.json not found in {package_dir}")
    if not speakers_path.is_file():
        raise FileNotFoundError(f"speakers.json not found in {package_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    speakers_raw = json.loads(speakers_path.read_text(encoding="utf-8"))

    # Support either full SpeakerAssignment dicts or simple {"SPEAKER_00": "Name"} overrides
    speaker_names: Dict[str, str] = {}
    speaker_objs: Dict[str, Dict[str, Any]] = {}
    for cid, val in speakers_raw.items():
        if isinstance(val, str):
            speaker_names[cid] = val
            speaker_objs[cid] = {
                "cluster_id": cid,
                "name": val,
                "method": "manual",
                "confidence": 1.0,
                "line_count": 0,
                "spoken_duration_sec": 0.0,
                "reasoning": "Manual override in speakers.json",
            }
        elif isinstance(val, dict):
            speaker_names[cid] = str(val.get("name") or cid)
            speaker_objs[cid] = dict(val)

    total_pages = len(manifest.get("pages", []))
    media_label = manifest.get("display_label", package_dir.name)
    recounted_lines: Dict[str, int] = {}

    for page_obj in manifest.get("pages", []):
        for ev in page_obj.get("events", []):
            if ev.get("type") == "dialogue":
                cid = ev.get("cluster_id")
                if cid and cid in speaker_names:
                    if speaker_objs[cid].get("method") == "unmatched" and ev.get("speaker_hint"):
                        ev["speaker"] = ev["speaker_hint"]
                    else:
                        ev["speaker"] = speaker_names[cid]
                    recounted_lines[cid] = recounted_lines.get(cid, 0) + 1
        md_text = format_page_markdown(media_label, page_obj, total_pages)
        atomic_write_text(package_dir / page_obj["markdown_path"], md_text)

    for cid, obj in speaker_objs.items():
        if cid in recounted_lines:
            obj["line_count"] = recounted_lines[cid]

    manifest["processing_version"] = get_manifest_processing_version(manifest)
    manifest["cast"] = sorted(
        speaker_objs.values(),
        key=lambda a: (int(a.get("line_count", 0)), float(a.get("spoken_duration_sec", 0.0))),
        reverse=True,
    )

    html_doc = render_html_viewer(manifest)
    atomic_write_text(package_dir / "index.html", html_doc)
    atomic_write_json(manifest_path, manifest)
    return manifest
