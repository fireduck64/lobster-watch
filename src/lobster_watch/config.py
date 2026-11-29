from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class PathsConfig:
    media_root: Path = Path("/vault/video")
    output_root: Path = Path("/vault/video/lobster-watch")
    scratch_dir: Path = Path("/var/tmp/lobster-watch")


@dataclass
class CredentialsConfig:
    gemini_api_key: str = ""
    hf_token: str = ""


@dataclass
class ModelsConfig:
    gemini_model: str = "gemini-flash-latest"
    gemini_google_search: bool = False
    diarization_model: str = "pyannote/speaker-diarization-community-1"
    whisper_model: str = "medium.en"
    whisper_compute_type: str = "int8_float16"
    device: str = "cuda"


@dataclass
class SpeakerIdConfig:
    voicebank_match_threshold: float = 0.75
    voicebank_enroll_confidence: float = 0.80
    min_lines_for_gemini: int = 3
    min_clean_segment_sec: float = 1.5


@dataclass
class PanelsConfig:
    target_seconds_per_page: float = 42.0
    scene_dedup_hash_distance: int = 11
    max_visual_gap_sec: float = 12.0
    page_width_px: int = 1024
    jpeg_quality: int = 85


@dataclass
class AppConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    credentials: CredentialsConfig = field(default_factory=CredentialsConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    speaker_id: SpeakerIdConfig = field(default_factory=SpeakerIdConfig)
    panels: PanelsConfig = field(default_factory=PanelsConfig)
    config_path: Optional[Path] = None

    @property
    def voicebank_path(self) -> Path:
        return self.paths.output_root / "voicebank.db"

    @property
    def packages_root(self) -> Path:
        return self.paths.output_root / "packages"

    @property
    def locks_dir(self) -> Path:
        return self.paths.scratch_dir / "locks"

    @property
    def scratch_jobs_dir(self) -> Path:
        return self.paths.scratch_dir / "scratch"


def load_config(config_path: Optional[str | Path] = None) -> AppConfig:
    resolved_path: Optional[Path] = None
    if config_path:
        resolved_path = Path(config_path).expanduser().resolve()
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Config file not found: {resolved_path}")
    elif os.environ.get("LOBSTER_WATCH_CONFIG"):
        resolved_path = Path(os.environ["LOBSTER_WATCH_CONFIG"]).expanduser().resolve()
        if not resolved_path.is_file():
            raise FileNotFoundError(
                f"Config file from LOBSTER_WATCH_CONFIG not found: {resolved_path}"
            )
    else:
        default_candidate = PROJECT_ROOT / "config.toml"
        if default_candidate.is_file():
            resolved_path = default_candidate

    raw: Dict[str, Any] = {}
    if resolved_path is not None:
        with open(resolved_path, "rb") as f:
            raw = tomllib.load(f)

    p_raw = raw.get("paths", {})
    c_raw = raw.get("credentials", {})
    m_raw = raw.get("models", {})
    s_raw = raw.get("speaker_id", {})
    pan_raw = raw.get("panels", {})

    paths = PathsConfig(
        media_root=Path(p_raw.get("media_root", "/vault/video")).expanduser(),
        output_root=Path(p_raw.get("output_root", "/vault/video/lobster-watch")).expanduser(),
        scratch_dir=Path(p_raw.get("scratch_dir", "/var/tmp/lobster-watch")).expanduser(),
    )

    gemini_key = (
        os.environ.get("GEMINI_API_KEY")
        or c_raw.get("gemini_api_key")
        or ""
    ).strip()
    hf_tok = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or c_raw.get("hf_token")
        or ""
    ).strip()

    credentials = CredentialsConfig(
        gemini_api_key=gemini_key,
        hf_token=hf_tok,
    )

    models = ModelsConfig(
        gemini_model=str(m_raw.get("gemini_model", "gemini-flash-latest")),
        gemini_google_search=bool(m_raw.get("gemini_google_search", False)),
        diarization_model=str(
            m_raw.get("diarization_model", "pyannote/speaker-diarization-community-1")
        ),
        whisper_model=str(m_raw.get("whisper_model", "medium.en")),
        whisper_compute_type=str(m_raw.get("whisper_compute_type", "int8_float16")),
        device=str(m_raw.get("device", "cuda")),
    )

    speaker_id = SpeakerIdConfig(
        voicebank_match_threshold=float(s_raw.get("voicebank_match_threshold", 0.75)),
        voicebank_enroll_confidence=float(s_raw.get("voicebank_enroll_confidence", 0.80)),
        min_lines_for_gemini=int(s_raw.get("min_lines_for_gemini", 3)),
        min_clean_segment_sec=float(s_raw.get("min_clean_segment_sec", 1.5)),
    )

    panels = PanelsConfig(
        target_seconds_per_page=float(pan_raw.get("target_seconds_per_page", 42.0)),
        scene_dedup_hash_distance=int(pan_raw.get("scene_dedup_hash_distance", 11)),
        max_visual_gap_sec=float(pan_raw.get("max_visual_gap_sec", 12.0)),
        page_width_px=int(pan_raw.get("page_width_px", 1024)),
        jpeg_quality=int(pan_raw.get("jpeg_quality", 85)),
    )

    return AppConfig(
        paths=paths,
        credentials=credentials,
        models=models,
        speaker_id=speaker_id,
        panels=panels,
        config_path=resolved_path,
    )
