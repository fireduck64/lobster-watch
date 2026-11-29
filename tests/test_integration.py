import json
import subprocess
from pathlib import Path

from PIL import Image
import pytest

from lobster_watch.config import PanelsConfig
from lobster_watch.metadata import probe_media
from lobster_watch.panels import extract_and_select_panels
from lobster_watch.render import build_package, rerender_package_from_speakers
from lobster_watch.speaker_id import SpeakerAssignment
from lobster_watch.subtitles import extract_audio_wav, obtain_subtitles


def _make_synthetic_mkv(dest_mkv: Path, tmp_dir: Path) -> Path:
    srt_path = tmp_dir / "synth.srt"
    srt_path.write_text(
        "1\n00:00:00,500 --> 00:00:02,500\nSISKO: Station log, stardate 46379.1.\n\n"
        "2\n00:00:03,000 --> 00:00:04,500\n[ console beeping ]\n\n"
        "3\n00:00:05,000 --> 00:00:07,500\nKIRA: Commander, a vessel is approaching.\n",
        encoding="utf-8",
    )
    # Create an 8-second synthetic video with a hard color scene cut at t=4s + audio + embedded SRT
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=s=640x480:d=4",
        "-f",
        "lavfi",
        "-i",
        "smptebars=s=640x480:d=4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=8",
        "-i",
        str(srt_path),
        "-filter_complex",
        "[0:v][1:v]concat=n=2:v=1:a=0[v]",
        "-map",
        "[v]",
        "-map",
        "2:a",
        "-map",
        "3:s",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-c:s",
        "srt",
        "-metadata:s:s:0",
        "language=eng",
        str(dest_mkv),
    ]
    subprocess.run(cmd, check=True)
    return dest_mkv


def test_synthetic_end_to_end_package_and_rerender(tmp_path: Path):
    mkv = _make_synthetic_mkv(
        tmp_path / "prime-Star Trek- Deep Space Nine_S01E99_Test.mkv", tmp_path
    )
    meta = probe_media(mkv)
    wav = extract_audio_wav(mkv, meta.audio_stream_index, tmp_path / "audio.wav")
    subs, sub_src = obtain_subtitles(meta, wav)
    assert sub_src == "embedded_text"

    # Simulate speaker cluster assignment on the two spoken lines
    dialogue_Subs = [s for s in subs if s.kind == "dialogue"]
    dialogue_Subs[0].cluster_id = "SPEAKER_00"
    dialogue_Subs[1].cluster_id = "SPEAKER_01"

    panels_cfg = PanelsConfig(target_seconds_per_page=16.0, page_width_px=1024)
    panels = extract_and_select_panels(meta, subs, panels_cfg, tmp_path / "panel_cache")
    assert len(panels) >= 2

    speaker_map = {
        "SPEAKER_00": SpeakerAssignment(
            cluster_id="SPEAKER_00",
            name="Benjamin Sisko",
            method="voicebank",
            confidence=0.91,
            line_count=1,
            spoken_duration_sec=2.0,
        ),
        "SPEAKER_01": SpeakerAssignment(
            cluster_id="SPEAKER_01",
            name="Unknown Bajoran",
            method="unmatched",
            confidence=0.0,
            line_count=1,
            spoken_duration_sec=2.5,
        ),
    }

    pkg_dir = tmp_path / "package"
    manifest = build_package(
        package_dir=pkg_dir,
        metadata=meta,
        subtitles=subs,
        subtitle_source=sub_src,
        speaker_map=speaker_map,
        panels=panels,
        panel_cache_dir=tmp_path / "panel_cache",
        panels_cfg=panels_cfg,
    )

    assert (pkg_dir / "manifest.json").is_file()
    assert (pkg_dir / "index.html").is_file()
    assert (pkg_dir / "speakers.json").is_file()
    assert manifest["total_pages"] >= 1

    page_img = pkg_dir / "pages" / "page_001.jpg"
    assert page_img.is_file()
    with Image.open(page_img) as im:
        assert im.width == 1024

    # Edit speakers.json and test instant zero-decode rerender
    speakers_data = json.loads((pkg_dir / "speakers.json").read_text(encoding="utf-8"))
    speakers_data["SPEAKER_01"]["name"] = "Kira Nerys"
    speakers_data["SPEAKER_01"]["method"] = "manual"
    (pkg_dir / "speakers.json").write_text(json.dumps(speakers_data), encoding="utf-8")

    updated = rerender_package_from_speakers(pkg_dir)
    md_content = (pkg_dir / "pages" / "page_001.md").read_text(encoding="utf-8")
    html_content = (pkg_dir / "index.html").read_text(encoding="utf-8")
    assert "Kira Nerys" in md_content
    assert "Kira Nerys" in html_content
    assert any(c["name"] == "Kira Nerys" for c in updated["cast"])


@pytest.mark.skipif(
    not Path("/vault/video/shows/MASH/Season 01/dvd-MASH_S01E01.mkv").is_file(),
    reason="Vault media not mounted",
)
def test_clipped_mash_dvd_rip_ingest_and_panels(tmp_path: Path):
    src = Path("/vault/video/shows/MASH/Season 01/dvd-MASH_S01E01.mkv")
    clip = tmp_path / "dvd-MASH_S01E01_clip.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-ss",
            "50",
            "-t",
            "90",
            "-i",
            str(src),
            "-map",
            "0:0",
            "-map",
            "0:1",
            "-map",
            "0:7",
            "-c",
            "copy",
            str(clip),
        ],
        check=True,
    )
    meta = probe_media(clip)
    assert meta.display_width == 640
    assert meta.display_height == 480

    wav = extract_audio_wav(clip, meta.audio_stream_index, tmp_path / "mash.wav")
    subs, sub_src = obtain_subtitles(meta, wav)
    assert sub_src == "embedded_text"
    assert len(subs) >= 5

    panels_cfg = PanelsConfig(target_seconds_per_page=36.0, page_width_px=1024)
    panels = extract_and_select_panels(meta, subs, panels_cfg, tmp_path / "mash_panels")
    assert len(panels) >= 4

    pkg_dir = tmp_path / "mash_pkg"
    manifest = build_package(
        package_dir=pkg_dir,
        metadata=meta,
        subtitles=subs,
        subtitle_source=sub_src,
        speaker_map={},
        panels=panels,
        panel_cache_dir=tmp_path / "mash_panels",
        panels_cfg=panels_cfg,
    )
    assert manifest["total_pages"] >= 1
    assert (pkg_dir / "index.html").is_file()


def test_processing_version_auto_upgrade_and_cli_status(tmp_path: Path, monkeypatch, capsys):
    import numpy as np
    from lobster_watch import PROCESSING_VERSION
    from lobster_watch.cli import main as cli_main
    from lobster_watch.config import AppConfig, PathsConfig
    from lobster_watch.diarize import DiarizationResult, SpeakerTurn, align_subtitles_to_diarization
    import lobster_watch.pipeline as pipeline_mod

    media_root = tmp_path / "media"
    shows_dir = media_root / "shows" / "Test Show" / "Season 01"
    shows_dir.mkdir(parents=True)
    mkv = _make_synthetic_mkv(shows_dir / "Test Show_S01E01_Pilot.mkv", tmp_path)

    out_root = tmp_path / "out"
    scratch_root = tmp_path / "scratch"
    cfg_toml = tmp_path / "config.toml"
    cfg_toml.write_text(
        f'[paths]\nmedia_root = "{media_root}"\noutput_root = "{out_root}"\nscratch_dir = "{scratch_root}"\n',
        encoding="utf-8",
    )

    cfg = AppConfig(
        paths=PathsConfig(media_root=media_root, output_root=out_root, scratch_dir=scratch_root)
    )

    run_count = {"calls": 0}

    def fake_run_diarization(wav_path, model_name, hf_token, device, min_clean_segment_sec, subtitles=None):
        run_count["calls"] += 1
        turns = [
            SpeakerTurn(0.2, 3.0, "SPEAKER_00"),
            SpeakerTurn(4.8, 7.8, "SPEAKER_01"),
        ]
        aligned = align_subtitles_to_diarization(subtitles or [], turns, turns) if subtitles is not None else None
        return DiarizationResult(
            turns=turns,
            exclusive_turns=turns,
            cluster_clean_speech_sec={"SPEAKER_00": 2.8, "SPEAKER_01": 3.0},
            embeddings={
                "SPEAKER_00": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                "SPEAKER_01": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            },
            aligned_subtitles=aligned,
            cue_reassignments=0,
        )

    monkeypatch.setattr(pipeline_mod, "run_diarization", fake_run_diarization)

    # 1. Build package at older version 1
    res_v1 = pipeline_mod.process_video(mkv, cfg, quiet=True, target_version=1)
    assert res_v1["status"] == "completed"
    assert res_v1["processing_version"] == 1
    assert run_count["calls"] == 1

    # 2. Same target_version=1 skips immediately
    res_skip_v1 = pipeline_mod.process_video(mkv, cfg, quiet=True, target_version=1)
    assert res_skip_v1["status"] == "already_processed"
    assert run_count["calls"] == 1

    # 3. CLI status detects v1 < PROCESSING_VERSION (v2) as "outdated"
    capsys.readouterr()
    rc = cli_main(["-c", str(cfg_toml), "status", "--json", str(mkv)])
    assert rc == 0
    status_outdated = json.loads(capsys.readouterr().out)
    assert status_outdated["state"] == "outdated"
    assert status_outdated["processing_version"] == 1
    assert status_outdated["current_processing_version"] == PROCESSING_VERSION

    # 4. Calling process at current PROCESSING_VERSION auto-upgrades v1 -> v2
    res_upgrade = pipeline_mod.process_video(mkv, cfg, quiet=True)
    assert res_upgrade["status"] == "upgraded"
    assert res_upgrade["previous_version"] == 1
    assert res_upgrade["processing_version"] == PROCESSING_VERSION
    assert run_count["calls"] == 2

    # 5. CLI status now reports "ready" at PROCESSING_VERSION
    capsys.readouterr()
    rc2 = cli_main(["-c", str(cfg_toml), "status", "--json", str(mkv)])
    assert rc2 == 0
    status_ready = json.loads(capsys.readouterr().out)
    assert status_ready["state"] == "ready"
    assert status_ready["processing_version"] == PROCESSING_VERSION

    # 6. Subsequent process call at current version skips
    res_skip_v2 = pipeline_mod.process_video(mkv, cfg, quiet=True)
    assert res_skip_v2["status"] == "already_processed"
    assert run_count["calls"] == 2

