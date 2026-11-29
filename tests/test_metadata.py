from pathlib import Path
import pytest

from lobster_watch.metadata import (
    SubtitleStreamInfo,
    compute_display_dimensions,
    parse_path_identity,
    probe_media,
    select_best_subtitle_stream,
)


def test_parse_path_identity_ds9():
    p = Path(
        "/vault/video/shows/Star Trek- Deep Space Nine/Season 01/"
        "prime-Star Trek- Deep Space Nine_S01E02_Past Prologue.mp4"
    )
    info = parse_path_identity(p, {"title": "Past Prologue", "comment": "Tahna Los arrives."})
    assert info["media_type"] == "episode"
    assert info["series_name"] == "Star Trek: Deep Space Nine"
    assert info["series_slug"] == "star-trek-deep-space-nine"
    assert info["season"] == 1
    assert info["episode"] == 2
    assert info["title"] == "Past Prologue"
    assert info["synopsis"] == "Tahna Los arrives."


def test_parse_path_identity_mash_and_external_clip():
    p = Path("/vault/video/shows/MASH/Season 01/dvd-MASH_S01E01.mkv")
    info = parse_path_identity(p, {})
    assert info["media_type"] == "episode"
    assert info["series_name"] == "MASH"
    assert info["series_slug"] == "mash"
    assert info["season"] == 1
    assert info["episode"] == 1

    clip = Path("/var/tmp/lobster-watch/fixtures/dvd-MASH_S01E01_clip.mkv")
    clip_info = parse_path_identity(clip, {})
    assert clip_info["media_type"] == "episode"
    assert clip_info["series_name"] == "MASH"
    assert clip_info["series_slug"] == "mash"
    assert clip_info["season"] == 1
    assert clip_info["episode"] == 1


def test_compute_display_dimensions_sar():
    # DVD NTSC 4:3 (720x480 with SAR 8:9 -> 640x480)
    w, h, sar = compute_display_dimensions(720, 480, "8:9")
    assert (w, h, sar) == (640, 480, "8:9")

    # Anamorphic widescreen DVD (720x480 with SAR 32:27 -> 854x480)
    w2, h2, sar2 = compute_display_dimensions(720, 480, "32:27")
    assert (w2, h2, sar2) == (854, 480, "32:27")

    # Square pixels
    w3, h3, sar3 = compute_display_dimensions(640, 480, "1:1")
    assert (w3, h3, sar3) == (640, 480, "1:1")


def test_select_best_subtitle_stream_prefers_text_over_dvdsub():
    streams = [
        SubtitleStreamInfo(
            stream_index=4,
            codec_name="dvd_subtitle",
            language="eng",
            title="",
            is_text=False,
            is_forced=False,
            is_default=True,
            is_hearing_impaired=False,
            num_frames_hint=412,
        ),
        SubtitleStreamInfo(
            stream_index=6,
            codec_name="subrip",
            language="eng",
            title="Forced",
            is_text=True,
            is_forced=True,
            is_default=False,
            is_hearing_impaired=False,
            num_frames_hint=9,
        ),
        SubtitleStreamInfo(
            stream_index=7,
            codec_name="subrip",
            language="eng",
            title="",
            is_text=True,
            is_forced=False,
            is_default=False,
            is_hearing_impaired=False,
            num_frames_hint=405,
        ),
    ]
    best = select_best_subtitle_stream(streams)
    assert best is not None
    assert best.stream_index == 7


@pytest.mark.skipif(
    not Path("/vault/video/shows/MASH/Season 01/dvd-MASH_S01E01.mkv").is_file(),
    reason="Vault media not mounted",
)
def test_live_probe_mash_and_ds9():
    mash = probe_media("/vault/video/shows/MASH/Season 01/dvd-MASH_S01E01.mkv")
    assert mash.display_width == 640
    assert mash.display_height == 480
    assert mash.selected_subtitle_stream is not None
    assert mash.selected_subtitle_stream.codec_name == "subrip"
    assert len(mash.chapters) >= 5

    ds9_path = Path(
        "/vault/video/shows/Star Trek- Deep Space Nine/Season 01/"
        "prime-Star Trek- Deep Space Nine_S01E02_Past Prologue.mp4"
    )
    if ds9_path.is_file():
        ds9 = probe_media(ds9_path)
        assert ds9.series_slug == "star-trek-deep-space-nine"
        assert ds9.season == 1
        assert ds9.episode == 2
        assert ds9.selected_subtitle_stream is not None
        assert ds9.selected_subtitle_stream.is_text
