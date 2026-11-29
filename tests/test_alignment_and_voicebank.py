import numpy as np

from lobster_watch.diarize import (
    SpeakerTurn,
    align_subtitles_to_diarization,
    apply_cue_embedding_refinement,
    group_continuation_utterances,
)
from lobster_watch.subtitles import SubtitleEntry
from lobster_watch.voicebank import VoiceBank


def test_align_subtitles_including_dual_cue_snap():
    entries = [
        SubtitleEntry(index=0, start_sec=1.0, end_sec=3.0, kind="cue", text="[alarm blaring]"),
        SubtitleEntry(index=1, start_sec=4.0, end_sec=6.5, kind="dialogue", text="Report, Major."),
        SubtitleEntry(
            index=2,
            start_sec=10.0,
            end_sec=11.5,
            kind="dialogue",
            text="Shields failing!",
            split_from_dual_cue=True,
        ),
        SubtitleEntry(
            index=3,
            start_sec=11.5,
            end_sec=13.0,
            kind="dialogue",
            text="Reroute auxiliary power!",
            split_from_dual_cue=True,
        ),
    ]
    turns = [
        SpeakerTurn(start_sec=3.9, end_sec=6.6, cluster_id="SPEAKER_00"),
        SpeakerTurn(start_sec=10.0, end_sec=11.1, cluster_id="SPEAKER_01"),
        SpeakerTurn(start_sec=11.1, end_sec=13.2, cluster_id="SPEAKER_00"),
    ]
    aligned = align_subtitles_to_diarization(entries, turns)
    assert aligned[0].cluster_id is None
    assert aligned[1].cluster_id == "SPEAKER_00"
    assert aligned[2].cluster_id == "SPEAKER_01"
    assert aligned[3].cluster_id == "SPEAKER_00"
    assert aligned[2].end_sec == 11.1
    assert aligned[3].start_sec == 11.1


def test_voicebank_enroll_match_and_multi_variant_dax(tmp_path):
    vb = VoiceBank(tmp_path / "voicebank.db")

    sisko_vec = np.zeros(16, dtype=np.float32)
    sisko_vec[0] = 1.0

    jadzia_vec = np.zeros(16, dtype=np.float32)
    jadzia_vec[1] = 1.0

    ezri_vec = np.zeros(16, dtype=np.float32)
    ezri_vec[2] = 1.0

    id_sisko = vb.enroll("ds9", "Star Trek: Deep Space Nine", "Benjamin Sisko", sisko_vec, 0.95, "S01E01")
    # Second similar sample merges into same centroid and increments sample_count
    sisko_vec_ep2 = sisko_vec.copy()
    sisko_vec_ep2[3] = 0.15
    id_sisko_2 = vb.enroll("ds9", "Star Trek: Deep Space Nine", "Benjamin Sisko", sisko_vec_ep2, 0.92, "S01E02")
    assert id_sisko_2 == id_sisko

    # Enroll two completely distinct voices under "Dax" (Jadzia vs. Ezri)
    id_dax_1 = vb.enroll("ds9", "Star Trek: Deep Space Nine", "Dax", jadzia_vec, 0.90, "S01E02")
    id_dax_2 = vb.enroll("ds9", "Star Trek: Deep Space Nine", "Dax", ezri_vec, 0.90, "S07E01")
    assert id_dax_1 != id_dax_2

    records = vb.list_voiceprints("ds9")
    assert len(records) == 3

    # Episode with Sisko + Ezri Dax matches both accurately
    ep_clusters = {
        "SPEAKER_00": sisko_vec,
        "SPEAKER_01": ezri_vec,
    }
    matches = vb.match_episode_clusters("ds9", ep_clusters, threshold=0.68)
    assert matches["SPEAKER_00"].character_name == "Benjamin Sisko"
    assert matches["SPEAKER_01"].character_name == "Dax"
    assert matches["SPEAKER_01"].voiceprint_id == id_dax_2


def test_cue_embedding_refinement_fixes_smoothed_short_reply():
    # Garak speaks a 2-cue sentence, Julian inserts a 2.5s reply smoothed over by HMM, Garak continues
    entries = [
        SubtitleEntry(
            index=0,
            start_sec=77.14,
            end_sec=79.48,
            kind="dialogue",
            text="Doctor, you're not intimating",
            cluster_id="GARAK",
        ),
        SubtitleEntry(
            index=1,
            start_sec=79.48,
            end_sec=82.00,
            kind="dialogue",
            text="that I'm some sort of spy, are you?",
            cluster_id="GARAK",
        ),
        SubtitleEntry(
            index=2,
            start_sec=82.00,
            end_sec=84.83,
            kind="dialogue",
            text="I wouldn't know, sir.",
            cluster_id="GARAK",  # Mis-attributed by HMM smoothing
        ),
        SubtitleEntry(
            index=3,
            start_sec=84.83,
            end_sec=87.17,
            kind="dialogue",
            text="Ah. An open mind--",
            cluster_id="GARAK",
        ),
    ]

    groups = group_continuation_utterances(entries)
    # Cues 0 and 1 chain together ("intimating" -> "that I'm..."), cue 2 and 3 stay separate
    assert groups == [[0, 1], [2], [3]]

    garak_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    julian_vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    cluster_embs = {"GARAK": garak_vec, "JULIAN": julian_vec}

    # Span 1 (cue 2) audio matches JULIAN strongly despite HMM assigning GARAK
    span_embs = {
        0: np.array([0.95, 0.05, 0.0, 0.0], dtype=np.float32),
        1: np.array([0.15, 0.85, 0.0, 0.0], dtype=np.float32),
        2: np.array([0.90, 0.10, 0.0, 0.0], dtype=np.float32),
    }
    for k in span_embs:
        span_embs[k] /= np.linalg.norm(span_embs[k])

    raw_turns = [
        SpeakerTurn(65.0, 73.0, "JULIAN"),
        SpeakerTurn(73.5, 89.0, "GARAK"),
    ]

    flipped = apply_cue_embedding_refinement(
        entries, groups, span_embs, cluster_embs, raw_turns
    )
    assert flipped == 1
    assert entries[0].cluster_id == "GARAK"
    assert entries[1].cluster_id == "GARAK"
    assert entries[2].cluster_id == "JULIAN"
    assert entries[3].cluster_id == "GARAK"

