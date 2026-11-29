from __future__ import annotations

import gc
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.io import wavfile

from lobster_watch.subtitles import SubtitleEntry


CONTINUATION_TAIL_RE = re.compile(r"[A-Za-z0-9,]$")


@dataclass
class SpeakerTurn:
    start_sec: float
    end_sec: float
    cluster_id: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SpeakerTurn":
        return cls(
            start_sec=float(data["start_sec"]),
            end_sec=float(data["end_sec"]),
            cluster_id=str(data["cluster_id"]),
        )


@dataclass
class DiarizationResult:
    turns: List[SpeakerTurn]
    exclusive_turns: List[SpeakerTurn]
    cluster_clean_speech_sec: Dict[str, float]
    embeddings: Dict[str, np.ndarray]  # cluster_id -> L2-normalized float32 vector
    aligned_subtitles: Optional[List[SubtitleEntry]] = None
    cue_reassignments: int = 0


def l2_normalize(vec: np.ndarray) -> Optional[np.ndarray]:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm < 1e-6:
        return None
    return (arr / norm).astype(np.float32)


def _load_wav_samples(wav_path: Path) -> Tuple[int, np.ndarray]:
    sr, data = wavfile.read(str(wav_path))
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        max_val = float(np.iinfo(data.dtype).max)
        samples = (data.astype(np.float32) / max_val).reshape(-1)
    else:
        samples = data.astype(np.float32).reshape(-1)
    return int(sr), samples


def group_continuation_utterances(entries: List[SubtitleEntry]) -> List[List[int]]:
    """
    Groups indices of consecutive 'dialogue' entries that clearly belong to a single
    continuous mid-clause sentence (e.g. cue 1 ends without terminal punctuation and
    cue 2 immediately continues within <= 0.25s with no new speaker hint or hyphen split).
    """
    groups: List[List[int]] = []
    for idx, entry in enumerate(entries):
        if entry.kind != "dialogue":
            continue
        if groups:
            prev_idx = groups[-1][-1]
            prev = entries[prev_idx]
            if (
                prev_idx == idx - 1
                and (entry.start_sec - prev.end_sec) <= 0.25
                and not entry.split_from_dual_cue
                and not prev.split_from_dual_cue
                and not entry.speaker_hint
                and bool(CONTINUATION_TAIL_RE.search(prev.text.strip()))
            ):
                groups[-1].append(idx)
                continue
        groups.append([idx])
    return groups


def apply_cue_embedding_refinement(
    aligned_entries: List[SubtitleEntry],
    span_groups: List[List[int]],
    span_embeddings: Dict[int, np.ndarray],
    cluster_embeddings: Dict[str, np.ndarray],
    raw_turns: List[SpeakerTurn],
    nearby_window_sec: float = 60.0,
) -> int:
    """
    Uses direct per-cue/per-sentence voice embeddings to fix short speaker turns (1-4s)
    that pyannote's coarse sliding window + VBx HMM smoothed into the surrounding speaker.
    Returns the number of dialogue entries whose cluster_id changed.
    """
    if not cluster_embeddings:
        return 0

    reassigned = 0

    for g_idx, indices in enumerate(span_groups):
        if not indices:
            continue

        # 1. Unify multi-cue sentence continuations by duration-weighted vote first
        if len(indices) > 1:
            dur_votes: Dict[str, float] = {}
            for e_i in indices:
                cid = aligned_entries[e_i].cluster_id
                if cid:
                    dur_votes[cid] = dur_votes.get(cid, 0.0) + max(
                        0.1, aligned_entries[e_i].end_sec - aligned_entries[e_i].start_sec
                    )
            if dur_votes:
                unified_cid = max(dur_votes.items(), key=lambda kv: kv[1])[0]
                for e_i in indices:
                    if aligned_entries[e_i].cluster_id != unified_cid:
                        aligned_entries[e_i].cluster_id = unified_cid
                        reassigned += 1

        vec = span_embeddings.get(g_idx)
        if vec is None:
            continue

        span_start = aligned_entries[indices[0]].start_sec
        span_end = aligned_entries[indices[-1]].end_sec
        cur_cid = aligned_entries[indices[0]].cluster_id

        sims: Dict[str, float] = {
            cid: float(np.dot(vec, c_emb)) for cid, c_emb in cluster_embeddings.items()
        }
        cur_sim = sims.get(cur_cid, -1.0) if cur_cid else -1.0

        nearby_clusters = {
            t.cluster_id
            for t in raw_turns
            if t.end_sec >= (span_start - nearby_window_sec)
            and t.start_sec <= (span_end + nearby_window_sec)
        }
        for other in aligned_entries:
            if (
                other.kind == "dialogue"
                and other.cluster_id
                and other.end_sec >= (span_start - nearby_window_sec)
                and other.start_sec <= (span_end + nearby_window_sec)
            ):
                nearby_clusters.add(other.cluster_id)

        best_cid = cur_cid
        best_sim = cur_sim

        for cid, sim in sims.items():
            if cid == cur_cid:
                continue
            if cur_cid is None or cur_cid not in cluster_embeddings:
                if sim >= 0.42 and sim > best_sim:
                    best_cid = cid
                    best_sim = sim
            elif cid in nearby_clusters:
                if sim >= 0.40 and (sim - cur_sim) >= 0.14 and sim > best_sim:
                    best_cid = cid
                    best_sim = sim
            else:
                if sim >= 0.55 and (sim - cur_sim) >= 0.22 and sim > best_sim:
                    best_cid = cid
                    best_sim = sim

        if best_cid is not None and best_cid != cur_cid:
            for e_i in indices:
                aligned_entries[e_i].cluster_id = best_cid
                reassigned += 1

    return reassigned


def run_diarization(
    wav_path: Path,
    model_name: str = "pyannote/speaker-diarization-community-1",
    hf_token: str = "",
    device: str = "cuda",
    min_clean_segment_sec: float = 1.5,
    subtitles: Optional[List[SubtitleEntry]] = None,
) -> DiarizationResult:
    import torch
    from pyannote.audio import Pipeline

    token_arg: str | bool = hf_token if hf_token else True
    try:
        pipeline = Pipeline.from_pretrained(model_name, token=token_arg)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load diarization model '{model_name}'. "
            "Ensure 'hf_token' is set in config.toml (or HF_TOKEN env var) and you have accepted "
            f"model terms at https://huggingface.co/{model_name}. Original error: {exc}"
        ) from exc

    if pipeline is None:
        raise RuntimeError(
            f"Pipeline.from_pretrained('{model_name}') returned None. "
            "Verify your HuggingFace token and model license acceptance."
        )

    actual_device = torch.device(
        "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    )
    pipeline.to(actual_device)

    # Keep batch sizes modest (~1.2 GB VRAM) so Ollama/Thunk can coexist on 12 GB GPUs
    if hasattr(pipeline, "segmentation_batch_size"):
        pipeline.segmentation_batch_size = 16
    if hasattr(pipeline, "embedding_batch_size"):
        pipeline.embedding_batch_size = 16

    turns: List[SpeakerTurn] = []
    exclusive_turns: List[SpeakerTurn] = []
    embeddings: Dict[str, np.ndarray] = {}
    aligned_subs: Optional[List[SubtitleEntry]] = None
    reassigned_count = 0

    try:
        sr, samples = _load_wav_samples(wav_path)
        waveform = torch.from_numpy(samples).unsqueeze(0)
        output = pipeline({"waveform": waveform, "sample_rate": sr})

        if hasattr(output, "speaker_diarization"):
            raw_ann = output.speaker_diarization
            excl_ann = getattr(output, "exclusive_speaker_diarization", raw_ann)
            raw_embs = getattr(output, "speaker_embeddings", None)
        else:
            raw_ann = output
            excl_ann = output
            raw_embs = None

        for seg, _, label in raw_ann.itertracks(yield_label=True):
            turns.append(
                SpeakerTurn(
                    start_sec=round(float(seg.start), 3),
                    end_sec=round(float(seg.end), 3),
                    cluster_id=str(label),
                )
            )

        for seg, _, label in excl_ann.itertracks(yield_label=True):
            exclusive_turns.append(
                SpeakerTurn(
                    start_sec=round(float(seg.start), 3),
                    end_sec=round(float(seg.end), 3),
                    cluster_id=str(label),
                )
            )

        labels = [str(lbl) for lbl in raw_ann.labels()]
        if raw_embs is not None and len(labels) == raw_embs.shape[0]:
            for idx, lbl in enumerate(labels):
                normed = l2_normalize(raw_embs[idx])
                if normed is not None:
                    embeddings[lbl] = normed

        # Cue-level direct speaker embedding refinement using subtitle utterance boundaries
        if subtitles is not None:
            aligned_subs = align_subtitles_to_diarization(subtitles, exclusive_turns, turns)
            emb_model = getattr(pipeline, "_embedding", None)
            if emb_model is not None and embeddings:
                span_groups = group_continuation_utterances(aligned_subs)
                span_embs: Dict[int, np.ndarray] = {}
                emb_dev = getattr(emb_model, "device", actual_device)
                pad_sec = 0.08
                min_samples = int(0.95 * sr)
                max_samples = int(12.0 * sr)

                with torch.inference_mode():
                    for g_idx, indices in enumerate(span_groups):
                        s_sec = max(0.0, aligned_subs[indices[0]].start_sec - pad_sec)
                        e_sec = aligned_subs[indices[-1]].end_sec + pad_sec
                        s_i = max(0, int(round(s_sec * sr)))
                        e_i = min(len(samples), int(round(e_sec * sr)))
                        if e_i - s_i < min_samples:
                            continue
                        if e_i - s_i > max_samples:
                            e_i = s_i + max_samples
                        chunk = (
                            torch.from_numpy(samples[s_i:e_i])
                            .unsqueeze(0)
                            .unsqueeze(0)
                            .to(emb_dev)
                        )
                        raw_vec = emb_model(chunk)[0]
                        norm_vec = l2_normalize(raw_vec)
                        if norm_vec is not None:
                            span_embs[g_idx] = norm_vec

                reassigned_count = apply_cue_embedding_refinement(
                    aligned_entries=aligned_subs,
                    span_groups=span_groups,
                    span_embeddings=span_embs,
                    cluster_embeddings=embeddings,
                    raw_turns=turns,
                )
    finally:
        del pipeline
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    clean_sec: Dict[str, float] = {}
    for t in exclusive_turns:
        if t.duration >= min_clean_segment_sec:
            clean_sec[t.cluster_id] = round(clean_sec.get(t.cluster_id, 0.0) + t.duration, 3)

    return DiarizationResult(
        turns=turns,
        exclusive_turns=exclusive_turns,
        cluster_clean_speech_sec=clean_sec,
        embeddings=embeddings,
        aligned_subtitles=aligned_subs,
        cue_reassignments=reassigned_count,
    )


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _best_speaker_for_window(
    start_sec: float,
    end_sec: float,
    primary_turns: List[SpeakerTurn],
    fallback_turns: List[SpeakerTurn],
) -> Optional[str]:
    for pool in (primary_turns, fallback_turns):
        if not pool:
            continue
        scores: Dict[str, float] = {}
        for t in pool:
            if t.end_sec < start_sec:
                continue
            if t.start_sec > end_sec:
                break
            ov = _overlap(start_sec, end_sec, t.start_sec, t.end_sec)
            if ov > 0:
                scores[t.cluster_id] = scores.get(t.cluster_id, 0.0) + ov
        if scores:
            return max(scores.items(), key=lambda kv: kv[1])[0]

    # Try padded window (+/- 0.35s) for brief interjections or slightly shifted SRT cues
    pad = 0.35
    p_start, p_end = max(0.0, start_sec - pad), end_sec + pad
    for pool in (primary_turns, fallback_turns):
        scores = {}
        for t in pool:
            if t.end_sec < p_start:
                continue
            if t.start_sec > p_end:
                break
            ov = _overlap(p_start, p_end, t.start_sec, t.end_sec)
            if ov > 0:
                scores[t.cluster_id] = scores.get(t.cluster_id, 0.0) + ov
        if scores:
            return max(scores.items(), key=lambda kv: kv[1])[0]

    # Nearest turn within 0.75s
    mid = 0.5 * (start_sec + end_sec)
    best_dist = 0.75
    best_cluster: Optional[str] = None
    for t in primary_turns or fallback_turns:
        if t.start_sec <= mid <= t.end_sec:
            return t.cluster_id
        dist = min(abs(mid - t.start_sec), abs(mid - t.end_sec))
        if dist < best_dist:
            best_dist = dist
            best_cluster = t.cluster_id
    return best_cluster


def align_subtitles_to_diarization(
    entries: List[SubtitleEntry],
    exclusive_turns: List[SpeakerTurn],
    raw_turns: Optional[List[SpeakerTurn]] = None,
) -> List[SubtitleEntry]:
    excl_sorted = sorted(exclusive_turns, key=lambda t: (t.start_sec, t.end_sec))
    raw_sorted = sorted(raw_turns or exclusive_turns, key=lambda t: (t.start_sec, t.end_sec))

    aligned: List[SubtitleEntry] = [SubtitleEntry(**e.to_dict()) for e in entries]

    i = 0
    n = len(aligned)
    while i < n:
        entry = aligned[i]
        if entry.kind != "dialogue":
            entry.cluster_id = None
            i += 1
            continue

        # Handle consecutive split_from_dual_cue pair if a clear 2-speaker transition exists
        if (
            entry.split_from_dual_cue
            and i + 1 < n
            and aligned[i + 1].split_from_dual_cue
            and aligned[i + 1].kind == "dialogue"
            and abs(aligned[i + 1].start_sec - entry.end_sec) < 0.05
        ):
            win_start = entry.start_sec - 0.25
            win_end = aligned[i + 1].end_sec + 0.25
            overlapping_turns = [
                t
                for t in excl_sorted
                if _overlap(win_start, win_end, t.start_sec, t.end_sec) > 0.1
            ]
            distinct_seq: List[SpeakerTurn] = []
            for t in overlapping_turns:
                if not distinct_seq or distinct_seq[-1].cluster_id != t.cluster_id:
                    distinct_seq.append(t)
            if len(distinct_seq) >= 2:
                entry.cluster_id = distinct_seq[0].cluster_id
                aligned[i + 1].cluster_id = distinct_seq[1].cluster_id
                # Snap boundary to turn switch if sensible
                boundary = distinct_seq[1].start_sec
                if entry.start_sec + 0.15 < boundary < aligned[i + 1].end_sec - 0.15:
                    entry.end_sec = round(boundary, 3)
                    aligned[i + 1].start_sec = round(boundary, 3)
                i += 2
                continue

        entry.cluster_id = _best_speaker_for_window(
            entry.start_sec, entry.end_sec, excl_sorted, raw_sorted
        )
        i += 1

    return aligned


def find_clean_utterances_for_cluster(
    cluster_id: str,
    aligned_entries: List[SubtitleEntry],
    raw_turns: List[SpeakerTurn],
    min_duration_sec: float = 1.2,
) -> List[SubtitleEntry]:
    """
    Returns spoken SubtitleEntry items assigned to `cluster_id` where no OTHER speaker
    overlaps in `raw_turns` and duration >= min_duration_sec.
    """
    clean: List[SubtitleEntry] = []
    for e in aligned_entries:
        if e.kind != "dialogue" or e.cluster_id != cluster_id:
            continue
        dur = e.end_sec - e.start_sec
        if dur < min_duration_sec:
            continue
        other_overlap = sum(
            _overlap(e.start_sec, e.end_sec, t.start_sec, t.end_sec)
            for t in raw_turns
            if t.cluster_id != cluster_id
        )
        if other_overlap <= 0.15 * dur:
            clean.append(e)
    return clean
