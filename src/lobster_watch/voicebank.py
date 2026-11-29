from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from lobster_watch.diarize import l2_normalize


SAME_VOICE_VARIANT_SIMILARITY = 0.72
MAX_RUNNING_WEIGHT = 10


@dataclass
class VoiceprintRecord:
    id: int
    series_slug: str
    series_name: str
    character_name: str
    embedding: np.ndarray
    sample_count: int
    confidence: float
    source_episode: str
    updated_at: str


@dataclass
class VoiceMatch:
    cluster_id: str
    character_name: str
    similarity: float
    voiceprint_id: int


class VoiceBank:
    """
    Persistent SQLite store for series-scoped character voiceprints.
    Uses rollback journaling (TRUNCATE) rather than WAL so locking works reliably
    even when stored on an NFS mount such as /vault.
    Supports multiple voice centroids per character name (e.g. Jadzia vs. Ezri Dax).
    """

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.execute("PRAGMA busy_timeout = 15000;")
        conn.execute("PRAGMA journal_mode = TRUNCATE;")
        conn.execute("PRAGMA synchronous = FULL;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS voiceprints (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        series_slug TEXT NOT NULL,
                        series_name TEXT NOT NULL,
                        character_name TEXT NOT NULL,
                        embedding BLOB NOT NULL,
                        embedding_dim INTEGER NOT NULL,
                        sample_count INTEGER NOT NULL DEFAULT 1,
                        confidence REAL NOT NULL DEFAULT 1.0,
                        source_episode TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_voiceprints_series ON voiceprints(series_slug)"
                )
        finally:
            conn.close()

    def list_voiceprints(self, series_slug: Optional[str] = None) -> List[VoiceprintRecord]:
        conn = self._connect()
        try:
            if series_slug:
                rows = conn.execute(
                    "SELECT * FROM voiceprints WHERE series_slug = ? ORDER BY character_name, id",
                    (series_slug,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM voiceprints ORDER BY series_slug, character_name, id"
                ).fetchall()

            records: List[VoiceprintRecord] = []
            for r in rows:
                emb = np.frombuffer(r["embedding"], dtype=np.float32).copy()
                normed = l2_normalize(emb)
                if normed is None:
                    continue
                records.append(
                    VoiceprintRecord(
                        id=int(r["id"]),
                        series_slug=str(r["series_slug"]),
                        series_name=str(r["series_name"]),
                        character_name=str(r["character_name"]),
                        embedding=normed,
                        sample_count=int(r["sample_count"]),
                        confidence=float(r["confidence"]),
                        source_episode=str(r["source_episode"]),
                        updated_at=str(r["updated_at"]),
                    )
                )
            return records
        finally:
            conn.close()

    def enroll(
        self,
        series_slug: str,
        series_name: str,
        character_name: str,
        embedding: np.ndarray,
        confidence: float = 1.0,
        source_episode: str = "",
    ) -> int:
        norm_new = l2_normalize(embedding)
        if norm_new is None:
            raise ValueError("Cannot enroll zero or invalid speaker embedding")

        char_clean = character_name.strip()
        if not char_clean:
            raise ValueError("character_name must be non-empty")

        now = datetime.now(timezone.utc).isoformat()
        dim = int(norm_new.shape[0])

        conn = self._connect()
        try:
            with conn:
                rows = conn.execute(
                    """
                    SELECT * FROM voiceprints
                    WHERE series_slug = ? AND LOWER(character_name) = LOWER(?) AND embedding_dim = ?
                    """,
                    (series_slug, char_clean, dim),
                ).fetchall()

                best_row: Optional[sqlite3.Row] = None
                best_sim = -1.0
                for r in rows:
                    existing = l2_normalize(np.frombuffer(r["embedding"], dtype=np.float32))
                    if existing is None:
                        continue
                    sim = float(np.dot(existing, norm_new))
                    if sim > best_sim:
                        best_sim = sim
                        best_row = r

                if best_row is not None and best_sim >= SAME_VOICE_VARIANT_SIMILARITY:
                    old_emb = l2_normalize(np.frombuffer(best_row["embedding"], dtype=np.float32))
                    assert old_emb is not None
                    old_count = int(best_row["sample_count"])
                    eff_weight = min(old_count, MAX_RUNNING_WEIGHT)
                    merged = l2_normalize(old_emb * eff_weight + norm_new)
                    assert merged is not None
                    new_count = old_count + 1
                    new_conf = round(max(float(best_row["confidence"]), confidence), 4)
                    conn.execute(
                        """
                        UPDATE voiceprints
                        SET embedding = ?, sample_count = ?, confidence = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (merged.tobytes(), new_count, new_conf, now, int(best_row["id"])),
                    )
                    return int(best_row["id"])

                cur = conn.execute(
                    """
                    INSERT INTO voiceprints (
                        series_slug, series_name, character_name, embedding, embedding_dim,
                        sample_count, confidence, source_episode, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
                    """,
                    (
                        series_slug,
                        series_name,
                        char_clean,
                        norm_new.tobytes(),
                        dim,
                        round(float(confidence), 4),
                        source_episode,
                        now,
                        now,
                    ),
                )
                return int(cur.lastrowid)
        finally:
            conn.close()

    def delete_voiceprint(self, voiceprint_id: int) -> bool:
        conn = self._connect()
        try:
            with conn:
                cur = conn.execute("DELETE FROM voiceprints WHERE id = ?", (voiceprint_id,))
                return cur.rowcount > 0
        finally:
            conn.close()

    def match_episode_clusters(
        self,
        series_slug: str,
        cluster_embeddings: Dict[str, np.ndarray],
        threshold: float = 0.68,
    ) -> Dict[str, VoiceMatch]:
        """
        Matches episode speaker embeddings against known character voiceprints in `series_slug`.
        Uses greedy highest-similarity matching first; allows a second cluster in the same
        episode to map to an already-claimed character only if it clears `threshold + 0.06`
        and beats any second-best character by >= 0.06 (handles diarization over-splitting).
        """
        records = self.list_voiceprints(series_slug)
        if not records or not cluster_embeddings:
            return {}

        # Compute per-(cluster, character) best similarity across character's variants
        cluster_char_scores: Dict[str, List[Tuple[float, str, int]]] = {}
        candidates: List[Tuple[float, str, str, int]] = []

        for cid, raw_emb in cluster_embeddings.items():
            emb = l2_normalize(raw_emb)
            if emb is None:
                continue
            by_char: Dict[str, Tuple[float, int]] = {}
            for rec in records:
                if rec.embedding.shape != emb.shape:
                    continue
                sim = float(np.dot(emb, rec.embedding))
                prev = by_char.get(rec.character_name)
                if prev is None or sim > prev[0]:
                    by_char[rec.character_name] = (sim, rec.id)
            ranked = sorted(
                [(sim, cname, vid) for cname, (sim, vid) in by_char.items()],
                key=lambda x: x[0],
                reverse=True,
            )
            cluster_char_scores[cid] = ranked
            for sim, cname, vid in ranked:
                if sim >= threshold:
                    candidates.append((sim, cid, cname, vid))

        candidates.sort(key=lambda x: x[0], reverse=True)
        matches: Dict[str, VoiceMatch] = {}
        claimed_characters: set[str] = set()

        for sim, cid, cname, vid in candidates:
            if cid in matches:
                continue
            char_key = cname.lower()
            if char_key not in claimed_characters:
                matches[cid] = VoiceMatch(
                    cluster_id=cid,
                    character_name=cname,
                    similarity=round(sim, 4),
                    voiceprint_id=vid,
                )
                claimed_characters.add(char_key)
            else:
                # Allow healing over-split clusters only when similarity is very strong and unambiguous
                ranked = cluster_char_scores.get(cid, [])
                runner_up_sim = ranked[1][0] if len(ranked) > 1 else 0.0
                if sim >= threshold + 0.06 and (sim - runner_up_sim) >= 0.06:
                    matches[cid] = VoiceMatch(
                        cluster_id=cid,
                        character_name=cname,
                        similarity=round(sim, 4),
                        voiceprint_id=vid,
                    )

        return matches
