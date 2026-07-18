"""SQLite-backed storage for generated bifurcation images and metadata.

Rafael's requirement: images need to live in a database so we can go back
later and ask "which kinds of bifurcations is the network bad at?" This
gives every generated sample a row (with its coefficients, image path, and
heuristic type label), and every evaluation run a linked table of
predictions/errors, so that question is one SQL query:

    SELECT bifurcation_type, AVG(mae), COUNT(*)
    FROM eval_results e JOIN samples s ON e.sample_id = s.id
    WHERE run_name = ?
    GROUP BY bifurcation_type
    ORDER BY AVG(mae) DESC;

(BifurcationDB.error_by_type() below does exactly this.)

Images themselves stay as PNG files on disk (re-decoding a BLOB column for
every training batch is slower and makes the DB file huge); the DB stores
the path plus everything you'd want to query or aggregate on.
"""

from __future__ import annotations

import json
import os
import sqlite3
from typing import List, Tuple

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    split TEXT NOT NULL,
    image_path TEXT NOT NULL,
    N INTEGER NOT NULL,
    M INTEGER NOT NULL,
    coeffs_json TEXT NOT NULL,
    variance REAL,
    bifurcation_type TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS eval_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id INTEGER NOT NULL REFERENCES samples(id),
    run_name TEXT NOT NULL,
    predicted_coeffs_json TEXT NOT NULL,
    mae REAL NOT NULL,
    mse REAL NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_samples_split ON samples(split);
CREATE INDEX IF NOT EXISTS idx_eval_run ON eval_results(run_name);
"""


class BifurcationDB:
    """Small SQLite layer for storing generated samples and evaluation results."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def add_sample(self, split: str, image_path: str, coeffs: np.ndarray, variance: float, bifurcation_type: str) -> int:
        """Store one generated sample and its metadata for later training/evaluation."""
        cur = self.conn.execute(
            "INSERT INTO samples (split, image_path, N, M, coeffs_json, variance, bifurcation_type) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                split,
                image_path,
                coeffs.shape[0] - 1,
                coeffs.shape[1] - 1,
                json.dumps(coeffs.tolist()),
                float(variance),
                bifurcation_type,
            ),
        )
        self.conn.commit()
        return cur.lastrowid

    def add_eval_result(self, sample_id: int, run_name: str, predicted_coeffs, mae: float, mse: float) -> None:
        """Save one model prediction and its error against the ground-truth coefficients."""
        self.conn.execute(
            "INSERT INTO eval_results (sample_id, run_name, predicted_coeffs_json, mae, mse) VALUES (?, ?, ?, ?, ?)",
            (sample_id, run_name, json.dumps(np.asarray(predicted_coeffs).tolist()), float(mae), float(mse)),
        )
        self.conn.commit()

    def fetch_split(self, split: str) -> Tuple[List[int], List[str], np.ndarray, List[str]]:
        """Load all samples belonging to one split such as train or validation."""
        cur = self.conn.execute(
            "SELECT id, image_path, coeffs_json, bifurcation_type FROM samples WHERE split = ? ORDER BY id",
            (split,),
        )
        rows = cur.fetchall()
        ids = [r[0] for r in rows]
        paths = [r[1] for r in rows]
        labels = (
            np.array([json.loads(r[2]) for r in rows], dtype=np.float32).reshape(len(rows), -1)
            if rows
            else np.zeros((0, 0), dtype=np.float32)
        )
        types = [r[3] for r in rows]
        return ids, paths, labels, types

    def error_by_type(self, run_name: str):
        """Aggregate MAE by bifurcation type so weak classes are easy to inspect."""
        cur = self.conn.execute(
            """
            SELECT s.bifurcation_type, AVG(e.mae) AS mean_mae, COUNT(*) AS n
            FROM eval_results e JOIN samples s ON e.sample_id = s.id
            WHERE e.run_name = ?
            GROUP BY s.bifurcation_type
            ORDER BY mean_mae DESC
            """,
            (run_name,),
        )
        return cur.fetchall()

    def worst_samples(self, run_name: str, limit: int = 20):
        """Return the highest-error individual samples for manual inspection."""
        cur = self.conn.execute(
            """
            SELECT s.image_path, s.bifurcation_type, s.coeffs_json, e.predicted_coeffs_json, e.mae
            FROM eval_results e JOIN samples s ON e.sample_id = s.id
            WHERE e.run_name = ?
            ORDER BY e.mae DESC
            LIMIT ?
            """,
            (run_name, limit),
        )
        return cur.fetchall()

    def close(self) -> None:
        self.conn.close()
