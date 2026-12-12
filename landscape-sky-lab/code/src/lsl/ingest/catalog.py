"""SQLite library catalog storing metadata, cached previews, technical QA, sequences, and CSV reporting."""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from lsl.hardware import CancelToken
from lsl.ingest.analysis import analyze_image, detect_persistent_dust
from lsl.ingest.sequences import compute_visual_signature, detect_sequences
from lsl.raw_io import ALL_IMAGE_EXTENSIONS, decode_linear, extract_preview, read_metadata


class LibraryCatalog:
    """SQLite-backed photo library catalog."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.preview_dir = self.db_path.parent / f"{self.db_path.stem}_previews"
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS assets (
                    asset_id TEXT PRIMARY KEY,
                    path TEXT UNIQUE NOT NULL,
                    file_name TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    extension TEXT NOT NULL,
                    is_raw INTEGER NOT NULL,
                    make TEXT,
                    model TEXT,
                    lens_model TEXT,
                    focal_length_mm REAL,
                    aperture_f REAL,
                    exposure_time_s REAL,
                    iso INTEGER,
                    ev_100 REAL,
                    captured_at TEXT,
                    tz_offset TEXT,
                    captured_epoch_utc REAL,
                    width INTEGER,
                    height INTEGER,
                    rating INTEGER NOT NULL DEFAULT 0,
                    color_label TEXT NOT NULL DEFAULT '',
                    flag TEXT NOT NULL DEFAULT 'none',
                    preview_path TEXT,
                    metadata_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS analyses (
                    asset_id TEXT PRIMARY KEY REFERENCES assets(asset_id) ON DELETE CASCADE,
                    sharpness_peak_tile REAL,
                    sharpness_median_tile REAL,
                    shallow_dof_ratio REAL,
                    sharpest_tile_x REAL,
                    sharpest_tile_y REAL,
                    shake_score REAL,
                    blur_direction_deg REAL,
                    raw_clip_hi_pct REAL,
                    raw_clip_lo_pct REAL,
                    clipping_source TEXT,
                    noise_sigma REAL,
                    horizon_deg REAL,
                    horizon_conf REAL,
                    mean_luma REAL,
                    dynamic_range_stops REAL,
                    dust_candidates_json TEXT NOT NULL,
                    signature_blob BLOB,
                    analyzed_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sequences (
                    sequence_id TEXT PRIMARY KEY,
                    sequence_type TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    reason TEXT NOT NULL,
                    best_asset_id TEXT,
                    user_overridden INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS sequence_members (
                    sequence_id TEXT NOT NULL REFERENCES sequences(sequence_id) ON DELETE CASCADE,
                    asset_id TEXT NOT NULL REFERENCES assets(asset_id) ON DELETE CASCADE,
                    order_index INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    score REAL NOT NULL,
                    reason_codes_json TEXT NOT NULL,
                    PRIMARY KEY (sequence_id, asset_id)
                );
                CREATE TABLE IF NOT EXISTS dust_reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    report_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS embeddings (
                    asset_id TEXT PRIMARY KEY REFERENCES assets(asset_id) ON DELETE CASCADE,
                    backend TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL
                );
                """
            )

    @staticmethod
    def _asset_id_for_path(p: Path) -> str:
        return hashlib.sha1(str(p.resolve()).encode("utf-8")).hexdigest()[:16]

    def ingest_directory(
        self,
        folder: Path,
        *,
        recursive: bool = True,
        progress_cb: Callable[[float, str], None] | None = None,
        cancel_token: CancelToken | None = None,
    ) -> dict[str, Any]:
        """Scan folder, extract metadata & previews, run technical QA, detect dust & sequences."""
        root = Path(folder)
        if not root.is_dir():
            raise FileNotFoundError(f"Catalog scan directory not found: {root}")
        it = root.rglob("*") if recursive else root.glob("*")
        files = sorted(f for f in it if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in ALL_IMAGE_EXTENSIONS)

        ingested = 0
        errors: list[dict[str, str]] = []
        n = max(1, len(files))

        for idx, fp in enumerate(files):
            if cancel_token:
                cancel_token.raise_if_cancelled()
            try:
                meta = read_metadata(fp)
                aid = self._asset_id_for_path(fp)
                prev_path = self.preview_dir / f"{aid}.jpg"

                try:
                    decoded = decode_linear(fp, half_size=True)
                    ana = analyze_image(decoded)
                    if not prev_path.exists():
                        prev_img, _ = extract_preview(fp, max_dim=1400)
                        prev_img.save(prev_path, format="JPEG", quality=88)
                    else:
                        from PIL import Image
                        prev_img = Image.open(prev_path).convert("RGB")
                except Exception as dec_exc:
                    # Fallback when proprietary RAW (e.g. ILCE-7RM6 ARW) is unsupported by LibRaw:
                    # extract embedded preview for visual catalog & mark analysis cleanly!
                    prev_img, _ = extract_preview(fp, max_dim=1400)
                    prev_img.save(prev_path, format="JPEG", quality=88)
                    from lsl.raw_io import DecodedFrame
                    from lsl.color import srgb_eotf
                    arr = srgb_eotf(np.asarray(prev_img, dtype=np.float32) / 255.0)
                    meta.warnings.append(f"Preview-based analysis only ({dec_exc})")
                    ana = analyze_image(DecodedFrame(linear_rgb=arr, metadata=meta, is_scene_referred=False))

                sig = compute_visual_signature(np.asarray(prev_img.convert("RGB")))
                now = time.time()
                with self._connect() as conn:
                    conn.execute(
                        """
                        INSERT INTO assets(
                            asset_id, path, file_name, file_size, extension, is_raw, make, model, lens_model,
                            focal_length_mm, aperture_f, exposure_time_s, iso, ev_100, captured_at, tz_offset,
                            captured_epoch_utc, width, height, preview_path, metadata_json, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(asset_id) DO UPDATE SET
                            file_size=excluded.file_size, metadata_json=excluded.metadata_json,
                            preview_path=excluded.preview_path, updated_at=excluded.updated_at
                        """,
                        (
                            aid, str(fp.resolve()), meta.file_name, meta.file_size, meta.extension,
                            1 if meta.is_raw else 0, meta.make, meta.model, meta.lens_model,
                            meta.focal_length_mm, meta.aperture_f, meta.exposure_time_s, meta.iso, meta.ev_100,
                            meta.captured_at, meta.tz_offset, meta.captured_epoch_utc,
                            meta.width, meta.height, str(prev_path), json.dumps(meta.to_dict()), now,
                        ),
                    )
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO analyses(
                            asset_id, sharpness_peak_tile, sharpness_median_tile, shallow_dof_ratio,
                            sharpest_tile_x, sharpest_tile_y, shake_score, blur_direction_deg,
                            raw_clip_hi_pct, raw_clip_lo_pct, clipping_source, noise_sigma,
                            horizon_deg, horizon_conf, mean_luma, dynamic_range_stops,
                            dust_candidates_json, signature_blob, analyzed_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            aid, ana.sharpness_peak_tile, ana.sharpness_median_tile, ana.shallow_dof_ratio,
                            ana.sharpest_tile_xy[0], ana.sharpest_tile_xy[1], ana.shake_score, ana.blur_direction_deg,
                            ana.raw_clip_hi_pct, ana.raw_clip_lo_pct, ana.clipping_source, ana.noise_sigma,
                            ana.horizon_deg, ana.horizon_conf, ana.mean_luma, ana.dynamic_range_stops,
                            json.dumps(ana.dust_candidates), sig.astype(np.float32).tobytes(), now,
                        ),
                    )
                ingested += 1
            except Exception as exc:
                errors.append({"file": str(fp), "error": f"{type(exc).__name__}: {exc}"})

            if progress_cb:
                progress_cb((idx + 1) / n * 85.0, f"Analyzed {fp.name}")

        seq_res = self.recompute_sequences_and_dust()
        if progress_cb:
            progress_cb(100.0, f"Cataloged {ingested} images into {seq_res['sequence_count']} sequences")
        return {
            "ingested": ingested,
            "errors": errors,
            "sequence_count": seq_res["sequence_count"],
            "dust_spots": seq_res["dust_spots"],
        }

    def recompute_sequences_and_dust(self) -> dict[str, Any]:
        """Re-run cross-frame dust detection & sequence clustering across catalog."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT a.*, an.* FROM assets a
                JOIN analyses an ON a.asset_id = an.asset_id
                ORDER BY a.captured_epoch_utc ASC, a.file_name ASC
                """
            ).fetchall()

            dust_input = []
            seq_input = []
            for r in rows:
                cands = json.loads(r["dust_candidates_json"])
                dust_input.append((r["asset_id"], r["aperture_f"], cands))
                sig = np.frombuffer(r["signature_blob"], dtype=np.float32).reshape(32, 48)
                seq_input.append({
                    "asset_id": r["asset_id"],
                    "meta": {
                        "file_name": r["file_name"],
                        "model": r["model"],
                        "focal_length_mm": r["focal_length_mm"],
                        "aperture_f": r["aperture_f"],
                        "exposure_time_s": r["exposure_time_s"],
                        "iso": r["iso"],
                        "ev_100": r["ev_100"],
                        "captured_epoch_utc": r["captured_epoch_utc"],
                    },
                    "analysis": {
                        "sharpness_peak_tile": r["sharpness_peak_tile"],
                        "shallow_dof_ratio": r["shallow_dof_ratio"],
                        "sharpest_tile_xy": (r["sharpest_tile_x"], r["sharpest_tile_y"]),
                        "shake_score": r["shake_score"],
                        "raw_clip_hi_pct": r["raw_clip_hi_pct"],
                        "clipping_source": r["clipping_source"],
                        "horizon_deg": r["horizon_deg"],
                        "horizon_conf": r["horizon_conf"],
                        "mean_luma": r["mean_luma"],
                    },
                    "sig": sig,
                })

            dust_spots = detect_persistent_dust(dust_input)
            conn.execute("DELETE FROM dust_reports")
            conn.execute("INSERT INTO dust_reports(report_json, created_at) VALUES (?, ?)", (json.dumps(dust_spots), time.time()))

            sequences = detect_sequences(seq_input)
            conn.execute("DELETE FROM sequence_members WHERE sequence_id IN (SELECT sequence_id FROM sequences WHERE user_overridden = 0)")
            conn.execute("DELETE FROM sequences WHERE user_overridden = 0")

            # Avoid duplicating assets that belong to user-overridden sequences
            locked_assets = {
                r["asset_id"]
                for r in conn.execute(
                    "SELECT sm.asset_id FROM sequence_members sm JOIN sequences s ON s.sequence_id = sm.sequence_id WHERE s.user_overridden = 1"
                ).fetchall()
            }

            for seq in sequences:
                members = [m for m in seq.members if m.asset_id not in locked_assets]
                if not members:
                    continue
                conn.execute(
                    "INSERT OR REPLACE INTO sequences(sequence_id, sequence_type, confidence, reason, best_asset_id, user_overridden) VALUES (?, ?, ?, ?, ?, 0)",
                    (seq.sequence_id, seq.sequence_type, seq.confidence, seq.reason, seq.best_asset_id),
                )
                for m in members:
                    conn.execute(
                        "INSERT OR REPLACE INTO sequence_members(sequence_id, asset_id, order_index, role, score, reason_codes_json) VALUES (?, ?, ?, ?, ?, ?)",
                        (seq.sequence_id, m.asset_id, m.order_index, m.role, m.score, json.dumps(m.reason_codes)),
                    )
        return {"sequence_count": len(sequences), "dust_spots": dust_spots}

    def set_cull_state(
        self,
        asset_id: str,
        *,
        rating: int | None = None,
        color_label: str | None = None,
        flag: str | None = None,
    ) -> None:
        with self._connect() as conn:
            row = conn.execute("SELECT rating, color_label, flag FROM assets WHERE asset_id = ?", (asset_id,)).fetchone()
            if row is None:
                raise KeyError(f"Asset not found: {asset_id}")
            r = max(0, min(5, int(rating))) if rating is not None else row["rating"]
            cl = color_label if color_label is not None else row["color_label"]
            fl = flag if flag is not None else row["flag"]
            conn.execute("UPDATE assets SET rating = ?, color_label = ?, flag = ? WHERE asset_id = ?", (r, cl, fl, asset_id))

    def update_sequence(self, sequence_id: str, *, sequence_type: str | None = None, asset_ids: list[str] | None = None) -> None:
        """Allow manual user editing of detected sequence type or membership."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sequences WHERE sequence_id = ?", (sequence_id,)).fetchone()
            if row is None:
                raise KeyError(f"Sequence not found: {sequence_id}")
            new_type = sequence_type or row["sequence_type"]
            conn.execute(
                "UPDATE sequences SET sequence_type = ?, user_overridden = 1 WHERE sequence_id = ?",
                (new_type, sequence_id),
            )
            if asset_ids is not None:
                conn.execute("DELETE FROM sequence_members WHERE sequence_id = ?", (sequence_id,))
                for idx, aid in enumerate(asset_ids):
                    conn.execute(
                        "INSERT INTO sequence_members(sequence_id, asset_id, order_index, role, score, reason_codes_json) VALUES (?, ?, ?, 'keep', 50.0, '[\"USER_EDITED\"]')",
                        (sequence_id, aid, idx),
                    )

    def query_assets(
        self,
        *,
        reason_filter: str | None = None,
        sequence_type: str | None = None,
        min_rating: int = 0,
        flag_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT a.*, an.sharpness_peak_tile, an.sharpness_median_tile, an.shallow_dof_ratio,
                       an.shake_score, an.raw_clip_hi_pct, an.raw_clip_lo_pct, an.clipping_source,
                       an.noise_sigma, an.horizon_deg, an.horizon_conf, an.mean_luma, an.dynamic_range_stops,
                       sm.sequence_id, sm.role, sm.score AS seq_score, sm.reason_codes_json,
                       s.sequence_type, s.confidence AS seq_confidence, s.reason AS seq_reason
                FROM assets a
                LEFT JOIN analyses an ON a.asset_id = an.asset_id
                LEFT JOIN sequence_members sm ON a.asset_id = sm.asset_id
                LEFT JOIN sequences s ON sm.sequence_id = s.sequence_id
                ORDER BY a.captured_epoch_utc ASC, a.file_name ASC
                """
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                reasons = json.loads(d.pop("reason_codes_json") or "[]")
                d["reason_codes"] = reasons
                if d["rating"] < min_rating:
                    continue
                if sequence_type and d.get("sequence_type") != sequence_type:
                    continue
                if flag_filter and d.get("flag") != flag_filter:
                    continue
                if reason_filter and not any(reason_filter.lower() in rc.lower() for rc in reasons):
                    continue
                out.append(d)
            return out

    def get_sequences(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            seqs = conn.execute("SELECT * FROM sequences ORDER BY sequence_id ASC").fetchall()
            out = []
            for s in seqs:
                sd = dict(s)
                members = conn.execute(
                    """
                    SELECT sm.*, a.file_name, a.path, a.preview_path, a.rating, a.flag, a.color_label
                    FROM sequence_members sm
                    JOIN assets a ON sm.asset_id = a.asset_id
                    WHERE sm.sequence_id = ?
                    ORDER BY sm.order_index ASC
                    """,
                    (s["sequence_id"],),
                ).fetchall()
                sd["members"] = [{**dict(m), "reason_codes": json.loads(m["reason_codes_json"])} for m in members]
                out.append(sd)
            return out

    def get_dust_report(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT report_json FROM dust_reports ORDER BY id DESC LIMIT 1").fetchone()
            return json.loads(row["report_json"]) if row else []

    def export_csv(self, output_csv: Path) -> Path:
        rows = self.query_assets()
        out = Path(output_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "asset_id", "file_name", "path", "model", "lens_model", "focal_length_mm",
            "aperture_f", "exposure_time_s", "iso", "ev_100", "captured_at",
            "rating", "color_label", "flag", "sequence_id", "sequence_type", "role",
            "seq_score", "sharpness_peak_tile", "shallow_dof_ratio", "shake_score",
            "raw_clip_hi_pct", "raw_clip_lo_pct", "clipping_source", "noise_sigma",
            "horizon_deg", "horizon_conf", "reason_codes",
        ]
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for r in rows:
                row_out = {k: r.get(k) for k in fields}
                row_out["reason_codes"] = "; ".join(r.get("reason_codes", []))
                w.writerow(row_out)
        return out
