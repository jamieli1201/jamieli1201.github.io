"""Local HTTP server for Review UI and Merge Engine Workbench (binds 127.0.0.1 only)."""

from __future__ import annotations

import io
import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from lsl.doctor import format_doctor_report, run_doctor
from lsl.hardware import JobStore
from lsl.ingest.catalog import LibraryCatalog
from lsl.ingest.semantic import SemanticIndex
from lsl.ingest.xmp import export_catalog_xmp
from lsl.merge import focus_stack, merge_hdr, process_timelapse, stack_night_sky, stack_star_trails, stitch_panorama
from lsl.raw_io import extract_preview

_APP_HTML = Path(__file__).with_name("app.html")


def create_server(
    db_path: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create local workbench HTTP server backed by SQLite catalog and JobStore."""
    catalog = LibraryCatalog(db_path)
    jobs = JobStore(db_path)
    sem_idx = SemanticIndex()

    class WorkbenchHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            data = json.dumps(obj, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_bytes(self, data: bytes, ctype: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path == "/" or path == "/index.html":
                self._send_bytes(_APP_HTML.read_bytes(), "text/html; charset=utf-8")
                return

            if path == "/api/doctor":
                rep = run_doctor()
                self._send_json({"report": rep, "formatted": format_doctor_report(rep)})
                return

            if path == "/api/catalog":
                seq_type = qs.get("seq_type", [None])[0] or None
                reason = qs.get("reason", [None])[0] or None
                flag = qs.get("flag", [None])[0] or None
                min_r = int(qs.get("min_rating", ["0"])[0] or 0)
                self._send_json({
                    "assets": catalog.query_assets(reason_filter=reason, sequence_type=seq_type, min_rating=min_r, flag_filter=flag),
                    "sequences": catalog.get_sequences(),
                    "dust_spots": catalog.get_dust_report(),
                })
                return

            if path == "/api/catalog/search":
                q = qs.get("q", [""])[0]
                self._send_json(sem_idx.search(catalog, q))
                return

            if path.startswith("/api/preview/") or path.startswith("/api/full/"):
                is_full = path.startswith("/api/full/")
                aid = path.split("/")[-1]
                assets = {a["asset_id"]: a for a in catalog.query_assets()}
                asset = assets.get(aid)
                if not asset:
                    self._send_json({"error": "Asset not found"}, status=404)
                    return
                if not is_full and asset.get("preview_path") and Path(asset["preview_path"]).exists():
                    self._send_bytes(Path(asset["preview_path"]).read_bytes(), "image/jpeg")
                    return
                im, _ = extract_preview(Path(asset["path"]), max_dim=4096 if is_full else 1400)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=92 if is_full else 86)
                self._send_bytes(buf.getvalue(), "image/jpeg")
                return

            if path == "/api/output_preview":
                out_p = Path(qs.get("path", [""])[0])
                if not out_p.exists():
                    self._send_json({"error": "Output not found"}, status=404)
                    return
                im, _ = extract_preview(out_p, max_dim=1800)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=92)
                self._send_bytes(buf.getvalue(), "image/jpeg")
                return

            if path == "/api/jobs":
                self._send_json({"jobs": [j.__dict__ for j in jobs.list_jobs()]})
                return

            if path.startswith("/api/jobs/"):
                jid = path.split("/")[-1]
                rec = jobs.get_job(jid)
                if rec is None:
                    self._send_json({"error": "Job not found"}, status=404)
                    return
                self._send_json(rec.__dict__)
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            data = self._read_json()

            if path == "/api/catalog/ingest":
                folder = Path(data["folder"])
                res = catalog.ingest_directory(folder)
                sem_idx.index_catalog(catalog)
                self._send_json(res)
                return

            if path == "/api/catalog/cull":
                catalog.set_cull_state(
                    data["asset_id"],
                    rating=data.get("rating"),
                    color_label=data.get("color_label"),
                    flag=data.get("flag"),
                )
                self._send_json({"ok": True})
                return

            if path == "/api/catalog/sequence":
                catalog.update_sequence(data["sequence_id"], sequence_type=data.get("sequence_type"), asset_ids=data.get("asset_ids"))
                self._send_json({"ok": True})
                return

            if path == "/api/catalog/xmp":
                dry = bool(data.get("dry_run", True))
                res = export_catalog_xmp(catalog, dry_run=dry)
                self._send_json({"dry_run": dry, "count": len(res), "items": res})
                return

            if path == "/api/catalog/csv":
                out_csv = Path(data.get("output_csv") or (db_path.parent / "catalog_report.csv"))
                catalog.export_csv(out_csv)
                self._send_json({"csv_path": str(out_csv)})
                return

            if path == "/api/merge/run":
                engine = data["engine"]
                rec = jobs.create_job(f"merge:{engine}", data)

                def _worker() -> None:
                    def _task(progress_cb: Any, tok: Any, _ckpt: dict) -> dict:
                        in_paths = [Path(p) for p in data["inputs"]]
                        out_p = Path(data["output_path"])
                        cs = data.get("color_space", "sRGB")
                        sf = bool(data.get("save_float_tiff", False))
                        se = bool(data.get("save_exr", False))
                        mode = data.get("mode", "")
                        if engine == "focus_stack":
                            m = mode if mode in ("pyramid", "depth_map") else "pyramid"
                            return focus_stack(in_paths, out_p, mode=m, color_space=cs, save_float_tiff=sf, save_exr=se, retouch_regions=data.get("retouch_regions"), progress_cb=progress_cb, cancel_token=tok)
                        if engine == "hdr":
                            m = mode if mode in ("hdr", "fusion") else "hdr"
                            return merge_hdr(in_paths, out_p, mode=m, color_space=cs, save_float_tiff=sf, save_exr=se, progress_cb=progress_cb, cancel_token=tok)
                        if engine == "panorama":
                            p_proj = mode if mode in ("spherical", "cylindrical", "perspective") else "spherical"
                            return stitch_panorama(in_paths, out_p, projection=p_proj, color_space=cs, save_float_tiff=sf, save_exr=se, progress_cb=progress_cb, cancel_token=tok)
                        if engine == "astro":
                            return stack_night_sky(in_paths, out_p, color_space=cs, save_float_tiff=sf, save_exr=se, progress_cb=progress_cb, cancel_token=tok)
                        if engine == "star_trails":
                            m = mode if mode in ("lighten", "comet") else "lighten"
                            return stack_star_trails(in_paths, out_p, mode=m, color_space=cs, save_float_tiff=sf, save_exr=se, progress_cb=progress_cb, cancel_token=tok)
                        if engine == "timelapse":
                            return process_timelapse(in_paths, out_p, color_space=cs, render_video=False, progress_cb=progress_cb, cancel_token=tok)
                        raise ValueError(f"Unknown merge engine '{engine}'")

                    jobs.run_job(rec.job_id, _task)

                threading.Thread(target=_worker, daemon=True).start()
                self._send_json({"job_id": rec.job_id, "status": rec.status})
                return

            if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                jid = path.split("/")[-2]
                jobs.cancel_job(jid)
                self._send_json({"ok": True})
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), WorkbenchHandler)


def serve_workbench(db_path: Path, *, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    srv = create_server(db_path, host=host, port=port)
    url = f"http://{host}:{srv.server_port}/"
    print(f"Landscape & Night-Sky Lab Workbench serving at {url}")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down workbench.")
        srv.shutdown()
