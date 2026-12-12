"""Command-line interface ('lsl') for Landscape & Night-Sky Lab."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from lsl.doctor import format_doctor_report, run_doctor


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, default=str))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lsl", description="Landscape & Night-Sky Lab CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    # doctor
    d = sub.add_parser("doctor", help="Check Python packages, LibRaw Sony support, ffmpeg, and GPU backends")
    d.add_argument("--json", action="store_true")

    # offload
    off = sub.add_parser("offload", help="Safely copy card media with SHA-256 verification and resume")
    off.add_argument("source", type=Path)
    off.add_argument("dest_primary", type=Path)
    off.add_argument("--dest2", type=Path, default=None)
    off.add_argument("--template", default="{YYYY}/{MM}/{DD}/{YYYYMMDD}_{HHMMSS}_{model}_{stem}{ext}")
    off.add_argument("--dry-run", action="store_true")
    off.add_argument("--no-resume", action="store_true")

    # verify
    ver = sub.add_parser("verify", help="Re-verify files against an offload manifest")
    ver.add_argument("manifest", type=Path)
    ver.add_argument("--root", type=Path, default=None)

    # ingest
    ing = sub.add_parser("ingest", help="Scan photo folder into SQLite catalog with QA, dust & sequences")
    ing.add_argument("folder", type=Path)
    ing.add_argument("--db", type=Path, default=Path("lsl_catalog.sqlite"))
    ing.add_argument("--csv", type=Path, default=None)
    ing.add_argument("--xmp-dry-run", action="store_true")
    ing.add_argument("--xmp-apply", action="store_true")

    # search
    srch = sub.add_parser("search", help="Multilingual semantic search over catalog")
    srch.add_argument("db", type=Path)
    srch.add_argument("query")
    srch.add_argument("--top-k", type=int, default=10)

    # merge
    mrg = sub.add_parser("merge", help="Run Merge Engine workflows")
    msub = mrg.add_subparsers(dest="merge_cmd", required=True)

    def add_common_merge(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("output", type=Path)
        sp.add_argument("inputs", nargs="+", type=Path)
        sp.add_argument("--color-space", choices=("sRGB", "AdobeRGB", "ProPhotoRGB"), default="sRGB")
        sp.add_argument("--save-float-tiff", action="store_true")
        sp.add_argument("--save-exr", action="store_true")
        sp.add_argument("--half-size", action="store_true")

    mf = msub.add_parser("focus", help="Focus stacking")
    add_common_merge(mf)
    mf.add_argument("--mode", choices=("pyramid", "depth_map"), default="pyramid")
    mf.add_argument("--retouch", type=Path, default=None, help="JSON list of {x, y, radius, frame_index}")

    mh = msub.add_parser("hdr", help="Exposure merge / HDR")
    add_common_merge(mh)
    mh.add_argument("--mode", choices=("hdr", "fusion"), default="hdr")
    mh.add_argument("--local-contrast", type=float, default=0.25)
    mh.add_argument("--no-deghost", action="store_true")

    mp = msub.add_parser("pano", help="Panorama stitcher")
    add_common_merge(mp)
    mp.add_argument("--projection", choices=("spherical", "cylindrical", "perspective"), default="spherical")
    mp.add_argument("--no-crop", action="store_true")

    ma = msub.add_parser("astro", help="Night-sky star & foreground stacking")
    add_common_merge(ma)
    ma.add_argument("--darks", nargs="*", type=Path, default=None)
    ma.add_argument("--no-lp", action="store_true")
    ma.add_argument("--no-trail-reject", action="store_true")
    ma.add_argument("--no-foreground", action="store_true")

    mt = msub.add_parser("trails", help="Star-trail stacking")
    add_common_merge(mt)
    mt.add_argument("--mode", choices=("lighten", "comet"), default="lighten")
    mt.add_argument("--no-gap-fill", action="store_true")

    mtl = msub.add_parser("timelapse", help="Time-lapse deflicker & video render")
    mtl.add_argument("output_dir", type=Path)
    mtl.add_argument("inputs", nargs="+", type=Path)
    mtl.add_argument("--color-space", choices=("sRGB", "AdobeRGB", "ProPhotoRGB"), default="sRGB")
    mtl.add_argument("--fps", type=float, default=24.0)
    mtl.add_argument("--resolution", choices=("4k", "8k", "native"), default="4k")
    mtl.add_argument("--stabilize", action="store_true")
    mtl.add_argument("--no-video", action="store_true")

    # footage
    ftg = sub.add_parser("footage", help="Module 3 travel footage engine")
    fsub = ftg.add_subparsers(dest="footage_cmd", required=True)
    fs = fsub.add_parser("scan", help="Scan footage folder, analyze quality, and export Resolve selects")
    fs.add_argument("folder", type=Path)
    fs.add_argument("--out-dir", type=Path, default=Path("lsl_footage_out"))
    fs.add_argument("--selects-fcpxml", type=Path, default=None)
    fs.add_argument("--duration", type=float, default=90.0)
    ftr = fsub.add_parser("transcribe", help="Transcribe clip with faster-whisper (EN/ZH)")
    ftr.add_argument("video", type=Path)
    ftr.add_argument("--model", default="base")
    ftr.add_argument("--lang", default=None)
    ftr.add_argument("--srt", type=Path, default=None)

    # serve
    srv = sub.add_parser("serve", help="Start local Review UI & Merge Workbench web server")
    srv.add_argument("--db", type=Path, default=Path("lsl_catalog.sqlite"))
    srv.add_argument("--port", type=int, default=8765)
    srv.add_argument("--no-browser", action="store_true")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "doctor":
        rep = run_doctor()
        if args.json:
            _print_json(rep)
        else:
            print(format_doctor_report(rep))
        return 0

    if args.cmd == "offload":
        from lsl.ingest import safe_offload
        res = safe_offload(
            args.source, args.dest_primary, args.dest2,
            template=args.template, dry_run=args.dry_run, resume=not args.no_resume,
        )
        _print_json({k: v for k, v in res.items() if k != "entries"})
        return 0

    if args.cmd == "verify":
        from lsl.ingest import verify_manifest
        res = verify_manifest(args.manifest, root_override=args.root)
        _print_json(res)
        return 0 if res["passed"] else 2

    if args.cmd == "ingest":
        from lsl.ingest import LibraryCatalog, SemanticIndex, export_catalog_xmp
        cat = LibraryCatalog(args.db)
        res = cat.ingest_directory(args.folder)
        sem = SemanticIndex().index_catalog(cat)
        res["semantic"] = sem
        if args.csv:
            res["csv"] = str(cat.export_csv(args.csv))
        if args.xmp_dry_run or args.xmp_apply:
            res["xmp"] = export_catalog_xmp(cat, dry_run=not args.xmp_apply)
        _print_json(res)
        return 0

    if args.cmd == "search":
        from lsl.ingest import LibraryCatalog, SemanticIndex
        cat = LibraryCatalog(args.db)
        _print_json(SemanticIndex().search(cat, args.query, top_k=args.top_k))
        return 0

    if args.cmd == "merge":
        from lsl.merge import focus_stack, merge_hdr, process_timelapse, stack_night_sky, stack_star_trails, stitch_panorama
        if args.merge_cmd == "focus":
            retouch = json.loads(args.retouch.read_text(encoding="utf-8")) if args.retouch else None
            _print_json(focus_stack(args.inputs, args.output, mode=args.mode, color_space=args.color_space, save_float_tiff=args.save_float_tiff, save_exr=args.save_exr, half_size=args.half_size, retouch_regions=retouch))
        elif args.merge_cmd == "hdr":
            _print_json(merge_hdr(args.inputs, args.output, mode=args.mode, color_space=args.color_space, local_contrast=args.local_contrast, deghost=not args.no_deghost, save_float_tiff=args.save_float_tiff, save_exr=args.save_exr, half_size=args.half_size))
        elif args.merge_cmd == "pano":
            _print_json(stitch_panorama(args.inputs, args.output, projection=args.projection, auto_crop=not args.no_crop, color_space=args.color_space, save_float_tiff=args.save_float_tiff, save_exr=args.save_exr, half_size=args.half_size))
        elif args.merge_cmd == "astro":
            _print_json(stack_night_sky(args.inputs, args.output, dark_frames=args.darks, color_space=args.color_space, remove_light_pollution=not args.no_lp, reject_trails=not args.no_trail_reject, separate_foreground=not args.no_foreground, save_float_tiff=args.save_float_tiff, save_exr=args.save_exr, half_size=args.half_size))
        elif args.merge_cmd == "trails":
            _print_json(stack_star_trails(args.inputs, args.output, mode=args.mode, fill_gaps=not args.no_gap_fill, color_space=args.color_space, save_float_tiff=args.save_float_tiff, save_exr=args.save_exr, half_size=args.half_size))
        elif args.merge_cmd == "timelapse":
            _print_json(process_timelapse(args.inputs, args.output_dir, color_space=args.color_space, fps=args.fps, resolution=args.resolution, stabilize=args.stabilize, render_video=not args.no_video))
        return 0

    if args.cmd == "footage":
        from lsl.footage import analyze_video_file, build_selects, export_fcpxml, scan_footage_folder, export_srt, transcribe_video
        if args.footage_cmd == "scan":
            clips = scan_footage_folder(args.folder, args.out_dir)
            reps = {c.clip_id: analyze_video_file(c) for c in clips}
            out = {"clips": [c.to_dict() for c in clips], "reports": {k: v.to_dict() for k, v in reps.items()}}
            if args.selects_fcpxml:
                cuts = build_selects(clips, reps, target_duration_s=args.duration)
                # Timeline format follows the footage: pick the (frame rate, resolution) that covers
                # the most selected seconds, instead of a hard-coded 4K 23.976 timeline.
                tl_kwargs: dict = {}
                if cuts:
                    from collections import defaultdict
                    secs: dict = defaultdict(float)
                    for cut in cuts:
                        c = cut.clip
                        secs[(c.fps_num, c.fps_den, c.width, c.height)] += max(0.0, cut.out_s - cut.in_s)
                    fn, fd, w, h = max(secs, key=secs.get)
                    tl_kwargs = {"fps_num": fn, "fps_den": fd, "width": w, "height": h}
                export_fcpxml(cuts, args.selects_fcpxml, **tl_kwargs)
                out["selects_fcpxml"] = str(args.selects_fcpxml)
            _print_json(out)
        elif args.footage_cmd == "transcribe":
            rec = transcribe_video(args.video, model_size=args.model, language=args.lang)
            if args.srt:
                export_srt(rec, args.srt)
            _print_json(rec.to_dict())
        return 0

    if args.cmd == "serve":
        from lsl.web import serve_workbench
        serve_workbench(args.db, port=args.port, open_browser=not args.no_browser)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
