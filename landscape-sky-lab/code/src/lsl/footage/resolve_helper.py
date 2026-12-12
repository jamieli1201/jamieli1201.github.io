"""Optional DaVinci Resolve Studio scripting helper.

EXPERIMENTAL — UNTESTED AGAINST A REAL DAVINCI RESOLVE INSTALL.
FCPXML (`lsl.footage.timeline.export_fcpxml`) is the primary, tested path for Resolve import.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def import_fcpxml_via_resolve_api(fcpxml_path: Path, project_name: str | None = None) -> dict[str, Any]:
    """Attempt to import a generated FCPXML timeline into a running DaVinci Resolve Studio instance.

    NOTE: Untested against a real DaVinci Resolve install. Prefer File -> Import -> Timeline -> FCPXML.
    """
    try:
        import DaVinciResolveScript as dvr  # type: ignore
    except ImportError as exc:
        return {
            "status": "unavailable",
            "tested": False,
            "message": f"DaVinciResolveScript API not on PYTHONPATH ({exc}). Import {fcpxml_path} manually in Resolve via File -> Import -> Timeline.",
        }

    resolve = dvr.scriptapp("Resolve")
    if resolve is None:
        return {
            "status": "not_running",
            "tested": False,
            "message": f"DaVinci Resolve is not running or external scripting is disabled. Import {fcpxml_path} manually.",
        }
    pm = resolve.GetProjectManager()
    proj = pm.LoadProject(project_name) if project_name else pm.GetCurrentProject()
    if proj is None:
        return {"status": "no_project", "tested": False, "message": "No open Resolve project."}
    mp = proj.GetMediaPool()
    tl = mp.ImportTimelineFromFile(str(Path(fcpxml_path).resolve()))
    return {"status": "imported" if tl else "failed", "tested": False, "timeline": str(tl)}
