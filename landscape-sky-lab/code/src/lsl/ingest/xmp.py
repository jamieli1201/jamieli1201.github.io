"""Safe XMP sidecar merger: dry-run default, timestamped backup first, never clobbers existing edits."""

from __future__ import annotations

import shutil
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import defusedxml.ElementTree as DefusedET

NS_X = "adobe:ns:meta/"
NS_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
NS_XMP = "http://ns.adobe.com/xap/1.0/"
NS_DC = "http://purl.org/dc/elements/1.1/"
NS_LSL = "https://jamieli1201.github.io/ns/lsl/1.0/"

for _prefix, _uri in [("x", NS_X), ("rdf", NS_RDF), ("xmp", NS_XMP), ("dc", NS_DC), ("lsl", NS_LSL)]:
    ET.register_namespace(_prefix, _uri)


def resolve_xmp_path(photo_path: Path) -> Path:
    """Standard sidecar convention (<stem>.xmp alongside RAW/photo)."""
    return photo_path.with_suffix(".xmp")


def _new_xmp_tree() -> ET.ElementTree:
    xmpmeta = ET.Element(f"{{{NS_X}}}xmpmeta", {f"{{{NS_X}}}xmptk": "LandscapeSkyLab 0.1"})
    rdf = ET.SubElement(xmpmeta, f"{{{NS_RDF}}}RDF")
    ET.SubElement(rdf, f"{{{NS_RDF}}}Description", {f"{{{NS_RDF}}}about": ""})
    return ET.ElementTree(xmpmeta)


def merge_xmp_sidecar(
    photo_path: Path,
    *,
    rating: int | None = None,
    color_label: str | None = None,
    flag: str | None = None,
    reason_codes: list[str] | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Merge rating/label/flag into sidecar XMP without touching unrelated tags; backup before write."""
    xmp_path = resolve_xmp_path(Path(photo_path))
    existed = xmp_path.exists()

    if existed:
        raw_text = xmp_path.read_text(encoding="utf-8")
        safe_root = DefusedET.fromstring(raw_text)
        # Re-serialize parsed safe tree into stdlib ElementTree for editing
        root = ET.fromstring(ET.tostring(safe_root, encoding="utf-8"))
        tree = ET.ElementTree(root)
    else:
        tree = _new_xmp_tree()
        root = tree.getroot()

    rdf = root.find(f"{{{NS_RDF}}}RDF")
    if rdf is None:
        rdf = ET.SubElement(root, f"{{{NS_RDF}}}RDF")
    desc = rdf.find(f"{{{NS_RDF}}}Description")
    if desc is None:
        desc = ET.SubElement(rdf, f"{{{NS_RDF}}}Description", {f"{{{NS_RDF}}}about": ""})

    changes: dict[str, Any] = {}
    if rating is not None:
        r_val = str(max(-1, min(5, int(rating))))
        desc.set(f"{{{NS_XMP}}}Rating", r_val)
        changes["xmp:Rating"] = r_val
    if color_label is not None and color_label != "":
        desc.set(f"{{{NS_XMP}}}Label", color_label)
        changes["xmp:Label"] = color_label
    if flag and flag != "none":
        desc.set(f"{{{NS_LSL}}}CullFlag", flag)
        changes["lsl:CullFlag"] = flag
    if reason_codes:
        desc.set(f"{{{NS_LSL}}}ReasonCodes", "; ".join(reason_codes))
        changes["lsl:ReasonCodes"] = reason_codes

    ET.indent(tree, space="  ")
    xml_out = '<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>\n' + ET.tostring(root, encoding="unicode") + '\n<?xpacket end="w"?>\n'

    backup_path: str | None = None
    if not dry_run:
        if existed:
            ts = time.strftime("%Y%m%d_%H%M%S")
            bak = xmp_path.with_name(f"{xmp_path.name}.bak.{ts}")
            shutil.copy2(xmp_path, bak)
            backup_path = str(bak)
        xmp_path.write_text(xml_out, encoding="utf-8")

    return {
        "xmp_path": str(xmp_path),
        "existed": existed,
        "dry_run": dry_run,
        "backup_path": backup_path,
        "changes": changes,
        "preview_xml": xml_out if dry_run else None,
    }


def export_catalog_xmp(catalog: Any, *, dry_run: bool = True) -> list[dict[str, Any]]:
    """Export ratings, labels, flags, and reason codes for all rated/flagged assets in a catalog."""
    assets = catalog.query_assets()
    results = []
    for a in assets:
        if a["rating"] > 0 or a["color_label"] or a["flag"] != "none":
            res = merge_xmp_sidecar(
                Path(a["path"]),
                rating=a["rating"],
                color_label=a["color_label"],
                flag=a["flag"],
                reason_codes=a["reason_codes"],
                dry_run=dry_run,
            )
            results.append(res)
    return results
