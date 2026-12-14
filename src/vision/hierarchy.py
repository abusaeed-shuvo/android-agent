#!/usr/bin/env python3
"""Android UI hierarchy extraction via ``uiautomator dump``.

Observation only. Raw dumps are held in temporary files briefly, parsed with
the standard-library XML parser, and deleted (local temp always; remote temp
best-effort in a ``finally`` block). Raw XML contents are never logged.
"""

from __future__ import annotations

import re
import sys
import tempfile
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from device.adb import AdbClient, AdbError
from vision.models import Bounds, UiElement, is_within_display

_BOUNDS_RE = re.compile(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]")


class HierarchyError(RuntimeError):
    """UI hierarchy dump could not be obtained or parsed."""


def _bool(value: str | None) -> bool:
    return (value or "").strip().lower() == "true"


def parse_bounds(raw: str | None) -> Bounds | None:
    """Parse Android ``[left,top][right,bottom]`` bounds; None if malformed."""
    if not raw:
        return None
    match = _BOUNDS_RE.fullmatch(raw.strip())
    if match is None:
        return None
    left, top, right, bottom = (int(group) for group in match.groups())
    try:
        return Bounds(left=left, top=top, right=right, bottom=bottom)
    except ValueError:
        return None


def _element_from_node(
    node: ET.Element, width: int | None, height: int | None
) -> UiElement:
    bounds = parse_bounds(node.get("bounds"))
    return UiElement(
        text=node.get("text") or "",
        content_description=node.get("content-desc") or "",
        resource_id=node.get("resource-id") or "",
        class_name=node.get("class") or "",
        package_name=node.get("package") or "",
        clickable=_bool(node.get("clickable")),
        scrollable=_bool(node.get("scrollable")),
        focused=_bool(node.get("focused")),
        enabled=_bool(node.get("enabled")),
        bounds=bounds,
        source="hierarchy",
        within_display=is_within_display(bounds, width, height) if bounds else None,
    )


def parse_hierarchy_xml(
    xml_text: str,
    *,
    width: int | None = None,
    height: int | None = None,
) -> list[UiElement]:
    """Parse ``uiautomator dump`` XML into elements (all nodes, any depth).

    Missing attributes default to empty/false; elements without text are
    kept. Malformed XML raises :class:`HierarchyError`.
    """
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise HierarchyError(f"Malformed UI hierarchy XML: {exc}") from exc
    return [_element_from_node(node, width, height) for node in root.iter("node")]


def capture_hierarchy(
    client: AdbClient,
    *,
    width: int | None = None,
    height: int | None = None,
) -> list[UiElement]:
    """Dump the hierarchy on-device, pull it, parse it, and clean up.

    Uses a unique remote path and a local temporary file. Cleanup happens in
    ``finally`` (remote removal is best-effort and never masks real errors).
    """
    remote_path = f"/data/local/tmp/android-agent-{uuid.uuid4().hex}.xml"
    tmp_path: Path | None = None
    try:
        client.shell("uiautomator", "dump", remote_path)
        with tempfile.NamedTemporaryFile(
            prefix="android-agent-hierarchy-", suffix=".xml", delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
        client.pull(remote_path, str(tmp_path))
        xml_text = tmp_path.read_text(encoding="utf-8", errors="replace")
        return parse_hierarchy_xml(xml_text, width=width, height=height)
    except AdbError as exc:
        raise HierarchyError(f"Failed to capture UI hierarchy: {exc}") from exc
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        try:
            client.shell("rm", "-f", remote_path)
        except (AdbError, OSError):  # best-effort; never mask the real error
            pass
