#!/usr/bin/env python3
"""One-time human approval for visually inferred targets (Phase 6).

An approval is a distinct authorization object, separate from UiElement and
VisualElement: it records that a *human operator* inspected a specific
model-inferred candidate on a specific screenshot/device and authorized one
specific action once. It does NOT make the target verified, does NOT mutate
the candidate, and can only be created by trusted local code via
``create_approval`` (there is deliberately no ``from_model_output`` path, and
the model has no way to mint one). ``consume()`` is one-time and must happen
before any (future) action; checks re-validate candidate/action/device/
dimensions/package/screenshot-hash/expiry. Phase 6 is dry-run only: nothing
constructs approvals for execution, and the executor is untouched.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from vision.models import Bounds, VisualElement, is_sensitive_text

ALLOWLISTED_VISUAL_ACTIONS = ("tap",)
DEFAULT_APPROVAL_TTL_SECONDS = 120.0


class VisualApprovalError(ValueError):
    """Approval missing/stale/mismatched/consumed; no action may proceed."""


class VisualTargetApproval(BaseModel):
    model_config = ConfigDict(extra="ignore")

    approval_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    candidate_id: str  # deterministic id from candidate_fingerprint()
    label: str = ""
    source: str = "future_vision_model"
    bounds: Bounds
    center_x: int
    center_y: int
    candidate_type: str = "other"
    action_type: str  # exactly one action, e.g. "tap"
    device_serial: str
    width: int
    height: int
    foreground_package: str = "unknown"
    screenshot_sha256: str
    screenshot_path: str = ""
    expires_at: float  # epoch seconds (trusted clock values injected in tests)
    consumed: bool = False
    verified_clickable: bool = False  # approvals never make a target verified

    @property
    def is_expired(self) -> bool:
        return time.time() >= self.expires_at


def candidate_fingerprint(candidate: VisualElement) -> str:
    """Stable id binding label+bounds+source+type (the candidate identity)."""
    if candidate.bounds is None:
        raise VisualApprovalError("candidate has no bounds")
    b = candidate.bounds
    raw = (
        f"{candidate.source}|{candidate.label}|"
        f"{b.left},{b.top},{b.right},{b.bottom}|"
        f"{getattr(candidate, 'candidate_type', 'other')}"
    )
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def screenshot_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def screenshot_file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def create_approval(
    candidate: VisualElement,
    *,
    action_type: str,
    device_serial: str,
    width: int,
    height: int,
    foreground_package: str = "unknown",
    screenshot_sha256_value: str,
    screenshot_path: str = "",
    ttl_seconds: float = DEFAULT_APPROVAL_TTL_SECONDS,
    now: float | None = None,
) -> VisualTargetApproval:
    """Mint a one-time approval. Call ONLY after the operator explicitly
    confirmed after inspecting the screenshot+candidate (CLI interactive
    review). Never call from model output or on confidence."""
    if action_type not in ALLOWLISTED_VISUAL_ACTIONS:
        raise VisualApprovalError(
            f"visual approvals support only {ALLOWLISTED_VISUAL_ACTIONS}, got {action_type!r}"
        )
    if not device_serial:
        raise VisualApprovalError("approval requires a device serial")
    if width <= 0 or height <= 0:
        raise VisualApprovalError("approval requires positive dimensions")
    if not screenshot_sha256_value:
        raise VisualApprovalError("approval requires the screenshot hash")
    if candidate.bounds is None or candidate.verified_clickable:
        raise VisualApprovalError(
            "approved candidate must be an unverified visual target with bounds"
        )
    b = candidate.bounds
    if not (0 <= b.left < b.right <= width and 0 <= b.top < b.bottom <= height):
        raise VisualApprovalError("candidate bounds outside display")
    if is_sensitive_text(candidate.label):
        raise VisualApprovalError("refusing approval for sensitive candidate")
    if ttl_seconds <= 0:
        raise VisualApprovalError("ttl_seconds must be positive")
    return VisualTargetApproval(
        candidate_id=candidate_fingerprint(candidate),
        label=candidate.label,
        source=candidate.source,
        bounds=b,
        center_x=b.center_x,
        center_y=b.center_y,
        candidate_type=getattr(candidate, "candidate_type", "other"),
        action_type=action_type,
        device_serial=device_serial,
        width=width,
        height=height,
        foreground_package=foreground_package or "unknown",
        screenshot_sha256=screenshot_sha256_value,
        screenshot_path=screenshot_path,
        expires_at=(time.time() if now is None else now) + ttl_seconds,
    )


def validate_approval(
    approval: VisualTargetApproval,
    *,
    candidate: VisualElement,
    action_type: str,
    device_serial: str,
    width: int,
    height: int,
    foreground_package: str,
    current_screenshot_sha256: str,
    now: float | None = None,
) -> VisualTargetApproval:
    """Revalidate every binding; raises VisualApprovalError on any mismatch.
    Does NOT consume (see consume()) so 'consume before issuing' stays explicit."""
    if approval.consumed:
        raise VisualApprovalError("approval already consumed")
    if (time.time() if now is None else now) >= approval.expires_at:
        raise VisualApprovalError("approval expired")
    if candidate.verified_clickable or candidate.bounds is None:
        raise VisualApprovalError("candidate is not an unverified visual target")
    if candidate_fingerprint(candidate) != approval.candidate_id:
        raise VisualApprovalError("approval candidate mismatch")
    if action_type != approval.action_type:
        raise VisualApprovalError("approval action mismatch")
    if device_serial != approval.device_serial:
        raise VisualApprovalError("approval device mismatch")
    if (width, height) != (approval.width, approval.height):
        raise VisualApprovalError("approval display mismatch")
    if foreground_package != approval.foreground_package:
        raise VisualApprovalError("approval foreground package mismatch")
    if current_screenshot_sha256 != approval.screenshot_sha256:
        raise VisualApprovalError("screenshot changed since approval")
    b = candidate.bounds
    if (b.center_x, b.center_y) != (
        approval.center_x,
        approval.center_y,
    ) or b != approval.bounds:
        raise VisualApprovalError("candidate bounds changed since approval")
    return approval


def consume(approval: VisualTargetApproval, **checks) -> VisualTargetApproval:
    """Validate then mark consumed. Call BEFORE issuing any action, exactly
    once; a second consume (reuse/after error) always fails."""
    validate_approval(approval, **checks)
    approval.consumed = True
    return approval


def format_approval_prompt(
    candidate: VisualElement,
    *,
    action_type: str,
    device_serial: str,
    width: int,
    height: int,
    foreground_package: str,
    screenshot_path: str,
    screenshot_sha256_value: str,
) -> str:
    """Operator inspection text: everything needed before explicit approval."""
    b = candidate.bounds
    bounds_txt = f"[{b.left},{b.top},{b.right},{b.bottom}]" if b else "(none)"
    center_txt = f"({b.center_x},{b.center_y})" if b else "(none)"
    return "\n".join(
        [
            "WARNING: this target was inferred by a vision model. It is NOT a verified Android accessibility element.",
            f"candidate_id: {candidate_fingerprint(candidate) if b else '(no bounds)'}",
            f"label: {candidate.label!r}  type: {getattr(candidate, 'candidate_type', 'other')}",
            f"source: {candidate.source}  verified_clickable: false",
            f"bounds: {bounds_txt}  centre: {center_txt}",
            f"intended action: {action_type} (one-time only)",
            f"device: {device_serial}  screen: {width}x{height}  foreground: {foreground_package}",
            f"screenshot: {screenshot_path}  sha256: {screenshot_sha256_value[:12]}...",
            "Inspect that screenshot externally before deciding. Generic plan approval does NOT authorize this target.",
        ]
    )


def interactive_review(
    candidates,
    *,
    action_type: str,
    device_serial: str,
    width: int,
    height: int,
    foreground_package: str,
    screenshot_path: str,
    screenshot_sha256_value: str,
    input_fn: Callable[[str], str] = input,
) -> VisualTargetApproval | None:
    """Show candidates; return an approval ONLY on an exact explicit 'approve <id>'
    reply for one candidate. Anything else (incl. EOF) returns None. Never
    auto-approves on confidence. Dry-run review helper for the CLI."""
    usable = [
        c
        for c in candidates
        if c.bounds is not None
        and not c.verified_clickable
        and not is_sensitive_text(c.label)
    ]
    if not usable:
        return None
    for c in usable:
        print(
            format_approval_prompt(
                c,
                action_type=action_type,
                device_serial=device_serial,
                width=width,
                height=height,
                foreground_package=foreground_package,
                screenshot_path=screenshot_path,
                screenshot_sha256_value=screenshot_sha256_value,
            )
        )
        print("---")
    try:
        reply = input_fn(
            "Type 'approve <candidate_id>' for exactly one target, or anything else to approve nothing: "
        ).strip()
    except EOFError:
        return None
    prefix = "approve "
    if not reply.lower().startswith(prefix):
        return None
    wanted = reply[len(prefix) :].strip()
    for c in usable:
        if candidate_fingerprint(c) == wanted:
            return create_approval(
                c,
                action_type=action_type,
                device_serial=device_serial,
                width=width,
                height=height,
                foreground_package=foreground_package,
                screenshot_sha256_value=screenshot_sha256_value,
                screenshot_path=screenshot_path,
            )
    return None
