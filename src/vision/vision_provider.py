#!/usr/bin/env python3
"""Optional multimodal vision provider (Phase 6): untrusted candidates only.

Sends a screenshot (base64 data URI) to an OpenAI-compatible chat-completions
endpoint (e.g. LM Studio on the operator's Tailscale node) and parses the
reply into strictly validated, unverified candidates. Stdlib only, no
retries, no cloud fallback, no image hosting. Screenshot goes ONLY to the
configured vision endpoint; model trust fields are stripped and every
candidate is forced to source="future_vision_model"/verified=False. This
module never approves or acts on the device.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, ValidationError

from vision.models import Bounds, VisualElement, is_sensitive_text, is_within_display

DEFAULT_VISION_ENDPOINT = "http://127.0.0.1:1234"
DEFAULT_VISION_TIMEOUT = 120.0
DEFAULT_MAX_RESPONSE_BYTES = 1_048_576
DEFAULT_MAX_CANDIDATES = 20
MAX_CANDIDATES_HARD_CAP = 50
MAX_SCREENSHOT_BYTES = 20 * 1024 * 1024
MAX_TEXT_CHARS = 500
MAX_UNCERTAINTIES = 10
VALID_CANDIDATE_TYPES = ("text", "icon", "button", "other")
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_TRUST_KEYS = {
    "verified",
    "verified_clickable",
    "approved",
    "approval",
    "permission",
    "permissions",
    "authorized",
    "authorised",
    "allow_execute",
    "execute",
    "clickable",
    "is_clickable",
    "user_approved",
    "source_verified",
    "granted",
    "trust",
    "trusted",
}
_PRIVATE_HOST_RE = re.compile(
    r"^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[0-1])\.|"
    r"100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.)"
)
SYSTEM_PROMPT = """\
You analyze an Android screenshot. You do NOT control the device, you cannot
authorize or verify anything, and your output is only a suggestion for a
human operator. Reply with ONLY one JSON object, no markdown, no explanation:

{"screen_description": str, "visible_text": [str, ...],
 "target_visible": bool|null, "ambiguous": bool,
 "uncertainties": [str, ...],
 "candidates": [{"label": str, "type": "text"|"icon"|"button"|"other",
                 "bounds": {"left": int, "top": int, "right": int, "bottom": int},
                 "confidence": number|null}, ...]}

Coordinates are device pixels in the screenshot shown to you. "bounds" must
satisfy 0 <= left < right <= image_width and 0 <= top < bottom <= image_height.
List only targets you can actually see (icon-only controls and game/Unity UI
included). If the screenshot is too ambiguous to identify a target, set
"ambiguous": true and return no guessed candidates. Never invent coordinates,
never claim anything is verified/clickable/approved, and never return
passwords, PINs, codes, or tokens you see on screen.
"""


class VisionProviderError(RuntimeError):
    """Vision provider failure; ``kind`` is safe to log (no screen content)."""

    def __init__(self, message: str, *, kind: str = "error"):
        super().__init__(message)
        self.kind = (
            kind  # timeout|connection|http|unsupported_image|malformed|oversized|config
        )


class VisionTransport(Protocol):
    def post(self, url: str, payload: dict, timeout: float) -> tuple[int, bytes]: ...
    def get(self, url: str, timeout: float) -> tuple[int, bytes]: ...


class UrllibVisionTransport:
    """Bounded stdlib urllib transport (one attempt, no retries)."""

    def __init__(self, *, max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES):
        self.max_bytes = max_bytes

    def _open(self, req, timeout):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read(self.max_bytes + 1)
                if len(body) > self.max_bytes:
                    raise VisionProviderError(
                        f"Response exceeds {self.max_bytes} bytes", kind="oversized"
                    )
                return resp.status, body
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read(self.max_bytes + 1)

    def post(self, url, payload, timeout):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return self._open(req, timeout)

    def get(self, url, timeout):
        return self._open(urllib.request.Request(url, method="GET"), timeout)


class VisionCandidate(BaseModel):
    model_config = ConfigDict(extra="ignore")
    label: str
    candidate_type: str = "other"
    bounds: Bounds
    confidence: float | None = None

    @property
    def center(self) -> tuple[int, int]:
        return self.bounds.center_x, self.bounds.center_y


class VisionResult(BaseModel):
    """Validated (still untrusted/unverified) vision output."""

    screen_description: str = ""
    visible_text: list[str] = []
    target_visible: bool | None = None
    ambiguous: bool = False
    uncertainties: list[str] = []
    candidates: list[VisionCandidate] = []
    dropped_candidates: int = 0
    screenshot_sha256: str = (
        ""  # set by trusted code only, never parsed from model output
    )
    width: int = 0
    height: int = 0


def _is_finite_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _strict_int(v):
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _clean_text(v, *, limit: int = MAX_TEXT_CHARS) -> str:
    if not isinstance(v, str):
        return ""
    return " ".join(v.split())[:limit].strip()


def _detect_mime(data: bytes):
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return None


def _strip_trust(obj):
    if isinstance(obj, dict):
        return {
            k: _strip_trust(v) for k, v in obj.items() if k.lower() not in _TRUST_KEYS
        }
    if isinstance(obj, list):
        return [_strip_trust(v) for v in obj]
    return obj


def validate_vision_result(
    raw, *, width: int, height: int, max_candidates: int = DEFAULT_MAX_CANDIDATES
) -> VisionResult:
    """Strictly validate untrusted model JSON. Invalid candidates are dropped
    (counted), never clamped/repaired into fabricated coordinates. Structurally
    malformed output raises VisionProviderError(kind='malformed')."""
    if width <= 0 or height <= 0:
        raise VisionProviderError("Invalid screenshot dimensions", kind="config")
    cap = max(1, min(int(max_candidates), MAX_CANDIDATES_HARD_CAP))
    if not isinstance(raw, dict):
        raise VisionProviderError(
            "Model output JSON is not an object", kind="malformed"
        )
    raw = _strip_trust(raw)
    raw_candidates = raw.get("candidates") or []
    if not isinstance(raw_candidates, list):
        raise VisionProviderError("candidates is not a list", kind="malformed")
    if len(raw_candidates) > MAX_CANDIDATES_HARD_CAP:
        raise VisionProviderError(
            f"Excessive candidate count: {len(raw_candidates)}", kind="malformed"
        )
    kept: list[VisionCandidate] = []
    dropped = 0
    for item in raw_candidates:
        if not isinstance(item, dict) or len(kept) >= cap:
            dropped += 1
            continue
        label = _clean_text(item.get("label") or item.get("description"))
        if not label or is_sensitive_text(label):
            dropped += 1
            continue
        ctype = item.get("type") or item.get("candidate_type") or "other"
        ctype = ctype.strip().lower() if isinstance(ctype, str) else "other"
        if ctype not in VALID_CANDIDATE_TYPES:
            ctype = "other"
        b_raw = item.get("bounds")
        if not isinstance(b_raw, dict):
            dropped += 1
            continue
        vals = {
            k: _strict_int(b_raw.get(k)) for k in ("left", "top", "right", "bottom")
        }
        if any(v is None for v in vals.values()):
            dropped += 1
            continue
        try:
            bounds = Bounds(**vals)
        except ValidationError:
            dropped += 1
            continue
        if (
            bounds.width <= 0
            or bounds.height <= 0
            or is_within_display(bounds, width, height) is not True
        ):
            dropped += 1
            continue
        cx, cy = (
            item.get("center_x", item.get("x")),
            item.get("center_y", item.get("y")),
        )
        if (cx is not None or cy is not None) and not (
            _is_finite_number(cx)
            and _is_finite_number(cy)
            and int(cx) == bounds.center_x
            and int(cy) == bounds.center_y
        ):
            dropped += 1
            continue
        conf = item.get("confidence")
        if conf is not None:
            if not _is_finite_number(conf) or not (0.0 <= float(conf) <= 1.0):
                dropped += 1
                continue
            conf = float(conf)
        kept.append(
            VisionCandidate(
                label=label, candidate_type=ctype, bounds=bounds, confidence=conf
            )
        )

    def _str_list(key, *, limit):
        v = raw.get(key)
        out = []
        if isinstance(v, list):
            for s in v:
                t = _clean_text(s)
                if t and not is_sensitive_text(t):
                    out.append(t)
                if len(out) >= limit:
                    break
        return out

    desc = _clean_text(raw.get("screen_description") or raw.get("description"))
    if is_sensitive_text(desc):
        desc = ""
    tv = raw.get("target_visible")
    ambiguous = raw.get("ambiguous") is True
    return VisionResult(
        screen_description=desc,
        visible_text=_str_list("visible_text", limit=cap),
        target_visible=tv if isinstance(tv, bool) else None,
        ambiguous=ambiguous,
        uncertainties=_str_list("uncertainties", limit=MAX_UNCERTAINTIES),
        candidates=[] if ambiguous else kept,
        dropped_candidates=dropped,
        width=width,
        height=height,
    )


def vision_result_to_visual_elements(result: VisionResult) -> list[VisualElement]:
    """Trusted conversion: always future_vision_model / unverified."""
    return [
        VisualElement(
            label=c.label,
            bounds=c.bounds,
            source="future_vision_model",
            candidate_type=c.candidate_type,
            confidence=c.confidence,
            verified_clickable=False,
            within_display=True,
        )
        for c in result.candidates
    ]


class VisionProvider(Protocol):
    name: str

    def analyze(
        self, image_data: bytes, *, width: int, height: int, task_hint: str = ""
    ) -> VisionResult: ...


class OpenAIVisionProvider:
    """OpenAI-compatible multimodal provider (e.g. LM Studio over Tailscale)."""

    name = "openai-compatible-vision"

    def __init__(
        self,
        endpoint=DEFAULT_VISION_ENDPOINT,
        model="local-model",
        *,
        timeout=DEFAULT_VISION_TIMEOUT,
        transport=None,
        allow_nonlocal=False,
        max_candidates=DEFAULT_MAX_CANDIDATES,
        max_tokens=1024,
    ):
        parsed = urlparse(endpoint)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise VisionProviderError(
                f"Invalid vision endpoint: {endpoint!r}", kind="config"
            )
        host = parsed.hostname
        if (
            host not in _LOOPBACK_HOSTS
            and not allow_nonlocal
            and not _PRIVATE_HOST_RE.match(host)
        ):
            raise VisionProviderError(
                f"Refusing non-local vision endpoint {host!r}: screenshots must stay on loopback or an explicitly allowed private/Tailscale address (allow_nonlocal=True to override)",
                kind="config",
            )
        if timeout <= 0 or max_candidates <= 0 or max_tokens <= 0:
            raise VisionProviderError(
                "timeout/candidates/tokens must be positive", kind="config"
            )
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_candidates = max_candidates
        self.max_tokens = max_tokens
        self.transport = transport or UrllibVisionTransport()
        self.last_error = None
        self.last_result_valid = None

    @property
    def _chat_url(self):
        if self.endpoint.endswith("/chat/completions"):
            return self.endpoint
        if self.endpoint.endswith("/v1"):
            return self.endpoint + "/chat/completions"
        return self.endpoint + "/v1/chat/completions"

    @property
    def _models_url(self):
        return re.sub(r"/chat/completions$", "/models", self._chat_url)

    def health_check(self):
        """GET /models only (no image sent); never claims image support."""
        try:
            status, _ = self.transport.get(self._models_url, min(self.timeout, 10.0))
        except VisionProviderError as exc:
            return False, f"{exc.kind}: {exc}"
        except (OSError, TimeoutError, urllib.error.URLError) as exc:
            return False, f"unreachable ({type(exc).__name__})"
        return (True, "ok") if status == 200 else (False, f"HTTP {status}")

    def build_payload(
        self, image_data: bytes, *, width: int, height: int, task_hint: str = ""
    ) -> dict:
        mime = _detect_mime(image_data)
        if mime is None:
            raise VisionProviderError(
                "Unsupported screenshot image format", kind="unsupported_image"
            )
        data_url = "data:" + mime + ";base64," + base64.b64encode(image_data).decode()
        hint = task_hint.strip()[:300] if isinstance(task_hint, str) else ""
        user_text = (
            f"Screenshot size: {width}x{height} (pixels). Identify useful visually identifiable targets, including icon-only controls and game/Unity UI. "
            + (f"Looking for: {hint}. " if hint else "")
            + "Return only the JSON object described in the system prompt. /no_think"
        )
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "stream": False,
        }

    def analyze(
        self, image_data: bytes, *, width: int, height: int, task_hint: str = ""
    ) -> VisionResult:
        if not image_data:
            raise VisionProviderError("Empty screenshot data", kind="config")
        if len(image_data) > MAX_SCREENSHOT_BYTES:
            raise VisionProviderError("Screenshot exceeds size limit", kind="oversized")
        if width <= 0 or height <= 0:
            raise VisionProviderError("Invalid screenshot dimensions", kind="config")
        payload = self.build_payload(
            image_data, width=width, height=height, task_hint=task_hint
        )
        try:
            status, body = self.transport.post(self._chat_url, payload, self.timeout)
        except VisionProviderError as exc:
            self.last_error = str(exc)
            self.last_result_valid = False
            raise
        except (TimeoutError, urllib.error.URLError, OSError) as exc:
            kind = "timeout" if isinstance(exc, TimeoutError) else "connection"
            msg = f"Vision endpoint {kind} failure: {type(exc).__name__}"
            self.last_error = msg
            self.last_result_valid = False
            raise VisionProviderError(msg, kind=kind) from exc
        if isinstance(body, str):
            body = body.encode()
        if len(body) > DEFAULT_MAX_RESPONSE_BYTES:
            self.last_error = "Vision response exceeds size limit"
            self.last_result_valid = False
            raise VisionProviderError(self.last_error, kind="oversized")
        if status != 200:
            low = body[:300].decode("utf-8", "replace").lower()
            kind = (
                "unsupported_image"
                if (
                    status in (400, 422)
                    and any(
                        w in low
                        for w in ("image", "vision", "multimodal", "unsupported")
                    )
                )
                else "http"
            )
            msg = f"Vision endpoint returned HTTP {status}" + (
                " (image input unsupported?)" if kind == "unsupported_image" else ""
            )
            self.last_error = msg
            self.last_result_valid = False
            raise VisionProviderError(msg, kind=kind)
        try:
            envelope = json.loads(body)
        except (ValueError, TypeError) as exc:
            self.last_error = "Vision response is not JSON"
            self.last_result_valid = False
            raise VisionProviderError(self.last_error, kind="malformed") from exc
        if not isinstance(envelope, dict) or "error" in envelope:
            err = envelope.get("error") if isinstance(envelope, dict) else None
            txt = str(err).lower() if err is not None else ""
            kind = (
                "unsupported_image"
                if any(w in txt for w in ("image", "vision", "multimodal"))
                else "http"
            )
            self.last_error = f"Vision model error response ({kind})"
            self.last_result_valid = False
            raise VisionProviderError(self.last_error, kind=kind)
        try:
            content = envelope["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            self.last_error = "Vision response missing choices[0].message.content"
            self.last_result_valid = False
            raise VisionProviderError(self.last_error, kind="malformed") from exc
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        if not isinstance(content, str) or not content.strip():
            self.last_error = "Vision model returned empty content"
            self.last_result_valid = False
            raise VisionProviderError(self.last_error, kind="malformed")
        text = content.strip()
        fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
        if fence:
            text = fence.group(1)
        try:
            raw = json.loads(text)
        except ValueError as exc:
            self.last_error = "Vision output is not valid JSON"
            self.last_result_valid = False
            raise VisionProviderError(self.last_error, kind="malformed") from exc
        try:
            result = validate_vision_result(
                raw, width=width, height=height, max_candidates=self.max_candidates
            )
        except VisionProviderError as exc:
            self.last_error = str(exc)
            self.last_result_valid = False
            raise
        result.screenshot_sha256 = hashlib.sha256(image_data).hexdigest()
        self.last_result_valid = True
        self.last_error = None
        return result


def analyze_screenshot_file(
    provider: VisionProvider, path, *, width: int, height: int, task_hint: str = ""
) -> VisionResult:
    """Read a screenshot read-only (never modifies it) and analyze it."""
    return provider.analyze(
        Path(path).read_bytes(), width=width, height=height, task_hint=task_hint
    )
