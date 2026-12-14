#!/usr/bin/env python3
"""Post-action verification.

A changed screenshot is reported but NEVER treated as proof of success on
its own. An empty follow-up observation with text/element conditions is
UNCERTAIN (hierarchy/OCR may have been unavailable), not failure.
"""

from __future__ import annotations

from agent.models import (
    ConditionResult,
    Plan,
    VerificationResult,
)
from vision.comparison import ScreenshotComparison
from vision.models import ScreenObservation


def _norm(s):
    return " ".join((s or "").split()).strip().lower()


def _has_text(obs, needle):
    n = _norm(needle)
    if not n:
        return False
    for el in obs.elements:
        if n == _norm(el.text) or n == _norm(el.content_description):
            return True
    return any(n == _norm(o.text) for o in obs.ocr)


def _has_element(obs, needle):
    n = _norm(needle)
    if not n:
        return False
    return any(
        n in _norm(el.text)
        or n in _norm(el.content_description)
        or n in _norm(el.resource_id)
        for el in obs.elements
    )


class Verifier:
    def verify(
        self,
        plan: Plan,
        before: ScreenObservation,
        after: ScreenObservation,
        comparison: ScreenshotComparison | None = None,
    ) -> VerificationResult:
        changed = None
        if comparison is not None and comparison.compared:
            changed = comparison.changed
        conds = []
        for c in plan.verification:
            conds.append(self._cond(c, before, after, changed))
        return self._combine(plan, before, after, conds, changed)

    def _cond(self, c, before, after, changed):
        if c.kind == "expected_text":
            if not after.elements and not after.ocr:
                return ConditionResult(
                    kind=c.kind,
                    value=c.value,
                    status="uncertain",
                    detail="no elements/OCR in follow-up observation",
                )
            ok = _has_text(after, c.value or "")
            return ConditionResult(
                kind=c.kind,
                value=c.value,
                status="success" if ok else "failure",
                detail="found" if ok else "absent",
            )
        if c.kind == "expected_element":
            if not after.elements and not after.ocr:
                return ConditionResult(
                    kind=c.kind,
                    value=c.value,
                    status="uncertain",
                    detail="no elements/OCR in follow-up observation",
                )
            ok = _has_element(after, c.value or "")
            return ConditionResult(
                kind=c.kind,
                value=c.value,
                status="success" if ok else "failure",
                detail="found" if ok else "absent",
            )
        if c.kind == "screen_changed":
            if changed is None:
                return ConditionResult(
                    kind=c.kind,
                    status="uncertain",
                    detail="no screenshot comparison available",
                )
            return ConditionResult(
                kind=c.kind,
                status="success" if changed else "failure",
                detail="changed" if changed else "unchanged",
            )
        # screen_unchanged
        if changed is None:
            return ConditionResult(
                kind=c.kind,
                status="uncertain",
                detail="no screenshot comparison available",
            )
        return ConditionResult(
            kind=c.kind,
            status="success" if not changed else "failure",
            detail="unchanged" if not changed else "changed",
        )

    def _combine(self, plan, before, after, conds, changed):
        if not conds:
            if changed is True:
                return VerificationResult(
                    status="uncertain",
                    reason="screen changed but no verification conditions were specified; change does not prove success",
                    screen_changed=True,
                )
            if changed is False:
                return VerificationResult(
                    status="uncertain",
                    reason="screen unchanged and no verification conditions were specified",
                    screen_changed=False,
                )
            return VerificationResult(
                status="uncertain",
                reason="no verification conditions and no screenshot comparison",
            )
        if any(c.status == "failure" for c in conds):
            extra = "screen changed but goal not achieved" if changed else ""
            return VerificationResult(
                status="failure",
                reason="; ".join(c.detail for c in conds if c.status == "failure")
                + extra,
                conditions=conds,
                screen_changed=changed,
            )
        if any(c.status == "uncertain" for c in conds):
            return VerificationResult(
                status="uncertain",
                reason="; ".join(c.detail for c in conds if c.status == "uncertain"),
                conditions=conds,
                screen_changed=changed,
            )
        return VerificationResult(
            status="success",
            reason="all verification conditions met",
            conditions=conds,
            screen_changed=changed,
        )
