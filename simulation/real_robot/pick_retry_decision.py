"""Visual decision for a stationary lift check. This module cannot drive hardware."""
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence


class LiftResult(str, Enum):
    EMPTY = 'EMPTY'
    HELD = 'HELD'
    UNKNOWN = 'UNKNOWN'


@dataclass(frozen=True)
class LiftView:
    """A fresh observation after the measured joints confirm the test lift.

    Use None when there is no reliable evidence. In particular, an absent
    target or invalid depth cannot supply a positive on_table vote.
    """

    frame_id: str
    on_table: Optional[bool]
    follows_fingers: Optional[bool]


def classify_lift(views: Sequence[LiftView], *, lift_verified: bool) -> LiftResult:
    """Vote on five distinct frames, with conflicting majorities held UNKNOWN."""
    if not lift_verified or len(views) != 5:
        return LiftResult.UNKNOWN
    if any(not view.frame_id for view in views) or len({view.frame_id for view in views}) != 5:
        return LiftResult.UNKNOWN

    table_votes = sum(view.on_table is True for view in views)
    finger_votes = sum(view.follows_fingers is True for view in views)
    if table_votes >= 3 and finger_votes >= 3:
        return LiftResult.UNKNOWN
    if table_votes >= 3:
        return LiftResult.EMPTY
    if finger_votes >= 3:
        return LiftResult.HELD
    return LiftResult.UNKNOWN


def next_pick_step(result: LiftResult, *, retries_used: int) -> str:
    if result == LiftResult.HELD:
        return 'PICK_CONFIRMED'
    if result == LiftResult.EMPTY:
        return 'REOBSERVE_AND_REPLAN' if retries_used == 0 else 'HOLD_RETRY_LIMIT'
    return 'HOLD_FOR_OBSERVATION'
