"""Entity–entity bounce: resolve overlaps without heavy deps (used by mario_env + tests)."""
from __future__ import annotations

from typing import Callable, Optional

BlockedFn = Optional[Callable[[dict], bool]]


def _resolve_overlap_pair(
    left: dict,
    right: dict,
    speed: float,
    blocked_left: BlockedFn = None,
    blocked_right: BlockedFn = None,
) -> None:
    """Resolve horizontal overlap (left = smaller x, right = larger x).

    - **Head-on** (left vx > 0, right vx < 0): reverse both **unless** a wall blocks
      one side — then pause the blocked one and send the other away (avoids jam:
      ``WALL | G→ | ←G`` flipping the wall goomba back into the wall).
    - **Otherwise:** push apart (left −speed, right +speed), respecting walls so we
      never assign −speed into a solid on the left or +speed into a solid on the right.
    """
    bl = bool(blocked_left(left)) if blocked_left else False
    br = bool(blocked_right(right)) if blocked_right else False
    lvx = float(left["vx"])
    rvx = float(right["vx"])

    if lvx > 0 and rvx < 0:
        if bl:
            left["vx"] = 0.0
            right["vx"] = speed
        elif br:
            left["vx"] = -speed
            right["vx"] = 0.0
        else:
            left["vx"] = -lvx
            right["vx"] = -rvx
        return

    # Push apart / un-jam
    if bl:
        left["vx"] = 0.0
        right["vx"] = speed
    elif br:
        left["vx"] = -speed
        right["vx"] = 0.0
    else:
        left["vx"] = -speed
        right["vx"] = speed


def bounce_entity_pairs(
    group_a: list[dict],
    group_b: list[dict],
    overlap_dx: float,
    overlap_dy: float,
    speed: float,
    blocked_left: BlockedFn = None,
    blocked_right: BlockedFn = None,
) -> None:
    """Resolve overlaps within group_a and between group_a and group_b."""
    for i, a in enumerate(group_a):
        for j, b in enumerate(group_a):
            if j <= i:
                continue
            if abs(a["x"] - b["x"]) < overlap_dx and abs(a["y"] - b["y"]) < overlap_dy:
                if a["x"] <= b["x"]:
                    _resolve_overlap_pair(a, b, speed, blocked_left, blocked_right)
                else:
                    _resolve_overlap_pair(b, a, speed, blocked_left, blocked_right)
    for i, a in enumerate(group_a):
        for j, b in enumerate(group_b):
            if abs(a["x"] - b["x"]) < overlap_dx and abs(a["y"] - b["y"]) < overlap_dy:
                if a["x"] <= b["x"]:
                    _resolve_overlap_pair(a, b, speed, blocked_left, blocked_right)
                else:
                    _resolve_overlap_pair(b, a, speed, blocked_left, blocked_right)
