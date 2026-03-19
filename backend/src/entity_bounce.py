"""Entity–entity bounce: set vx so overlapping entities move apart (no heavy deps, for tests)."""
from __future__ import annotations


def bounce_entity_pairs(
    group_a: list[dict],
    group_b: list[dict],
    overlap_dx: float,
    overlap_dy: float,
    speed: float,
) -> None:
    """Set vx so overlapping entities move apart (left = -speed, right = +speed)."""
    for i, a in enumerate(group_a):
        for j, b in enumerate(group_a):
            if j <= i:
                continue
            if abs(a["x"] - b["x"]) < overlap_dx and abs(a["y"] - b["y"]) < overlap_dy:
                if a["x"] <= b["x"]:
                    a["vx"] = -speed
                    b["vx"] = speed
                else:
                    a["vx"] = speed
                    b["vx"] = -speed
    for i, a in enumerate(group_a):
        for j, b in enumerate(group_b):
            if abs(a["x"] - b["x"]) < overlap_dx and abs(a["y"] - b["y"]) < overlap_dy:
                if a["x"] <= b["x"]:
                    a["vx"] = -speed
                    b["vx"] = speed
                else:
                    a["vx"] = speed
                    b["vx"] = -speed
