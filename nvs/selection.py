"""Choose held-out frames and novel-view reference frames, stratified by episode."""
from __future__ import annotations

from collections import defaultdict


def _group(frames: list[int], episode_of: dict[int, int]) -> dict[int, list[int]]:
    by_ep: dict[int, list[int]] = defaultdict(list)
    for f in sorted(frames):
        by_ep[episode_of[f]].append(f)
    return dict(by_ep)


def _evenly(members: list[int], n: int) -> list[int]:
    """n members at the centers of n equal slices. Centered (not starting at index 0) so
    a single pick never lands on an episode's first frame — the scarce far view."""
    L = len(members)
    return [members[int((k + 0.5) * L / n)] for k in range(n)]


def select_heldout(frames: list[int], episode_of: dict[int, int], every: int = 8) -> list[int]:
    """~1 in `every` frames per episode, at least one per episode."""
    out = []
    for members in _group(frames, episode_of).values():
        n = max(1, round(len(members) / every))
        out += _evenly(members, n)
    return sorted(out)


def select_refs(
    frames: list[int], episode_of: dict[int, int], n_refs: int = 25, min_per_episode: int = 2
) -> list[int]:
    """`n_refs` reference frames: `min_per_episode` from every episode (or all of a tiny
    one), the rest allocated proportionally to episode length (largest remainder)."""
    groups = _group(frames, episode_of)
    alloc = {e: min(min_per_episode, len(m)) for e, m in groups.items()}
    remaining = n_refs - sum(alloc.values())
    if remaining < 0:
        raise ValueError(f"{n_refs} refs can't cover {len(groups)} episodes x {min_per_episode}")
    spare = {e: len(m) - alloc[e] for e, m in groups.items()}
    total_spare = sum(spare.values())
    if remaining > total_spare:
        raise ValueError(f"only {sum(alloc.values()) + total_spare} frames available")
    if remaining:
        quotas = {e: remaining * s / total_spare for e, s in spare.items()}
        extra = {e: int(q) for e, q in quotas.items()}
        leftover = remaining - sum(extra.values())
        for e in sorted(quotas, key=lambda e: quotas[e] - extra[e], reverse=True)[:leftover]:
            extra[e] += 1
        for e in alloc:
            alloc[e] += extra[e]
    return sorted(f for e, m in groups.items() for f in _evenly(m, alloc[e]))
