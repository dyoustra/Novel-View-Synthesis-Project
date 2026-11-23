"""Split the input video into episodes at hard cuts (it is a montage of robot episodes)."""
from __future__ import annotations

import bisect
import re
from typing import Sequence

_PTS_TIME = re.compile(r"pts_time:([0-9.]+)")


def assign_episodes(times: Sequence[float], cuts: Sequence[float]) -> list[int]:
    """Episode index for each timestamp = number of cuts at or before it."""
    ordered = sorted(cuts)
    return [bisect.bisect_right(ordered, t) for t in times]


def parse_scene_cuts(ffmpeg_log: str) -> list[float]:
    """Cut timestamps from ffmpeg `select='gt(scene,T)',showinfo` stderr output."""
    return [float(m) for m in _PTS_TIME.findall(ffmpeg_log)]
