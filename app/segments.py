"""Frame count -> Wan 2.2 Animate segment lengths.

Rules (Wan Animate replace mode, verified in ComfyUI):
- every segment length L is 4n+1 and <= MAX_LEN (85 is the 12 GB tested ceiling)
- the first segment yields L1 frames, every extension yields Li - OVERLAP new frames
- totals are always 1 (mod 4), so the closest reachable total is at most 3 frames short
"""

from dataclasses import dataclass

MAX_LEN = 85
MIN_LEN = 9          # extensions below this add too few frames to be useful
OVERLAP = 5          # frames each extension re-uses from the previous segment


@dataclass
class Plan:
    lengths: list[int]   # per-segment WanAnimateToVideo length
    total: int           # frames the plan produces
    requested: int       # frames asked for
    shortfall: int       # requested - total (0..3)


def _snap_down(frames: int) -> int:
    """Largest value <= frames that is 1 mod 4."""
    return frames - ((frames - 1) % 4)


def plan(frames: int) -> Plan:
    if frames < 1:
        raise ValueError("frames must be >= 1")

    target = _snap_down(frames)

    if target <= MAX_LEN:
        return Plan([target], target, frames, frames - target)

    # minimal number of extensions k so that MAX_LEN + k*(MAX_LEN-OVERLAP) >= target
    step = MAX_LEN - OVERLAP
    k = -(-(target - MAX_LEN) // step)  # ceil division
    lengths = [MAX_LEN] * (k + 1)

    # remove surplus from the last segments first, keeping each in [MIN_LEN, MAX_LEN]
    deficit = MAX_LEN + k * step - target   # always a multiple of 4
    for i in range(len(lengths) - 1, -1, -1):
        if deficit <= 0:
            break
        floor_len = MIN_LEN if i > 0 else MIN_LEN
        cut = min(deficit, lengths[i] - floor_len)
        # keep the reduction a multiple of 4 so the segment stays 4n+1
        cut -= cut % 4
        lengths[i] -= cut
        deficit -= cut

    total = lengths[0] + sum(L - OVERLAP for L in lengths[1:])
    assert all(L % 4 == 1 and MIN_LEN <= L <= MAX_LEN for L in lengths), lengths
    assert total == target, (total, target, lengths)
    return Plan(lengths, total, frames, frames - total)
