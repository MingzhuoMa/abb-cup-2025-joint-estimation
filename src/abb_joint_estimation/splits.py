"""Zero-leakage cycle-aware temporal train/val splits for Train1 (Angle1) and Train2 (Angle2)."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from abb_joint_estimation.config import FRAME_COUNTS, TRAIN_STRIDE


@dataclass(frozen=True)
class Segment:
    tag: str          # "train1" or "train2"
    name: str         # "P1_J1", ..., "P7_Multi"
    start: int
    end: int          # exclusive
    is_single_axis: bool


TRAIN_SEGMENTS: dict[str, list[Segment]] = {
    "train1": [
        Segment("train1", "P1_J1", 60, 7290, True),
        Segment("train1", "P2_J2J5", 9330, 13070, True),
        Segment("train1", "P3_J3J5", 14160, 20150, True),
        Segment("train1", "P4_J4", 21840, 24950, True),
        Segment("train1", "P5_J5", 25860, 29700, True),
        Segment("train1", "P6_J6", 30780, 33710, True),
        Segment("train1", "P7_Multi", 34740, 62300, False),
    ],
    "train2": [
        Segment("train2", "P1_J1", 120, 8940, True),
        Segment("train2", "P2_J2J5", 11460, 16050, True),
        Segment("train2", "P3_J3J5", 17340, 24970, True),
        Segment("train2", "P4_J4", 27120, 31260, True),
        Segment("train2", "P5_J5", 32430, 37540, True),
        Segment("train2", "P6_J6", 38970, 42880, True),
        Segment("train2", "P7_Multi", 44160, 56040, False),
    ],
}

VAL_SEGMENTS: dict[str, list[Segment]] = {
    "train1": [
        Segment("train1", "P1_J1", 7350, 9270, True),
        Segment("train1", "P2_J2J5", 13130, 14100, True),
        Segment("train1", "P3_J3J5", 20210, 21780, True),
        Segment("train1", "P4_J4", 25010, 25800, True),
        Segment("train1", "P5_J5", 29760, 30720, True),
        Segment("train1", "P6_J6", 33770, 34560, True),
        Segment("train1", "P7_Multi", 62400, 70080, False),
    ],
    "train2": [
        Segment("train2", "P1_J1", 9000, 11400, True),
        Segment("train2", "P2_J2J5", 16110, 17280, True),
        Segment("train2", "P3_J3J5", 25030, 27060, True),
        Segment("train2", "P4_J4", 31320, 32370, True),
        Segment("train2", "P5_J5", 37600, 38910, True),
        Segment("train2", "P6_J6", 42940, 43980, True),
        Segment("train2", "P7_Multi", 56140, 59400, False),
    ],
}


def get_train_indices(tag: str, stride: int = TRAIN_STRIDE) -> np.ndarray:
    idxs = []
    for seg in TRAIN_SEGMENTS[tag]:
        idxs.append(np.arange(seg.start, seg.end, stride, dtype=np.int64))
    return np.concatenate(idxs)


def get_val_indices(tag: str, stride: int = 1) -> np.ndarray:
    idxs = []
    for seg in VAL_SEGMENTS[tag]:
        idxs.append(np.arange(seg.start, seg.end, stride, dtype=np.int64))
    return np.concatenate(idxs)


def verify_splits(min_gap: int = 60) -> None:
    for tag in ("train1", "train2"):
        n_total = FRAME_COUNTS[tag]
        tr_all = np.concatenate([np.arange(s.start, s.end) for s in TRAIN_SEGMENTS[tag]])
        va_all = np.concatenate([np.arange(s.start, s.end) for s in VAL_SEGMENTS[tag]])
        assert tr_all.min() >= 0 and tr_all.max() < n_total
        assert va_all.min() >= 0 and va_all.max() < n_total
        assert len(np.intersect1d(tr_all, va_all)) == 0, f"Overlap in {tag}!"
        for s_tr in TRAIN_SEGMENTS[tag]:
            for s_va in VAL_SEGMENTS[tag]:
                if s_tr.end <= s_va.start:
                    gap = s_va.start - s_tr.end
                elif s_va.end <= s_tr.start:
                    gap = s_tr.start - s_va.end
                else:
                    raise AssertionError(f"Segments overlap: {s_tr} vs {s_va}")
                assert gap >= min_gap, f"Gap too small ({gap} < {min_gap}): {s_tr} vs {s_va}"
        # Verify internal uniqueness
        assert len(tr_all) == len(np.unique(tr_all))
        assert len(va_all) == len(np.unique(va_all))
        tr_s4 = get_train_indices(tag, stride=TRAIN_STRIDE)
        print(
            f"{tag}: train_all={len(tr_all)}, train_stride{TRAIN_STRIDE}={len(tr_s4)}, "
            f"val_all={len(va_all)} (single={sum(s.end-s.start for s in VAL_SEGMENTS[tag] if s.is_single_axis)}, "
            f"multi={sum(s.end-s.start for s in VAL_SEGMENTS[tag] if not s.is_single_axis)})"
        )
    print(f"Split verification PASSED (zero overlap, all gaps >= {min_gap} frames)!")


if __name__ == "__main__":
    verify_splits(60)
