from collections import Counter

import numpy as np
import pytest

from src.evaluation.binding import (
    ReferenceSegmenter,
    ThresholdSegmenter,
    bootstrap,
    counts,
    pairs,
    prf,
    shares,
)
from src.vision.frame import Frame
from src.vision.schemas import Detection


def entry(part, kind, side, end, *damage):
    return {
        "part": part,
        "kind": kind,
        "side": side,
        "end": end,
        "damage": [{"type": t, "share": s, "confidence": 0.9} for t, s in damage],
    }


def test_damage_off_parts_makes_no_pair():
    summary = [entry(None, None, None, None, ("dent", 0.0))]
    assert pairs(summary, placed=True) == Counter()


def test_pairs_without_place_count_two_doors_of_one_kind_twice():
    summary = [
        entry("front left door", "door", "left", "front", ("dent", 0.1)),
        entry("front right door", "door", "right", "front", ("dent", 0.2)),
    ]
    assert pairs(summary, placed=False) == Counter({("door", "dent"): 2})
    assert len(pairs(summary, placed=True)) == 2


def test_shares_keep_the_largest_share_of_a_pair():
    summary = [
        entry("door", "door", None, None, ("dent", 0.1)),
        entry("door", "door", None, None, ("dent", 0.3)),
    ]
    assert shares(summary) == {("door", None, None, "dent"): 0.3}


def test_counts_match_pairs_as_multisets():
    predicted = Counter({("door", "dent"): 2, ("hood", "scratch"): 1})
    reference = Counter({("door", "dent"): 1, ("bumper", "crack"): 1})
    assert counts(predicted, reference) == (1, 2, 1)


def test_prf_leaves_undefined_ratios_empty():
    assert prf(0, 0, 0) == {"precision": None, "recall": None, "f1": None}
    assert prf(2, 2, 0) == {"precision": 0.5, "recall": 1.0, "f1": pytest.approx(2 / 3)}


def test_bootstrap_of_a_constant_is_that_constant():
    assert bootstrap([1, 1, 1], lambda sample: 0.4, resamples=50, seed=1) == (0.4, 0.4)


def test_reference_outlines_reach_the_analyzer_in_frame_pixels():
    frame = Frame(np.zeros((10, 10, 3), np.uint8), origin=(5, 10), scale=0.5)
    segmenter = ReferenceSegmenter()
    segmenter.show([("dent", [20, 40, 40, 40, 40, 60])], frame)
    (detection,) = segmenter.predict(frame.image)
    assert detection.polygon == [(5.0, 10.0), (15.0, 10.0), (15.0, 20.0)]
    assert frame.to_stored(detection.polygon) == [[20.0, 40.0], [40.0, 40.0], [40.0, 60.0]]


def test_a_threshold_keeps_detections_at_or_above_it():
    segmenter = ThresholdSegmenter()
    segmenter.detections = [
        Detection("dent", confidence, [(0, 0), (1, 0), (1, 1)], (0, 0, 1, 1))
        for confidence in (0.3, 0.5, 0.7)
    ]
    segmenter.threshold = 0.5
    assert [d.confidence for d in segmenter.predict(None)] == [0.5, 0.7]
