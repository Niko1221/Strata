"""Small teacher-forced examples with known probabilities. No weights required."""
import math

import numpy as np
import pytest

from muse_teacher_scores import quality


def test_known_perplexity_and_shifted_targets(tmp_path):
    base = tmp_path / "left.f32"
    other = tmp_path / "right.f32"
    values = np.array([[0, math.log(3)], [math.log(2), 0]], dtype="<f4")
    values.tofile(base)
    values.tofile(other)
    result = quality(other, [0, 1, 0], 2, base)
    # P(1 | 0) = 3/4 and P(0 | 0,1) = 2/3. The initial ID is never scored.
    assert result["perplexity"] == pytest.approx(math.sqrt(2))
    assert result["top1_hits"] == 2
    assert result["logit_cosine"] == {"minimum": 1., "mean": 1.}
    assert result["kl_reference_to_model"]["max_kl"] == 0
    values[:, ::-1].tofile(other)
    changed = quality(other, [0, 1, 0], 2, base)
    assert changed["perplexity"] == pytest.approx(math.sqrt(12))
    assert changed["logit_cosine"]["minimum"] == 0.
    assert changed["kl_reference_to_model"]["max_kl"] > 0


def test_reject_incomplete_and_unusable_traces(tmp_path):
    path = tmp_path / "trace.f32"
    for row, reason in (([], "incomplete"), ([0], "incomplete"), ([0, np.nan], "non-finite"),
                        ([0, 0], "undefined cosine")):
        np.asarray(row, dtype="<f4").tofile(path)
        with pytest.raises(ValueError, match=reason):
            quality(path, [1, 0], 2, path)
    with pytest.raises(ValueError, match="target"):
        quality(path, [1, 2], 2)
