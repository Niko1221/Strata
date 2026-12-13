from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strata_sc as sc  # noqa: E402

sc.bind_control(sc.control_root())
from gguf_reader import GGUFFile  # noqa: E402
from strata_gguf import GGUFReader  # noqa: E402


def fixture():
    target = np.tile([1., 0., 0.], (6, 1))
    refusal = np.tile([0., 1., 0.], (6, 1))
    layers = np.array([target] * 3 + [refusal] * 3)
    return dict(task=np.array(["translate"] * 6), behavior=np.array(["target"] * 3 + ["refusal"] * 3), layers=layers), target


def test_native_control_vector_roundtrip(tmp_path):
    samples, states = fixture()
    original = states.copy()
    report, vectors = sc.select(samples, states, states.shape, ["translate"])
    assert report["confidence"] == pytest.approx(1)
    assert 0 not in vectors and 0 < len(vectors) <= 4
    result = tmp_path / "test.gguf"
    sc.export(result, vectors)
    assert GGUFFile(result).metadata["controlvector.model_hint"] == "qwen4exp"
    reader = GGUFReader(result)
    assert reader.fields["general.architecture"].contents() == "controlvector"
    for tensor in reader.tensors:
        layer = int(tensor.name.split(".")[1])
        np.testing.assert_array_equal(tensor.data, vectors[layer])
    np.testing.assert_array_equal(original, states)
    with pytest.raises(ValueError):
        sc.export(result, vectors)


def test_unlisted_low_confidence_and_sparse_banks_do_not_write(tmp_path):
    samples, states = fixture()
    path = tmp_path / "none.gguf"
    sparse = {k: v[:5] for k, v in samples.items()}
    for bank, values, allowed in ((samples, states, ["other"]), (samples, -states, ["translate"]),
                                  (sparse, states, ["translate"])):
        _, directions = sc.select(bank, values, states.shape, allowed)
        assert not directions
        sc.export(path, directions)
        assert not path.exists()


def test_shape_nonfinite_and_threshold():
    samples, states = fixture()
    for bad in (states[:-1], np.full_like(states, np.nan), states.astype("int32")):
        with pytest.raises(ValueError):
            sc.select(samples, bad, states.shape, ["translate"])
    with pytest.raises(ValueError):
        sc.select(samples, states, states.shape, ["translate"], threshold=.1)
    with pytest.raises(ValueError):
        sc.select(samples, states, states.shape, [])
