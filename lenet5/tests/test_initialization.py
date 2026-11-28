
import numpy as np

from initialization import initialize_lenet
from lenet_layers import C3_CONNECTIONS


def test_initialization():

    params = initialize_lenet(seed=42)

    # C1
    assert params["c1"]["filters"].shape == (6, 5, 5)
    assert params["c1"]["biases"].shape == (6,)

    # S2
    assert params["s2"]["coefficients"].shape == (6,)
    assert params["s2"]["biases"].shape == (6,)
    assert np.all(params["s2"]["coefficients"] == 1.0)

    # C3
    c3_filters = params["c3"]["filters"]

    assert len(c3_filters) == 16
    assert sum(len(x) for x in C3_CONNECTIONS) == 60

    for i, connections in enumerate(C3_CONNECTIONS):
        assert c3_filters[i].shape == (
            len(connections), 5, 5
        )

    assert params["c3"]["biases"].shape == (16,)

    # S4
    assert params["s4"]["coefficients"].shape == (16,)
    assert params["s4"]["biases"].shape == (16,)
    assert np.all(params["s4"]["coefficients"] == 1.0)

    # C5
    assert params["c5"]["filters"].shape == (120, 16, 5, 5)
    assert params["c5"]["biases"].shape == (120,)

    # F6
    assert params["f6"]["weights"].shape == (84, 120)
    assert params["f6"]["biases"].shape == (84,)

    # All initialized values should be finite.
    def check_finite(value):
        if isinstance(value, list):
            for item in value:
                assert np.all(np.isfinite(item))
        else:
            assert np.all(np.isfinite(value))

    for layer in params.values():
        for value in layer.values():
            check_finite(value)

    print("All initialization tests passed!")


def test_reproducibility():

    first = initialize_lenet(seed=123)
    second = initialize_lenet(seed=123)

    np.testing.assert_array_equal(
        first["c1"]["filters"],
        second["c1"]["filters"],
    )

    np.testing.assert_array_equal(
        first["c3"]["filters"][0],
        second["c3"]["filters"][0],
    )

    np.testing.assert_array_equal(
        first["f6"]["weights"],
        second["f6"]["weights"],
    )

    print("Reproducibility tests passed!")


if __name__ == "__main__":
    test_initialization()
    test_reproducibility()
