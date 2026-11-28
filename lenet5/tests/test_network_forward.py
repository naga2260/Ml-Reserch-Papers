import numpy as np

from initialization import initialize_lenet
from network import lenet_forward


def test_network_forward():

    rng = np.random.default_rng(42)

    params = initialize_lenet(seed=42)

    # Temporary prototypes for integration testing.
    prototypes = rng.normal(
        0.0,
        0.1,
        size=(10, 84),
    ).astype(np.float32)

    # Simulated preprocessed MNIST image.
    image = rng.random(
        (32, 32),
        dtype=np.float32,
    )

    distances, cache = lenet_forward(
        image,
        params,
        prototypes,
    )

    # Final output
    assert distances.shape == (10,)
    assert np.all(np.isfinite(distances))
    assert np.all(distances >= 0)

    # Intermediate activations
    expected_shapes = {
        "input": (32, 32),
        "c1": (6, 28, 28),
        "s2": (6, 14, 14),
        "c3": (16, 10, 10),
        "s4": (16, 5, 5),
        "c5": (120,),
        "f6": (84,),
    }

    for layer, expected_shape in expected_shapes.items():

        actual_shape = cache[layer].shape

        assert actual_shape == expected_shape, (
            f"{layer}: expected {expected_shape}, "
            f"got {actual_shape}"
        )

        assert np.all(np.isfinite(cache[layer]))

        print(f"{layer}: {actual_shape}")

    print("\nFinal RBF distances:", distances)
    print("\nFull network forward test passed!")


if __name__ == "__main__":
    test_network_forward()