import numpy as np

from initialization import initialize_lenet
from network import lenet_forward
from prototypes import build_digit_prototypes


def test_prototype_integration():
    params = initialize_lenet(seed=42)

    prototypes = build_digit_prototypes()

    image = np.random.default_rng(42).random(
        (32, 32)
    ).astype(np.float32)

    distances, cache = lenet_forward(
        image,
        params,
        prototypes,
    )

    assert distances.shape == (10,)
    assert prototypes.shape == (10, 84)
    assert cache["f6"].shape == (84,)

    assert np.all(np.isfinite(distances))
    assert np.all(distances >= 0)

    print("F6 shape:", cache["f6"].shape)
    print("Prototype shape:", prototypes.shape)
    print("RBF distances:", distances)
    print("Predicted digit:", np.argmin(distances))
    print("Prototype integration passed!")


if __name__ == "__main__":
    test_prototype_integration()