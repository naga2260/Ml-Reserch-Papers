import numpy as np

from prototypes import build_digit_prototypes


def test_digit_prototypes():
    prototypes = build_digit_prototypes()

    assert prototypes.shape == (10, 84)
    assert prototypes.dtype == np.float32

    assert np.all(np.isin(prototypes, [-1.0, 1.0]))

    # Each digit should have both foreground and background.
    for prototype in prototypes:
        assert np.any(prototype == 1.0)
        assert np.any(prototype == -1.0)

    # All ten templates should be distinct.
    assert len(np.unique(prototypes, axis=0)) == 10

    print("Prototype shape:", prototypes.shape)
    print("Prototype dtype:", prototypes.dtype)
    print("Unique prototype values:", np.unique(prototypes))
    print("All prototype tests passed!")


if __name__ == "__main__":
    test_digit_prototypes()