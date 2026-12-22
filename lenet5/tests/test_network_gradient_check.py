import numpy as np

from initialization import initialize_lenet
from network import lenet_forward, lenet_backward
from losses import rbf_map_loss


EPSILON = 1e-5
RTOL = 1e-4
ATOL = 1e-5


def cast_params(params, dtype):
    """Convert every parameter array, including C3 filter lists."""
    converted = {}

    for layer_name, layer_params in params.items():
        converted[layer_name] = {}

        for name, value in layer_params.items():
            if isinstance(value, list):
                converted[layer_name][name] = [
                    array.astype(dtype, copy=True)
                    for array in value
                ]
            else:
                converted[layer_name][name] = value.astype(
                    dtype, copy=True
                )

    return converted


def calculate_loss(image, params, prototypes, label):

    distances, _ = lenet_forward(
        image,
        params,
        prototypes,
    )

    loss, _ = rbf_map_loss(
        distances,
        label,
        j=5.0,
    )

    return loss


def numerical_gradient(
    image,
    params,
    prototypes,
    label,
    parameter,
    index,
    epsilon=EPSILON,
):
    original = parameter[index].copy()

    try:
        parameter[index] = original + epsilon
        loss_plus = calculate_loss(
            image, params, prototypes, label
        )

        parameter[index] = original - epsilon
        loss_minus = calculate_loss(
            image, params, prototypes, label
        )
    finally:
        parameter[index] = original

    return (loss_plus - loss_minus) / (2.0 * epsilon)


def check_gradient(
    name,
    parameter,
    analytical,
    image,
    params,
    prototypes,
    label,
    index,
):
    numerical = numerical_gradient(
        image,
        params,
        prototypes,
        label,
        parameter,
        index,
    )

    difference = abs(float(analytical) - float(numerical))

    relative_difference = difference / max(
        1.0,
        abs(float(analytical)),
        abs(float(numerical)),
    )

    print(
        f"{name}: "
        f"analytical={analytical:.10f}, "
        f"numerical={numerical:.10f}, "
        f"difference={difference:.10e}, "
        f"relative={relative_difference:.10e}"
    )

    assert np.isclose(
        analytical,
        numerical,
        rtol=RTOL,
        atol=ATOL,
    ), f"{name} gradient check failed!"

    print(f"{name}: PASSED\n")


def test_network_gradient_check():
    rng = np.random.default_rng(42)

    # Convert the complete network to float64.
    params = cast_params(
        initialize_lenet(seed=42),
        np.float64,
    )

    image = rng.random(
        (32, 32),
    ).astype(np.float64)

    label = 3

    # First obtain F6 activations independently of prototypes.
    dummy_prototypes = np.zeros(
        (10, 84),
        dtype=np.float64,
    )

    _, initial_cache = lenet_forward(
        image,
        params,
        dummy_prototypes,
    )

    f6_output = initial_cache["f6"].copy()

    # Create nearby prototypes to exercise the competitive
    # contribution of the MAP loss.
    prototypes = np.stack([
        f6_output + rng.normal(
            0.0,
            0.2,
            size=84,
        )
        for _ in range(10)
    ]).astype(np.float64)

    # Make the correct-class prototype particularly close.
    prototypes[label] = f6_output.copy()

    # Verify inputs and parameters use float64.
    assert image.dtype == np.float64
    assert prototypes.dtype == np.float64

    for layer_params in params.values():
        for value in layer_params.values():
            if isinstance(value, list):
                assert all(
                    array.dtype == np.float64
                    for array in value
                )
            else:
                assert value.dtype == np.float64

    # Forward and analytical backward.
    distances, cache = lenet_forward(
        image,
        params,
        prototypes,
    )

    loss, d_distances = rbf_map_loss(
        distances,
        label,
        j=5.0,
    )

    _, gradients = lenet_backward(
        d_distances,
        params,
        cache,
    )

    print("Full network float64 gradient check")
    print("Initial loss:", loss)
    print("Epsilon:", EPSILON)
    print("Tolerance: rtol =", RTOL, ", atol =", ATOL)
    print("\nSelected gradient checks:\n")

    # C1
    check_gradient(
        "C1 filter",
        params["c1"]["filters"],
        gradients["c1"]["filters"][2, 2, 2],
        image, params, prototypes, label,
        (2, 2, 2),
    )

    # S2
    check_gradient(
        "S2 coefficient",
        params["s2"]["coefficients"],
        gradients["s2"]["coefficients"][2],
        image, params, prototypes, label,
        (2,),
    )

    # C3
    check_gradient(
        "C3 filter",
        params["c3"]["filters"][0],
        gradients["c3"]["filters"][0][0, 2, 2],
        image, params, prototypes, label,
        (0, 2, 2),
    )

    # S4
    check_gradient(
        "S4 coefficient",
        params["s4"]["coefficients"],
        gradients["s4"]["coefficients"][3],
        image, params, prototypes, label,
        (3,),
    )

    # C5
    check_gradient(
        "C5 filter",
        params["c5"]["filters"],
        gradients["c5"]["filters"][0, 0, 2, 2],
        image, params, prototypes, label,
        (0, 0, 2, 2),
    )

    # F6
    check_gradient(
        "F6 weight",
        params["f6"]["weights"],
        gradients["f6"]["weights"][10, 20],
        image, params, prototypes, label,
        (10, 20),
    )

    print("All selected full-network gradient checks passed!")


if __name__ == "__main__":
    test_network_gradient_check()