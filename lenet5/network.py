import numpy as np

from lenet_layers import (
    c1_forward,
    s2_forward,
    c3_forward,
    s4_forward,
    c5_forward,
    f6_forward,
    rbf_forward,
)

from lenet_layers import (
    c1_backward,
    s2_backward,
    c3_backward,
    s4_backward,
    c5_backward,
    f6_backward,
    rbf_backward,
)

def lenet_forward(image, params, prototypes):
    """
    Complete LeNet-5 forward pass.

    Args:
        image: (32, 32)
        params: initialized LeNet parameters
        prototypes: (10, 84)

    Returns:
        distances: (10,)
        cache: intermediate activations for backpropagation
    """

    assert image.shape == (32, 32)
    assert prototypes.shape == (10, 84)

    cache = {}

    # C1: 32x32 -> 6x28x28
    cache["input"] = image

    c1 = c1_forward(
        image,
        params["c1"]["filters"],
        params["c1"]["biases"],
    )
    cache["c1"] = c1

    # S2: 6x28x28 -> 6x14x14
    s2 = s2_forward(
        c1,
        params["s2"]["coefficients"],
        params["s2"]["biases"],
    )
    cache["s2"] = s2

    # C3: 6x14x14 -> 16x10x10
    c3 = c3_forward(
        s2,
        params["c3"]["filters"],
        params["c3"]["biases"],
    )
    cache["c3"] = c3

    # S4: 16x10x10 -> 16x5x5
    s4 = s4_forward(
        c3,
        params["s4"]["coefficients"],
        params["s4"]["biases"],
    )
    cache["s4"] = s4

    # C5: 16x5x5 -> 120
    c5 = c5_forward(
        s4,
        params["c5"]["filters"],
        params["c5"]["biases"],
    )
    cache["c5"] = c5

    # F6: 120 -> 84
    f6 = f6_forward(
        c5,
        params["f6"]["weights"],
        params["f6"]["biases"],
    )
    cache["f6"] = f6

    # RBF: 84 -> 10 distances
    distances = rbf_forward(f6, prototypes)

    cache["prototypes"] = prototypes

    assert distances.shape == (10,)
    assert np.all(np.isfinite(distances))

    return distances, cache


def lenet_backward(d_distances, params, cache):
    """
    Complete LeNet backward pass.

    Args:
        d_distances: (10,) gradient from the loss function
        params: initialized network parameters
        cache: intermediate activations from lenet_forward()

    Returns:
        input_gradient: gradient with respect to input image
        gradients: dictionary containing trainable parameter gradients
    """

    assert d_distances.shape == (10,)

    gradients = {}

    # 1. RBF -> F6
    d_f6 = rbf_backward(
        cache["f6"],
        cache["prototypes"],
        d_distances,
    )

    # 2. F6 -> C5
    d_c5, d_weights, d_biases = f6_backward(
        cache["c5"],
        params["f6"]["weights"],
        params["f6"]["biases"],
        d_f6,
    )

    gradients["f6"] = {
        "weights": d_weights,
        "biases": d_biases,
    }

    # 3. C5 -> S4
    d_s4, d_filters, d_biases = c5_backward(
        cache["s4"],
        params["c5"]["filters"],
        params["c5"]["biases"],
        d_c5,
    )

    gradients["c5"] = {
        "filters": d_filters,
        "biases": d_biases,
    }

    # 4. S4 -> C3
    d_c3, d_coefficients, d_biases = s4_backward(
        cache["c3"],
        params["s4"]["coefficients"],
        params["s4"]["biases"],
        d_s4,
    )

    gradients["s4"] = {
        "coefficients": d_coefficients,
        "biases": d_biases,
    }

    # 5. C3 -> S2
    d_s2, d_filters, d_biases = c3_backward(
        cache["s2"],
        params["c3"]["filters"],
        params["c3"]["biases"],
        d_c3,
    )

    gradients["c3"] = {
        "filters": d_filters,
        "biases": d_biases,
    }

    # 6. S2 -> C1
    d_c1, d_coefficients, d_biases = s2_backward(
        cache["c1"],
        params["s2"]["coefficients"],
        params["s2"]["biases"],
        d_s2,
    )

    gradients["s2"] = {
        "coefficients": d_coefficients,
        "biases": d_biases,
    }

    # 7. C1 -> Input
    d_input, d_filters, d_biases = c1_backward(
        cache["input"],
        params["c1"]["filters"],
        params["c1"]["biases"],
        d_c1,
    )

    gradients["c1"] = {
        "filters": d_filters,
        "biases": d_biases,
    }

    return d_input, gradients
