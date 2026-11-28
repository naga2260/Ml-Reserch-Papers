
import numpy as np

from lenet_layers import C3_CONNECTIONS


def initialize_weights(shape, fan_in, rng):
    """Initialize weights using a fan-in-based uniform distribution."""
    limit = np.sqrt(3.0 / fan_in)

    return rng.uniform(
        -limit,
        limit,
        size=shape,
    ).astype(np.float32)


def initialize_lenet(seed=42):
    """
    Initialize trainable parameters for the LeNet-5 architecture.

    Returns a dictionary containing parameters for C1, S2,
    C3, S4, C5, and F6.
    """

    rng = np.random.default_rng(seed)

    params = {}

    # C1: 6 filters, each 5x5
    params["c1"] = {
        "filters": initialize_weights((6, 5, 5), 25, rng),
        "biases": np.zeros(6, dtype=np.float32),
    }

    # S2: trainable subsampling parameters
    params["s2"] = {
        "coefficients": np.ones(6, dtype=np.float32),
        "biases": np.zeros(6, dtype=np.float32),
    }

    # C3: 16 output maps with partial connectivity
    params["c3"] = {
        "filters": [
            initialize_weights(
                (len(connections), 5, 5),
                len(connections) * 25,
                rng,
            )
            for connections in C3_CONNECTIONS
        ],
        "biases": np.zeros(16, dtype=np.float32),
    }

    # S4: trainable subsampling parameters
    params["s4"] = {
        "coefficients": np.ones(16, dtype=np.float32),
        "biases": np.zeros(16, dtype=np.float32),
    }

    # C5: 120 filters, each connected to all 16 S4 maps
    params["c5"] = {
        "filters": initialize_weights(
            (120, 16, 5, 5),
            16 * 5 * 5,
            rng,
        ),
        "biases": np.zeros(120, dtype=np.float32),
    }

    # F6: 120 inputs -> 84 outputs
    params["f6"] = {
        "weights": initialize_weights(
            (84, 120),
            120,
            rng,
        ),
        "biases": np.zeros(84, dtype=np.float32),
    }

    return params
