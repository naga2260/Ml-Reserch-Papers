
import numpy as np

from initialization import initialize_lenet
from optimizer import (
    initialize_gradient_buffers,
    accumulate_gradients,
    apply_gradients,
)


def test_optimizer():
    params = initialize_lenet(seed=42)

    buffers = initialize_gradient_buffers(params)

    # Create synthetic gradients matching every parameter.
    gradients = initialize_gradient_buffers(params)

    for layer in gradients:
        for name, value in gradients[layer].items():
            if isinstance(value, list):
                for array in value:
                    array.fill(2.0)
            else:
                value.fill(2.0)

    # Accumulate two identical samples.
    accumulate_gradients(buffers, gradients)
    accumulate_gradients(buffers, gradients)

    # Save original parameters for comparison.
    original = {
        layer: {
            name: (
                [array.copy() for array in value]
                if isinstance(value, list)
                else value.copy()
            )
            for name, value in layer_params.items()
        }
        for layer, layer_params in params.items()
    }

    learning_rate = 0.01
    batch_size = 2

    apply_gradients(
        params,
        buffers,
        learning_rate,
        batch_size,
    )

    # Each parameter should change by:
    # -learning_rate * (2 + 2) / batch_size
    expected_change = -learning_rate * 2.0

    for layer in params:
        for name, value in params[layer].items():
            if isinstance(value, list):
                for updated, before in zip(value, original[layer][name]):
                    assert np.allclose(
                        updated - before,
                        expected_change,
                    )
            else:
                assert np.allclose(
                    value - original[layer][name],
                    expected_change,
                )

    print("Gradient buffer initialization passed.")
    print("Gradient accumulation passed.")
    print("Parameter updates passed.")
    print("C3 list-based gradients passed.")
    print("All optimizer tests passed!")


if __name__ == "__main__":
    test_optimizer()
