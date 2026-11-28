
import numpy as np

from initialization import initialize_lenet
from network import lenet_forward, lenet_backward
from losses import rbf_bootstrap_loss


def test_network_backward():

    rng = np.random.default_rng(42)

    params = initialize_lenet(seed=42)

    prototypes = rng.normal(
        0.0,
        0.1,
        size=(10, 84),
    ).astype(np.float32)

    image = rng.random(
        (32, 32),
        dtype=np.float32,
    )

    # Forward pass
    distances, cache = lenet_forward(
        image,
        params,
        prototypes,
    )

    # Loss and initial gradient
    loss, d_distances = rbf_bootstrap_loss(
        distances,
        label=3,
    )

    # Backward pass
    d_input, gradients = lenet_backward(
        d_distances,
        params,
        cache,
    )

    assert np.isfinite(loss)

    # Input gradient
    assert d_input.shape == (32, 32)
    assert np.all(np.isfinite(d_input))

    # C1
    assert gradients["c1"]["filters"].shape == (6, 5, 5)
    assert gradients["c1"]["biases"].shape == (6,)

    # S2
    assert gradients["s2"]["coefficients"].shape == (6,)
    assert gradients["s2"]["biases"].shape == (6,)

    # C3
    assert len(gradients["c3"]["filters"]) == 16

    for i, grad in enumerate(gradients["c3"]["filters"]):
        assert grad.shape == params["c3"]["filters"][i].shape
        assert np.all(np.isfinite(grad))

    assert gradients["c3"]["biases"].shape == (16,)

    # S4
    assert gradients["s4"]["coefficients"].shape == (16,)
    assert gradients["s4"]["biases"].shape == (16,)

    # C5
    assert gradients["c5"]["filters"].shape == (120, 16, 5, 5)
    assert gradients["c5"]["biases"].shape == (120,)

    # F6
    assert gradients["f6"]["weights"].shape == (84, 120)
    assert gradients["f6"]["biases"].shape == (84,)

    # Check all gradients are finite.
    for layer_name, layer_grads in gradients.items():

        for parameter_name, gradient in layer_grads.items():

            if isinstance(gradient, list):
                for item in gradient:
                    assert np.all(np.isfinite(item))
            else:
                assert np.all(np.isfinite(gradient))

    print("Loss:", loss)
    print("Input gradient:", d_input.shape)

    for layer_name, layer_grads in gradients.items():
        print(f"\n{layer_name} gradients:")

        for parameter_name, gradient in layer_grads.items():
            print(f"  {parameter_name}: ", end="")

            if isinstance(gradient, list):
                print([item.shape for item in gradient])
            else:
                print(gradient.shape)

    print("\nFull network backward test passed!")


if __name__ == "__main__":
    test_network_backward()
