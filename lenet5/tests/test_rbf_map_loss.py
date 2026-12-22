
import numpy as np

from losses import rbf_map_loss


def numerical_gradient(
    distances,
    label,
    index,
    j=5.0,
    epsilon=1e-5,
):
    original = distances[index].copy()

    distances[index] = original + epsilon
    loss_plus, _ = rbf_map_loss(distances, label, j)

    distances[index] = original - epsilon
    loss_minus, _ = rbf_map_loss(distances, label, j)

    distances[index] = original

    return (loss_plus - loss_minus) / (2.0 * epsilon)


def test_rbf_map_loss():
    distances = np.array(
        [2.5, 4.0, 1.2, 3.1, 5.0, 2.0, 6.0, 3.5, 4.2, 2.8],
        dtype=np.float64,
    )

    label = 2
    j = 5.0

    loss, analytical_gradients = rbf_map_loss(
        distances,
        label,
        j,
    )

    print("MAP loss:", loss)
    print("\nGradient checks:\n")

    for index in range(len(distances)):
        numerical = numerical_gradient(
            distances,
            label,
            index,
            j,
        )

        analytical = analytical_gradients[index]

        difference = abs(analytical - numerical)

        print(
            f"Class {index}: "
            f"analytical={analytical:.10f}, "
            f"numerical={numerical:.10f}, "
            f"difference={difference:.10e}"
        )

        assert np.isclose(
            analytical,
            numerical,
            rtol=1e-4,
            atol=1e-5,
        ), f"Gradient check failed for class {index}"

    print("\nAll MAP loss gradient checks passed!")


if __name__ == "__main__":
    test_rbf_map_loss()
