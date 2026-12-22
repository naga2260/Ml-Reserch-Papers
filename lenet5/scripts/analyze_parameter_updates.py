
import numpy as np

from initialization import initialize_lenet
from checkpoint import load_checkpoint


SEED = 42
CHECKPOINT = "results/checkpoints/map_j_160.npz"


def collect_arrays(value, prefix=""):

    arrays = {}

    if isinstance(value, dict):
        for key, item in value.items():
            name = f"{prefix}.{key}" if prefix else key
            arrays.update(collect_arrays(item, name))

    elif isinstance(value, list):
        for index, item in enumerate(value):
            name = f"{prefix}[{index}]"
            arrays.update(collect_arrays(item, name))

    elif isinstance(value, np.ndarray):
        arrays[prefix] = value

    return arrays


def main():

    initial_params = initialize_lenet(seed=SEED)

    trained_params, _, epoch, val_loss = load_checkpoint(
        CHECKPOINT,
        initialize_lenet(seed=SEED),
    )

    initial_arrays = collect_arrays(initial_params)
    trained_arrays = collect_arrays(trained_params)

    print("\nPARAMETER UPDATE ANALYSIS")
    print("=" * 75)
    print(f"Checkpoint epoch: {epoch}")
    print(f"Validation MAP loss: {val_loss:.6f}")

    total_initial_norm = 0.0
    total_update_norm = 0.0

    for name in initial_arrays:

        initial = initial_arrays[name].astype(np.float64)
        trained = trained_arrays[name].astype(np.float64)

        update = trained - initial

        initial_norm = np.linalg.norm(initial)
        update_norm = np.linalg.norm(update)

        relative_update = (
            update_norm / initial_norm
            if initial_norm > 0 else 0.0
        )

        total_initial_norm += initial_norm ** 2
        total_update_norm += update_norm ** 2

        print(f"\n{name}")
        print(f"  Initial norm: {initial_norm:.8e}")
        print(f"  Update norm:  {update_norm:.8e}")
        print(f"  Max change:   {np.max(np.abs(update)):.8e}")
        print(f"  Relative change: {relative_update:.8e}")

    total_initial_norm = np.sqrt(total_initial_norm)
    total_update_norm = np.sqrt(total_update_norm)

    print("\n" + "=" * 75)
    print("OVERALL PARAMETER MOVEMENT")
    print(f"Initial parameter norm: {total_initial_norm:.8e}")
    print(f"Total update norm:      {total_update_norm:.8e}")
    print(
        "Relative update:       "
        f"{total_update_norm / total_initial_norm:.8e}"
    )


if __name__ == "__main__":
    main()
