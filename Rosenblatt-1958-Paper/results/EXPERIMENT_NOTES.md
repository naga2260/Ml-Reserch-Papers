# Perceptron Experiments: Findings and Discussion

## Experiment A — Learning-rate sensitivity

**Research question:** How does the learning rate affect learning?

**Hypothesis:** A higher learning rate will reduce the number of epochs required for convergence.

**Controlled variables:** Dataset, example order, initial weights, bias, and epoch limit.

**Learning rates tested:** 0.01, 0.1, 1.0.

**Observations:**

- Learning rate 0.01: 6 epoch - too low
- Learning rate 0.1: 4 epoch - perfect
- Learning rate 1.0: 6 epcoh - too high

**Conclusion: low learning rate and high learning rate has incresed the number of epochs so we must use an ideal learning rate

## Experiment B — Linear separability

**Research question:** Can a single perceptron learn AND, OR, and XOR?

**Hypothesis:** The perceptron will converge on AND and OR but not on XOR.

**Observations:**

- AND accuracy and convergence: 1, True
- OR accuracy and convergence: 1, True
- XOR accuracy and convergence: 0.5, False

**Conclusion:** the perceptron has suceessfully converged AND,OR but it failed to converge XOR
## Experiment C — Custom implementation versus scikit-learn

**Research question:** Does a from-scratch implementation produce classifications comparable to a standard library implementation?

**Observations:**
AND: Both the custom implementation and sklearn successfully learned the AND function, achieving 1.0 accuracy with identical predictions ([0, 0, 0, 1]) and identical final weights ([0.2, 0.1]).

OR: Both models successfully solved the OR gate with 1.0 accuracy ([0, 1, 1, 1]). While their final predictions matched completely, their learned weights differed slightly ([0.1, 0.1] vs. [0.2, 0.2]), which is expected since multiple valid separating lines can solve a linearly separable dataset depending on stopping steps and update paths.

XOR: Both models failed to learn the non-linear XOR function, capping out at 0.5 accuracy. Because single perceptrons cannot separate XOR linearly, they failed to converge, resulting in differing non-functional weights ([-0.1, 0.0] vs. [0.0, 0.0]) and different fallback predictions.

Cases where predictions matched: AND and OR (both matched with True).

Differences in learned weights:

    AND weights matched precisely ([0.2, 0.1]).

    OR weights scaled differently ([0.1, 0.1] in custom vs. [0.2, 0.2] in sklearn) while still achieving the exact same classification result.

    XOR weights drifted to near-zero or suboptimal values because the perceptron training loop could not find a valid linear boundary.




## Limitations

- The experiments use only four Boolean input combinations.
- The dataset is deterministic and very small.
- Results depend on the implementation, training order, and stopping rules.
- The experiments demonstrate classical perceptron behavior, not a complete reproduction of every component of Rosenblatt's 1958 model.

`
