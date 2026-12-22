# LeNet-5 Reproduction --- Development Progress Report

**Project:** `lenet5`\
**Working directory:** `~/Ml-Reserch-Papers/lenet5`\
**Reference paper:** Yann LeCun et al., *Gradient-Based Learning Applied
to Document Recognition* (1998)\
**Status:** Layer implementations and selected gradient checks
completed; full network integration and training loop not yet started.

------------------------------------------------------------------------

## 1. Project objective

The goal is to build an educational NumPy-based reproduction of the
original LeNet-5 architecture, understanding and testing each operation
before integrating the complete network.

The implementation follows the important architectural ideas of the
original model:

-   32 × 32 single-channel input.
-   C1 convolution with six feature maps.
-   S2 trainable subsampling.
-   C3 convolution with the original partial connectivity pattern.
-   S4 trainable subsampling.
-   C5 layer with 120 outputs.
-   F6 fully connected layer with 84 units.
-   Ten RBF-style output units rather than a conventional softmax layer.
-   Scaled hyperbolic tangent activation in the implemented hidden
    layers.

This is an educational implementation of the architecture and its layer
mechanics. It is not yet a reproduction of the paper's complete
document-recognition system or all of its experimental procedures.

## 2. Development environment and project structure

The project is developed in Python with NumPy. Tests are run from the
project root using `uv`:

``` bash
uv run python -m tests.test_<module>
```

Relevant project files created or used so far:

``` text
lenet5/
├── data/
│   └── raw/
│       └── mnist/
├── results/
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py
│   ├── test_convolution.py
│   ├── test_convolution_backward.py
│   ├── test_gradient_check.py
│   ├── test_c1.py
│   ├── test_s2.py
│   ├── test_s2_backward.py
│   ├── test_s2_gradient_check.py
│   ├── test_c3.py
│   ├── test_c3_backward.py
│   ├── test_c3_gradient_check.py
│   ├── test_s4.py
│   ├── test_c5.py
│   ├── test_c5_gradient_check.py
│   ├── test_f6.py
│   ├── test_f6_gradient_check.py
│   ├── test_rbf.py
│   └── test_rbf_gradient_check.py
├── data_loader.py
├── preprocessing.py
├── convolution.py
├── lenet_layers.py
├── main.py
├── pyproject.toml
└── README.md
```

The exact contents of every file may evolve as the implementation is
integrated.

## 3. Dataset loading and preprocessing

### 3.1 MNIST data loader

Implemented `data_loader.py` to download and parse the four MNIST IDX
gzip files:

-   Training images
-   Training labels
-   Test images
-   Test labels

The loader uses Python's standard `gzip`, `struct`, and `urllib`
modules, together with NumPy.

**Validation results:**

  Dataset component                 Shape
  ------------------- -------------------
  Training images       `(60000, 28, 28)`
  Training labels              `(60000,)`
  Test images           `(10000, 28, 28)`
  Test labels                  `(10000,)`

Additional checks confirmed:

-   Image dtype: `uint8`
-   Pixel range: 0--255
-   First training label: 5

### 3.2 Image preprocessing

Implemented `preprocessing.py`.

Image preprocessing performs:

1.  Convert pixel values to `float32`.
2.  Normalize values from `[0, 255]` to `[0, 1]`.
3.  Add two zero-padding pixels around each side, changing 28 × 28 to 32
    × 32.
4.  Add the channel dimension, changing the batch shape to
    `(N, 1, 32, 32)`.

Labels are converted to `int64`.

**Validation:** A small synthetic batch was used to check the output
shape, dtype, value range, and location of a known center pixel. The
test passed.

**Implementation note:** This is a practical MNIST preprocessing
pipeline for the project. It should not be described as an exact
reproduction of every preprocessing detail used in the original paper.

## 4. Shared activation function

Implemented the scaled hyperbolic tangent activation in
`lenet_layers.py`:

``` python
def scaled_tanh(x):
    return 1.7159 * np.tanh((2.0 / 3.0) * x)
```

Its derivative is:

``` python
def scaled_tanh_derivative(x):
    t = np.tanh((2.0 / 3.0) * x)
    return 1.7159 * (2.0 / 3.0) * (1.0 - t**2)
```

The derivative is evaluated using the pre-activation value `x`.

## 5. Convolution primitive

Implemented `conv2d` in `convolution.py`.

**Input conventions:**

-   Image: `(H, W)`
-   Filters: `(number_of_filters, kernel_height, kernel_width)`
-   Biases: `(number_of_filters,)`
-   Valid convolution-style output with stride 1 and no padding.

The operation is technically cross-correlation: the kernel is not
flipped. This is the common convention used in CNN implementations.

Implemented `conv2d_backward`, which computes:

-   Gradient with respect to the input image.
-   Gradient with respect to each filter.
-   Gradient with respect to each bias.

**Forward test:** An all-ones 32 × 32 image and a 5 × 5 all-ones filter
produced an output of shape `(1, 28, 28)` with every output equal to 25.

**Backward test:** Shape checks passed. With an all-ones upstream
gradient over a 4 × 4 output, the bias gradient was 16.

**Numerical gradient check:** Central finite differences were compared
with analytical gradients.

  Parameter       Maximum absolute difference
  ------------- -----------------------------
  Input image                    `0.00007147`
  Filter                         `0.00006998`
  Bias                           `0.00002527`

All checks passed.

## 6. Layer-by-layer implementation and validation

### 6.1 C1 --- First convolution layer

**Architecture:**

-   Input: `(1, 32, 32)`; the layer operation receives the single image
    as `(32, 32)`.
-   Six filters, each 5 × 5.
-   Six biases.
-   Output: `(6, 28, 28)`.
-   Parameter count: `6 × 25 + 6 = 156`.

Implemented `c1_forward` using the shared `conv2d` primitive followed by
scaled tanh.

**Test method:** Used one preprocessed MNIST image and six seeded random
filters with zero biases. Checked input, filter, and output shapes and
inspected the activation range.

**Observed output:**

-   Output shape: `(6, 28, 28)`
-   Activation minimum: approximately `-0.215544`
-   Activation maximum: approximately `0.203179`

C1 forward test passed. A dedicated C1 backward function has not yet
been implemented; the shared convolution backward primitive has been
tested independently.

### 6.2 S2 --- Trainable subsampling layer

**Architecture:**

-   Input: `(6, 28, 28)`.
-   Each feature map is divided into non-overlapping 2 × 2 blocks.
-   Each block is summed, multiplied by a trainable coefficient for that
    map, shifted by a trainable bias, and passed through scaled tanh.
-   Output: `(6, 14, 14)`.
-   Parameters: one coefficient and one bias per map, for 12 total.

Implemented `s2_forward` and `s2_backward`.

**Forward test:** Checked the output shape and activation range.

-   Output shape: `(6, 14, 14)`
-   Minimum activation: approximately `-0.204355`
-   Maximum activation: approximately `0.159063`

**Backward test:** Checked gradients for the input feature maps,
coefficients, and biases.

**Numerical gradient check:**

  Parameter              Maximum absolute difference
  -------------------- -----------------------------
  Input feature maps                    `0.00001860`
  Coefficients                          `0.00042605`
  Biases                                `0.00001854`

All checks passed.

### 6.3 C3 --- Partially connected convolution layer

**Architecture:**

-   Input: `(6, 14, 14)`.
-   Output: 16 feature maps of shape `(10, 10)`.
-   Uses the original LeNet-5 partial connectivity pattern rather than
    connecting every output map to all six input maps.
-   There are 60 input-map-to-output-map connections.
-   Each connection has a 5 × 5 kernel.
-   Parameter count: `60 × 25 + 16 = 1516`.

Implemented `C3_CONNECTIONS`, `c3_forward`, and `c3_backward`.

Each output map is calculated by convolving only the input maps listed
for that output map, summing the results, adding its bias, and applying
scaled tanh.

An initial implementation passed a stack of input maps to a primitive
expecting a 2D image. This caused a dimensionality error. It was
corrected by applying the convolution separately to each connected 2D
input map and accumulating the results.

**Forward test results:**

-   Output shape: `(16, 10, 10)`
-   Number of connections: 60
-   Kernel parameters: 1500
-   Bias parameters: 16
-   Total: 1516

**Backward test:** Verified the input gradient shape `(6, 14, 14)`, 16
filter-gradient arrays, and bias-gradient shape `(16,)`.

**Numerical gradient check:**

  Checked parameter                        Maximum absolute difference
  --------------------- ----------------------------------------------
  S2 input                                                `0.00001428`
  Selected C3 filters     Largest observed: approximately `0.00100708`
  Biases                                                  `0.00030518`

All selected checks passed with the test's configured tolerances.

### 6.4 S4 --- Second trainable subsampling layer

**Architecture:**

-   Input: `(16, 10, 10)`.
-   Output: `(16, 5, 5)`.
-   One coefficient and one bias per feature map.
-   Total parameters: 32.

Implemented `s4_forward` and `s4_backward` as wrappers around the
already-tested S2 functions, with assertions for the expected C3 input
and gradient shapes.

**Test results:**

-   Input: `(16, 10, 10)`
-   Output: `(16, 5, 5)`
-   Input gradient: `(16, 10, 10)`
-   Coefficient gradient: `(16,)`
-   Bias gradient: `(16,)`
-   Parameter count: 32

Forward and backward shape tests passed. S4 uses the same tested
mathematical operation as S2.

### 6.5 C5 --- Final convolution layer

**Architecture:**

-   Input: `(16, 5, 5)`.
-   120 output units.
-   Each unit has a kernel covering the entire input volume:
    `(16, 5, 5)`.
-   Output: `(120,)`.
-   Parameters: `120 × 16 × 5 × 5 + 120 = 48120`.

Implemented `c5_forward` and `c5_backward`.

The forward implementation uses the convolution primitive on each input
map and accumulates the scalar results for each output unit. The scalar
is extracted from the primitive's `(1, 1, 1)` result. The backward
implementation computes the input, filter, and bias gradients directly
using the scalar upstream gradient for each output unit.

An early shape mismatch occurred because the convolution primitive
returned `(1, 1, 1)` while the accumulator was two-dimensional. This was
fixed by extracting `result[0, 0, 0]`. The test was also updated to
expect the chosen flat output shape `(120,)`.

**Forward/backward test results:**

-   Kernel shape: `(120, 16, 5, 5)`
-   Bias shape: `(120,)`
-   Output shape: `(120,)`
-   Input gradient: `(16, 5, 5)`
-   Filter gradients: `(120, 16, 5, 5)`
-   Bias gradients: `(120,)`
-   Total parameters: 48120

**Numerical gradient check:**

  Parameter               Maximum absolute difference
  --------------------- -----------------------------
  S4 input                               `0.00001101`
  Selected C5 filters                    `0.00002557`
  Selected C5 biases                     `0.00001764`

All checks passed.

### 6.6 F6 --- Fully connected layer

**Architecture:**

-   Input: 120 values from C5.
-   84 neurons.
-   Weight matrix: `(84, 120)`.
-   Bias vector: `(84,)`.
-   Output: `(84,)`.
-   Parameter count: `84 × 120 + 84 = 10164`.

Implemented `f6_forward` and `f6_backward`.

Forward computation uses the matrix product, adds biases, and applies
scaled tanh. Backward computation calculates gradients for the input,
weights, and biases.

**Forward/backward test results:**

-   C5 input: `(120,)`
-   F6 output: `(84,)`
-   Input gradient: `(120,)`
-   Weight gradient: `(84, 120)`
-   Bias gradient: `(84,)`
-   Total parameters: 10164

**Numerical gradient check:**

  Parameter               Maximum absolute difference
  --------------------- -----------------------------
  C5 input                               `0.00000348`
  Selected F6 weights                    `0.00000244`
  Selected F6 biases                     `0.00002646`

All checks passed.

### 6.7 RBF-style output layer --- Current implementation

**Current implementation:**

-   Input: 84 values from F6.
-   Ten prototype vectors, each with 84 values.
-   Prototype matrix shape: `(10, 84)`.
-   Output: ten squared Euclidean distances.
-   Predicted class: index of the smallest distance.

Implemented `rbf_forward` and `rbf_backward`. The current backward
function propagates the gradient into F6. The prototypes are treated as
fixed, so no prototype gradients are calculated.

**Forward/backward test results:**

-   F6 input: `(84,)`
-   Prototype matrix: `(10, 84)`
-   Output: `(10,)`
-   F6 gradient: `(84,)`
-   All output distances were non-negative.

**Numerical gradient check:**

The first check showed discrepancies caused by insufficient numerical
precision in the finite-difference calculation. The numerical loss was
then evaluated with `float64` inputs and a larger finite-difference
epsilon (`1e-2`), while retaining the analytical implementation.

  Checked F6 input index     Absolute difference
  ------------------------ ---------------------
  0                                 `0.00000404`
  20                                `0.00000027`
  50                                `0.00000335`
  83                                `0.00000030`

All selected RBF input-gradient checks passed.

**Important fidelity note:** This is currently a squared-distance
prototype classifier used to establish and test the RBF-style layer
mechanics. It is not yet a complete reproduction of the original LeNet-5
output layer and training procedure. The original paper describes fixed
7 × 12 character prototypes and a discriminative energy-based objective.
That objective and the exact original output behavior still need to be
studied and implemented before claiming faithful reproduction.

## 7. Testing methodology

The project has used three complementary levels of testing:

### A. Shape and parameter tests

These verify that each layer accepts the expected input dimensions and
returns the expected output and gradient dimensions. Parameter counts
are checked against the architecture.

### B. Controlled numerical tests

Small synthetic inputs, seeded random values, and simple all-ones inputs
are used to make behavior reproducible and easy to inspect.

### C. Finite-difference gradient checks

For selected input and parameter elements, the numerical derivative is
estimated by perturbing a value slightly in both directions:

``` python
numerical_gradient = (loss_plus - loss_minus) / (2 * epsilon)
```

This is compared with the analytical gradient returned by the backward
function. Selected checks have passed for the convolution primitive, S2,
C3, C5, F6, and the current RBF input gradient.

A gradient check on selected elements is strong evidence that the tested
derivatives are correct at those points; it does not prove every element
or every possible input is correct.

## 8. Current parameter-count summary

  Layer                                                                Parameters
  ------------------------- -----------------------------------------------------
  C1                                                                          156
  S2                                                                           12
  C3                                                                         1516
  S4                                                                           32
  C5                                                                        48120
  F6                                                                        10164
  **Hidden layers total**                                               **60000**
  RBF prototypes              840 fixed values in the current test implementation

The 840 prototype values are not currently counted as trainable
parameters. The exact original prototype construction and training
treatment must be finalized before presenting a definitive total for the
complete reproduced model.

## 9. Current status and work remaining

### Completed

-   MNIST download and IDX parsing.
-   MNIST preprocessing to `(N, 1, 32, 32)`.
-   Scaled tanh and derivative.
-   Convolution forward and backward primitives.
-   C1 forward.
-   S2 forward and backward.
-   C3 forward and backward with partial connectivity.
-   S4 forward and backward.
-   C5 forward and backward.
-   F6 forward and backward.
-   Current squared-distance RBF-style forward and backward operations.
-   Selected numerical gradient checks for the implemented backward
    operations.

### Not yet completed

1.  Verify the original paper's exact RBF output definition and
    discriminative training objective.
2.  Implement and test the original-style output objective.
3.  Decide and document which prototype values are fixed and how they
    are initialized.
4.  Implement a complete network forward pass from image to output.
5.  Implement full-network backpropagation, connecting all layer
    gradients.
6.  Add parameter initialization appropriate for the network.
7.  Implement the training loop and parameter updates.
8.  Add loss/accuracy tracking and validation.
9.  Train and evaluate on MNIST.
10. Record final accuracy, loss curves, runtime, and any deviations from
    the paper.

## 10. Reproducibility note

The tests use fixed NumPy random seeds where appropriate. The
development environment emits a `uv` warning when the shell's active
virtual environment differs from the project's `.venv`; `uv` reports
that it ignores the mismatched active environment and uses the project
environment. This warning has not prevented the tests from running.

------------------------------------------------------------------------

**Progress checkpoint:** All individual layer operations currently
implemented have passed their forward/backward shape tests, and the
selected gradient checks listed above have passed. The next task is to
establish the original RBF output objective accurately before
integrating and training the full network.


cat >> PROGRESS.md <<'EOF'

## 11. Full-network integration and gradient verification

### A. Full-network forward pass

Implemented `lenet_forward()` to connect all layers:

C1 -> S2 -> C3 -> S4 -> C5 -> F6 -> RBF

The forward pass returns the ten RBF squared-distance outputs and
a cache containing intermediate activations required for backpropagation.

Verified output dimensions:

- Input: `(32, 32)`
- C1: `(6, 28, 28)`
- S2: `(6, 14, 14)`
- C3: `(16, 10, 10)`
- S4: `(16, 5, 5)`
- C5: `(120,)`
- F6: `(84,)`
- RBF: `(10,)`

The full-network forward test passed.

### B. Full-network backward pass

Implemented `lenet_backward()` to propagate gradients through:

RBF -> F6 -> C5 -> S4 -> C3 -> S2 -> C1

The function returns the input gradient and parameter gradients
for all trainable layers.

Verified gradient dimensions for every layer, including the
partially connected C3 filter arrays.

The full-network backward test passed.

### C. Float32 and float64 support

Updated convolution and layer implementations to preserve the
appropriate computation dtype instead of forcing intermediate
arrays to float32.

The computation dtype is determined using NumPy's `result_type`
where necessary.

Added `tests/test_dtype_support.py` to verify forward and backward
passes using both float32 and float64 parameters, inputs, and
prototypes.

Results:

- float32 forward/backward: PASSED
- float64 forward/backward: PASSED

### D. Full-network numerical gradient verification

Updated `tests/test_network_gradient_check.py` to perform numerical
gradient checks using float64 throughout the network.

Test configuration:

- Random seed: 42
- Numerical differentiation: central finite differences
- Epsilon: 1e-5
- Relative tolerance: 1e-4
- Absolute tolerance: 1e-5
- Checked parameters: six selected elements across C1, S2, C3,
  S4, C5, and F6.

Results:

| Parameter | Analytical gradient | Numerical gradient | Absolute difference |
|---|---:|---:|---:|
| C1 filter | -1.6934703734 | -1.6934703730 | 4.18e-10 |
| S2 coefficient | 1.6746323219 | 1.6746323212 | 6.93e-10 |
| C3 filter | 4.6904054952 | 4.6904054784 | 1.68e-08 |
| S4 coefficient | 0.0790505766 | 0.0790505759 | 7.60e-10 |
| C5 filter | 0.2546809143 | 0.2546809156 | 1.35e-09 |
| F6 weight | 0.3214762311 | 0.3214762309 | 1.71e-10 |

All six selected gradient checks passed.

The maximum absolute difference was approximately 1.68e-08.

This provides strong evidence that the tested analytical gradients
and the connections between the network layers are correct for
the tested input and parameter values. It does not establish that
every gradient element has been exhaustively verified.

### E. Tests executed

The following tests passed:

- `tests.test_dtype_support`
- `tests.test_c3_gradient_check`
- `tests.test_network_forward`
- `tests.test_network_backward`
- `tests.test_network_gradient_check`

### F. Current limitations

The current RBF implementation calculates squared Euclidean
distances to ten prototype vectors.

The current bootstrap loss minimizes only the distance to the
correct-class prototype. It is a temporary objective for testing
gradient propagation, not a complete discriminative classification
objective.

The original paper's output-layer definition, prototype
construction, and training objective still need to be investigated
and implemented before claiming a faithful reproduction.

------------------------------------------------------------------------

**Progress checkpoint:** All implemented layers are connected in a
working full-network forward and backward pass. Float32 and float64
execution have been tested, and six selected full-network parameter
gradients passed float64 numerical verification.

**Next milestone:** Investigate and implement the appropriate
LeNet-5 RBF output objective before building the training loop.
EOF

### Completed

- MNIST download and IDX parsing.
- MNIST preprocessing to `(N, 1, 32, 32)`.
- Scaled tanh and derivative.
- Convolution forward and backward primitives.
- C1, S2, C3, S4, C5, and F6 forward/backward implementations.
- RBF-style squared-distance forward and input backward operations.
- Parameter initialization for the implemented network layers.
- Full-network forward pass.
- Full-network backward pass.
- Float32 and float64 dtype support.
- Individual layer and full-network shape tests.
- Selected individual-layer numerical gradient checks.
- Six selected full-network float64 numerical gradient checks.

### Not yet completed

1. Verify the original paper's exact RBF output definition and
   discriminative training objective.
2. Implement and test the appropriate output objective.
3. Finalize prototype construction and training treatment.
4. Implement and test the complete training loop and parameter updates.
5. Add loss and accuracy tracking and validation.
6. Train and evaluate on MNIST.
7. Record final accuracy, loss curves, runtime, and deviations from
   the original paper.

## MAP Loss: Full-Network Gradient Validation

Implemented the discriminative MAP objective from LeCun et al. (1998),
including the rubbish-class penalty term.

### Tests completed

- Tested the MAP loss independently using numerical finite differences.
- Verified gradients for all 10 digit-class distances.
- Integrated MAP loss with the complete LeNet-5 forward and backward passes.
- Used float64 and central finite differences (`epsilon=1e-5`).
- Constructed prototypes near the F6 output so digit classes compete
  meaningfully with the rubbish-class term.

### Full-network gradient check

| Layer | Result |
|---|---|
| C1 | PASSED |
| S2 | PASSED |
| C3 | PASSED |
| S4 | PASSED |
| C5 | PASSED |
| F6 | PASSED |

Initial MAP loss: 0.2784602842

Maximum absolute gradient difference among selected parameters:
approximately 1.35e-9.

### Current limitations

- The rubbish-class parameter `j=5.0` is provisional.
- Prototype construction is currently for gradient testing, not final
  training.
- RBF prototypes are still fixed; prototype-learning behaviour has not
  yet been implemented.

### Next step

Investigate the original paper's RBF prototype initialization,
prototype learning, and training procedure before implementing
the training loop.