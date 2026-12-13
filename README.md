# Neural Network and Derivative Demos

A small C++ project created for a university assignment. It demonstrates basic neural-network forward propagation and backpropagation, alongside a numerical derivative and gradient-descent example.

## Examples

- `neural_layer.cpp` implements a compact dense (fully connected) neural network. It includes matrix operations, ReLU activation, He weight initialization, forward propagation, backpropagation, and mean squared error (MSE) loss.
- `derivative.cpp` demonstrates numerical differentiation and gradient descent by finding the weight that minimizes `(2w - 10)^2`.

These examples use only the C++ standard library; no additional framework or package installation is required.

## Build and run

You need a C++ compiler such as `g++`.

```bash
g++ -std=c++17 -Wall -Wextra derivative.cpp -o derivative
./derivative
```

```bash
g++ -std=c++17 -Wall -Wextra neural_layer.cpp -o neural_layer
./neural_layer
```
