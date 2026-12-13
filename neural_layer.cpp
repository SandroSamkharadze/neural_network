#include <iostream>
#include <vector>
#include <string>
#include <stdexcept>
#include <cassert>
#include <random>
#include <cmath>

// ============================================================================
// 1. Core Matrix Class
// ============================================================================
class Matrix {
public:
    size_t rows;
    size_t cols;
    std::vector<float> data;

    Matrix(size_t r, size_t c, float initial_val = 0.0f)
        : rows{r}, cols{c}, data(r * c, initial_val) {}

    // Element access operator (row-major flat indexing)
    float& operator()(size_t r, size_t c) {
        return data[r * cols + c];
    }

    const float& operator()(size_t r, size_t c) const {
        return data[r * cols + c];
    }

    // Cache-conscious matrix multiplication (i-k-j loop order)
    Matrix matmul(const Matrix& B) const {
        assert(cols == B.rows && "Dimension mismatch: inner dimensions must match!");

        Matrix result(rows, B.cols, 0.0f);
        for (size_t i = 0; i < rows; ++i) {
            for (size_t k = 0; k < cols; ++k) {
                float temp = (*this)(i, k);
                for (size_t j = 0; j < B.cols; ++j) {
                    result(i, j) += temp * B(k, j);
                }
            }
        }
        return result;
    }

    // Returns a new transposed Matrix (W^T)
Matrix transpose() const {
    Matrix result(cols, rows); // Dimensions swap: (R x C) -> (C x R)
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            result(c, r) = (*this)(r, c); // Map (r, c) to (c, r)
        }
    }
    return result;
}

    // Adds a 1xN bias vector to every row in-place
    void add_bias(const Matrix& b) {
        assert(b.rows == 1 && "Bias must be a 1xN row vector!");
        assert(b.cols == cols && "Bias column count must match matrix column count!");

        for (size_t i = 0; i < rows; ++i) {
            for (size_t j = 0; j < cols; ++j) {
                (*this)(i, j) += b(0, j);
            }
        }
    }

    // Rectified Linear Unit activation (ReLU)
    Matrix relu() const {
        Matrix result = *this;
        for (float& val : result.data) {
            if (val < 0.0f) {
                val = 0.0f;
            }
        }
        return result;
    }

    // Print utility
    void print() const {
        for (size_t i = 0; i < rows; ++i) {
            std::cout << "[ ";
            for (size_t j = 0; j < cols; ++j) {
                std::cout << (*this)(i, j) << " ";
            }
            std::cout << "]\n";
        }
    }




// Element-wise subtraction: C = A - B
    Matrix operator-(const Matrix& B) const {
        assert(rows == B.rows && cols == B.cols && "Dimension mismatch in subtraction!");
        Matrix result(rows, cols);
        for (size_t i = 0; i < data.size(); ++i) {
            result.data[i] = data[i] - B.data[i];
        }
        return result;
    }

    // Element-wise (Hadamard) multiplication: C = A ⊙ B
    Matrix elementwise_mul(const Matrix& B) const {
        assert(rows == B.rows && cols == B.cols && "Dimension mismatch in Hadamard product!");
        Matrix result(rows, cols);
        for (size_t i = 0; i < data.size(); ++i) {
            result.data[i] = data[i] * B.data[i];
        }
        return result;
    }

    // Derivative of ReLU: 1.0f if z > 0, else 0.0f
    Matrix relu_derivative() const {
        Matrix result(rows, cols);
        for (size_t i = 0; i < data.size(); ++i) {
            result.data[i] = (data[i] > 0.0f) ? 1.0f : 0.0f;
        }
        return result;
    }

    // Sums gradients down all rows to compute a 1xN bias gradient (db)
    Matrix sum_rows() const {
        Matrix result(1, cols, 0.0f);
        for (size_t i = 0; i < rows; ++i) {
            for (size_t j = 0; j < cols; ++j) {
                result(0, j) += (*this)(i, j);
            }
        }
        return result;
    }
};

// ============================================================================
// 2. Dense Layer with He (Kaiming) Initialization
// ============================================================================
struct DenseLayer {
    Matrix weights;
    Matrix bias;

    // Cached states for backpropagation
    Matrix last_input; // Cached X (input to this layer)
    Matrix last_z;     // Cached Z = X * W + b (before ReLU)

    DenseLayer(size_t input_dim, size_t output_dim)
        : weights(input_dim, output_dim),
          bias(1, output_dim, 0.0f),
          last_input(1, input_dim),
          last_z(1, output_dim) {
        
        std::random_device rd;
        std::mt19937 gen(rd());
        float stddev = std::sqrt(2.0f / static_cast<float>(input_dim));
        std::normal_distribution<float> dist(0.0f, stddev);

        for (float& val : weights.data) {
            val = dist(gen);
        }
    }

    // Forward pass: Caches state for backpropagation
    Matrix forward(const Matrix& input) {
        last_input = input; // Cache X
        
        Matrix z = input.matmul(weights);
        z.add_bias(bias);
        last_z = z;         // Cache Z

        return z.relu();
    }

    // Backward pass: Computes gradients, updates weights, returns dX for preceding layer
    Matrix backward(const Matrix& dA, float learning_rate) {
        // 1. Compute dZ = dA ⊙ ReLU'(Z)
        Matrix dZ = dA.elementwise_mul(last_z.relu_derivative());

        // 2. Compute gradients: dW = Xᵀ · dZ
        Matrix dW = last_input.transpose().matmul(dZ);

        // 3. Compute bias gradient: db = sum(dZ across rows)
        Matrix db = dZ.sum_rows();

        // 4. Compute gradient for preceding layer: dX = dZ · Wᵀ
        Matrix dX = dZ.matmul(weights.transpose());

        // 5. Gradient Descent Step: W = W - lr * dW, b = b - lr * db
        for (size_t i = 0; i < weights.data.size(); ++i) {
            weights.data[i] -= learning_rate * dW.data[i];
        }
        for (size_t i = 0; i < bias.data.size(); ++i) {
            bias.data[i] -= learning_rate * db.data[i];
        }

        return dX; // Pass error gradient backward to previous layer
    }
};


// ============================================================================
// 3. Neural Network Container
// ============================================================================
class NeuralNetwork {
public:
    std::vector<DenseLayer> layers;

    NeuralNetwork() = default;

    void add_layer(const DenseLayer& layer) {
        layers.push_back(layer);
    }

    Matrix forward(const Matrix& input) {
        Matrix current = input;
        for (auto& layer : layers) {
            current = layer.forward(current); // Note: non-const forward to cache state
        }
        return current;
    }

    float train_step(const Matrix& input, const Matrix& target, float learning_rate) {
        // 1. Forward Pass
        Matrix prediction = forward(input);

        // 2. Compute Mean Squared Error (MSE) Loss: L = 0.5 * sum((pred - target)^2)
        Matrix error = prediction - target;
        float loss = 0.0f;
        for (float val : error.data) {
            loss += 0.5f * val * val;
        }

        // 3. Initial Gradient at Output: dA = prediction - target
        Matrix dA = error;

        // 4. Backward Pass (Iterate layers in REVERSE order)
        for (auto it = layers.rbegin(); it != layers.rend(); ++it) {
            dA = it->backward(dA, learning_rate);
        }

        return loss;
    }
};

// ============================================================================
// 4. Command-Line Entry Point
// ============================================================================
int main() {
    // Input: 3 features, Target: 2 features
    Matrix input(1, 3);
    input(0, 0) = 1.0f;
    input(0, 1) = 2.0f;
    input(0, 2) = -1.0f;

    Matrix target(1, 2);
    target(0, 0) = 0.5f;
    target(0, 1) = 1.5f;

    NeuralNetwork net;
    net.add_layer(DenseLayer(3, 4));
    net.add_layer(DenseLayer(4, 2));

    std::cout << "Initial Prediction:\n";
    net.forward(input).print();

    // Training Loop (100 Epochs)
    float learning_rate = 0.01f;
    for (int epoch = 1; epoch <= 100; ++epoch) {
        float loss = net.train_step(input, target, learning_rate);
        if (epoch % 20 == 0 || epoch == 1) {
            std::cout << "Epoch " << epoch << " | MSE Loss: " << loss << "\n";
        }
    }

    std::cout << "\nFinal Prediction (Target: [ 0.5 1.5 ]):\n";
    net.forward(input).print();

    return 0;
}
