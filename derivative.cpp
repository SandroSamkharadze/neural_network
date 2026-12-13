#include <iostream>

// Loss function: measures how far 2*w is from target 10
float get_loss(float w) {
    float pred = 2.0f * w;
    float target = 10.0f;
    float error = pred - target;
    return error * error; // Squared Error
}

int main() {
    float w = 0.0f;          // Initial guess
    float lr = 0.01f;        // Learning rate (how big of a step to take)
    float h = 0.0001f;       // Tiny offset for derivative

    for (int step = 0; step < 40; ++step) {
        float current_loss = get_loss(w);
        
        // Derivative formula: [f(w + h) - f(w)] / h
        float derivative = (get_loss(w + h) - current_loss) / h;
        
        // Move weight in opposite direction of slope to reduce loss
        w = w - (lr * derivative);
        
        std::cout << "Step " << step << " | w: " << w << " | Loss: " << current_loss << "\n";
    }
    return 0;
}
