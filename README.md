# Neural Network from Scratch - MNIST Digit Classification

A 2-layer neural network implementation for classifying handwritten digits (0-9) from the MNIST dataset.

## Project Overview

This project implements a neural network **from scratch** using NumPy, without using any deep learning frameworks. It demonstrates core ML concepts:
- Forward propagation with ReLU and Softmax activations
- Backpropagation for gradient computation
- Gradient descent optimization
- Loss tracking and visualization

## Architecture

**Network Structure:**
- Input Layer: 784 neurons (28×28 pixel images)
- Hidden Layer: 10 neurons with ReLU activation
- Output Layer: 10 neurons with Softmax activation (digits 0-9)


## Results

After 500 iterations with learning rate 0.1:

| Metric | Value |
|--------|-------|
| Training Accuracy | ~95-97% |
| Dev Set Accuracy | ~94-96% |
| Final Loss | ~0.15-0.20 |

**Training visualization shows:**
- Loss decreasing smoothly (convergence)
- Accuracy improving over time
- No major overfitting

## How It Works

### Forward Pass
1. Input X → Hidden layer: `Z1 = W1·X + b1`
2. Apply ReLU: `A1 = max(0, Z1)`
3. Output layer: `Z2 = W2·A1 + b2`
4. Apply Softmax: `A2 = softmax(Z2)`

### Backward Pass
1. Compute output layer gradients using cross-entropy loss
2. Backpropagate error to hidden layer
3. Update weights using gradient descent: `W = W - α·dW`

### Loss Function
Cross-entropy loss measures prediction error:
```
Loss = -1/m × Σ(Y·log(A2))
```


## Key Functions

| Function | Purpose |
|----------|---------|
| `init_params()` | Initialize weights randomly |
| `forward_prop()` | Compute predictions (forward pass) |
| `back_prop()` | Compute gradients (backward pass) |
| `gradient_descent()` | Train the model |
| `compute_loss()` | Calculate cross-entropy loss |
| `get_accuracy()` | Evaluate model performance |
| `make_predictions()` | Predict on new data |

## Observations

- Loss decreases smoothly, indicating proper learning
- Training accuracy plateaus around 95-97%
- Some digits are harder to classify (e.g., 4 vs 9)
- Model reaches reasonable accuracy without any framework


## Author

Harsh (Harshvardhan)

## Dataset

MNIST - Modified National Institute of Standards and Technology database
- 70,000 images of handwritten digits (28×28 pixels)
- 10 classes (digits 0-9)
- Widely used for training and testing ML models