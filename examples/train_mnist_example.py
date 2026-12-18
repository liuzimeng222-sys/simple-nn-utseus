"""
Example: Training a neural network on MNIST dataset.

This script demonstrates how to use the simple_nn_utseus package
to build and train a neural network on the MNIST dataset.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from simple_nn_utseus import (
    load_mnist_from_csv,
    Dense,
    ReLU,
    train_network,
    print_network_architecture,
    set_random_seed,
    predict
)


def main():
    """Main training function."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=50)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    root = Path(__file__).resolve().parent.parent
    # Set random seed for reproducibility
    set_random_seed(42)
    
    # Load MNIST data
    print("Loading MNIST data...")
    X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_from_csv(
        root / "mnist_train.csv",
        root / "mnist_test.csv",
        val_split=0.1
    )
    
    # Build network architecture
    network = [
        Dense(784, 128, learning_rate=0.1),  # Input: 784 (28x28 images)
        ReLU(),
        Dense(128, 64, learning_rate=0.1),
        ReLU(),
        Dense(64, 10, learning_rate=0.1)     # Output: 10 classes (0-9)
    ]
    
    # Print network structure
    print_network_architecture(network)
    
    # Train the network
    print("\nStarting training...")
    history = train_network(
        network=network,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        num_epochs=args.epochs
    )
    
    print("\nTraining complete!")
    accuracy = float(np.mean(predict(network, X_test) == y_test))
    result = {'seed': 42, 'epochs': args.epochs, 'architecture': [784,128,64,10],
              'learning_rate': 0.1, 'training_method': 'full-batch gradient descent',
              'train_rows': len(X_train), 'validation_rows': len(X_val),
              'test_rows': len(X_test), 'test_accuracy': accuracy, 'history': history}
    report = root / 'reports'
    report.mkdir(exist_ok=True)
    (report / 'mnist_metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'Held-out test accuracy: {accuracy:.4f}')


if __name__ == "__main__":
    main()
