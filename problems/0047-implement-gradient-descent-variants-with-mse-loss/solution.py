import numpy as np

def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights
    """
    # Your code here
    m, n = X.shape
    if method == 'batch':
        i = 0 
        while i < n_epochs:
            grad = 2*X.T @ (X@weights - y) / m
            weights = weights - learning_rate*grad
            i += 1
    elif method == 'stochastic':
        i = 0 
        while i < n_epochs:
            j = 0
            while j < m:
                grad = 2* X[j] * (X[j]@weights - y[j])
                weights = weights - learning_rate*grad
                j += 1
            i += 1
    elif method == 'mini_batch':
        i = 0 
        while i < n_epochs:
            j = 0
            while j < m:
                grad = 2*X[j:j+batch_size].T @ (X[j:j+batch_size]@weights - y[j:j+batch_size]) / len(X[j:j + batch_size])
                weights = weights - learning_rate*grad
                j += batch_size
            i += 1

    return weights
