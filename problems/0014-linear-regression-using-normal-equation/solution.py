import numpy as np
def linear_regression_normal_equation(X: list[list[float]], y: list[float]) -> list[float]:
    # Your code here, make sure to round
    X_new = np.array(X)
    y_new = np.array(y)
    w = np.linalg.inv(X_new.T @ X_new) @ X_new.T @ y_new
    return w