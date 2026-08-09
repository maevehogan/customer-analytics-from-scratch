import numpy as np

def predict(X, weight, bias):
    """
    Predicts the output for given input features using linear regression.

    Parameters:
    X (numpy.ndarray): Input features, shape (n_samples, n_features).
    weight (numpy.ndarray): Weights for the features, shape (n_features,).
    bias (float): Bias term.

    Returns:
    numpy.ndarray: Predicted output, shape (n_samples,).
    """
    return np.dot(X, weight) + bias

def compute_cost(X, y, weight, bias):
    """
    Computes the Mean Squared Error (MSE) cost (sum of squared residuals) for linear regression.

    Parameters:
    X (numpy.ndarray): Input features, shape (n_samples, n_features).
    y (numpy.ndarray): True output values, shape (n_samples,).
    weight (numpy.ndarray): Weights for the features, shape (n_features,).
    bias (float): Bias term.

    Returns:
    float: Mean Squared Error cost.
    """
    n_samples = len(y)
    y_pred = predict(X, weight, bias)

    # multiplies by 1/(2n) to make the derivative simpler when computing gradients
    # Cost function: J(w, b) = 1/(2n) * sum((y_pred - y)^2)
    return (1 / (2 * n_samples)) * np.sum((y_pred - y) ** 2)

def compute_gradient(X, y, weight, bias):
    """
    Computes the gradients of the cost function with respect to weights and bias.

    Parameters:
    X (numpy.ndarray): Input features, shape (n_samples, n_features).
    y (numpy.ndarray): True output values, shape (n_samples,).
    weight (numpy.ndarray): Weights for the features, shape (n_features,).
    bias (float): Bias term.

    Returns:
    tuple: Gradients with respect to weights and bias.
    """
    n_samples = len(y)
    y_pred = predict(X, weight, bias)

    # gradient = (dJ/dw, dJ/db)
    # dJ/dw = d/dw ( 1/(2n) * sum((y_pred - y)^2) ) = ( 1/n * sum((w * x_i + b - y) * d/dw(w * x_i + b - y)) )
    # dJ/dw = (1 / n) * sum(y_pred - y) * x_i = (1 / n) * X^T * (y_pred - y)
    dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
    # dJ/db = d/db ( 1/(2n) * sum((y_pred - y)^2) ) = 1/n * sum(y_pred - y)
    db = (1 / n_samples) * np.sum(y_pred - y)

    return dw, db

def gradient_descent(X, y, weight, bias, learning_rate, n_iterations):
    """
    Performs gradient descent to optimize weights and bias.

    Parameters:
    X (numpy.ndarray): Input features, shape (n_samples, n_features).
    y (numpy.ndarray): True output values, shape (n_samples,).
    weight (numpy.ndarray): Initial weights for the features, shape (n_features,).
    bias (float): Initial bias term.
    learning_rate (float): Learning rate for gradient descent.
    n_iterations (int): Number of iterations for gradient descent.

    Returns:
    tuple: Optimized weights and bias.
    """
    cost_history = []

    for i in range(n_iterations):
        cost = compute_cost(X, y, weight, bias)
        cost_history.append(cost)
        
        dw, db = compute_gradient(X, y, weight, bias)
        weight = weight -learning_rate * dw
        bias = bias - learning_rate * db

    return weight, bias, cost_history

def r_squared(y_true, y_pred):
    """
    Computes the R-squared (coefficient of determination) metric.

    Parameters:
    y_true (numpy.ndarray): True output values, shape (n_samples,).
    y_pred (numpy.ndarray): Predicted output values, shape (n_samples,).

    Returns:
    float: R-squared value.
    """
    ss_total = np.sum((y_true - np.mean(y_true)) ** 2)
    ss_residual = np.sum((y_true - y_pred) ** 2)

    return 1 - (ss_residual / ss_total)