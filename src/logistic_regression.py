import numpy as np

def sigmoid(z):
    """
    Computes the sigmoid function.

    Parameters:
    z (numpy.ndarray): Input array.

    Returns:
    numpy.ndarray: Output after applying the sigmoid function.
    """
    return 1 / (1 + np.exp(-z))

def predict(X, weight, bias):
    """
    Predicts the output for given input features using logistic regression.

    Parameters:
    X (numpy.ndarray): Input features, shape (n_samples, n_features).
    weight (numpy.ndarray): Weights for the features, shape (n_features,).
    bias (float): Bias term.

    Returns:
    numpy.ndarray: Predicted probabilities, shape (n_samples,).
    """

    z = np.dot(X, weight) + bias
    predicted_probabilities = sigmoid(z)
    return predicted_probabilities

def compute_cost(X, y, weight, bias):
    """
    Computes the cost (log loss) for logistic regression.

    Parameters:
    X (numpy.ndarray): Input features, shape (n_samples, n_features).
    y (numpy.ndarray): True output values, shape (n_samples,).
    weight (numpy.ndarray): Weights for the features, shape (n_features,).
    
    bias (float): Bias term.
    Returns:
    float: Log loss cost.
    """

    y_pred = predict(X, weight, bias)
    # To avoid log(0) which is undefined, we add a small epsilon value to y_pred
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    # Cost function: J(w, b) = -1/n * sum(y * log(y_pred) + (1 - y) * log(1 - y_pred))
    # if y_pred is close to 1 and y is 1, then log(1-y_pred) will be log(0) which is close to 0 (low cost)
    # this penalizes confident wrong predictions more than incorrect "guesses"
    cost = -np.mean(y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred))
    return cost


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
    # dJ/dw = d/dw (-1/n * sum(y * log(y_pred) + (1 - y) * log(1 - y_pred)))
    # dJ/dw = 1/n * sum((y_pred - y) * x_i) = 1/n * X^T * (y_pred - y)
    dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
    # dJ/db = d/db (-1/n * sum(y * log(y_pred) + (1 - y) * log(1 - y_pred))) = 1/n * sum(y_pred - y)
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
        dw, db = compute_gradient(X, y, weight, bias)

        # Compute and store the cost for monitoring convergence
        cost = compute_cost(X, y, weight, bias)
        cost_history.append(cost)

        # Update weights and bias
        weight = weight -learning_rate * dw
        bias = bias -learning_rate * db

    return weight, bias, cost_history


def predict_classes(X, weight, bias, threshold=0.5):
    """
    Predicts the class labels for given input features using logistic regression.

    Parameters:
    X (numpy.ndarray): Input features, shape (n_samples, n_features).
    weight (numpy.ndarray): Weights for the features, shape (n_features,).
    bias (float): Bias term.
    threshold (float): Threshold for classifying probabilities into classes.

    Returns:
    numpy.ndarray: Predicted class labels, shape (n_samples,).
    """

    predicted_probabilities = predict(X, weight, bias)
    predicted_classes = (predicted_probabilities >= threshold).astype(int)
    return predicted_classes

def accuracy(y_true, y_pred):
    """
    Computes the accuracy of predictions.

    Parameters:
    y_true (numpy.ndarray): True output values, shape (n_samples,).
    y_pred (numpy.ndarray): Predicted class labels, shape (n_samples,).

    Returns:
    float: Accuracy score.
    """

    return np.mean(y_true == y_pred)