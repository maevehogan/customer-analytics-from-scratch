import numpy as np

def initialize_centroids(X, k):
    """
    Randomly selects k data points from X as initial centroids.

    Parameters:
    X (numpy.ndarray): Input data, shape (n_samples, n_features).
    k (int): Number of clusters.

    Returns:
    numpy.ndarray: Initial centroids, shape (k, n_features).
    """
    random_indices = np.random.choice(X.shape[0], size=k, replace=False)
    return X[random_indices]

def assign_clusters(X, centroids):
    """
    Assigns each data point in X to the nearest centroid.

    Parameters:
    X (numpy.ndarray): Input data, shape (n_samples, n_features).
    centroids (numpy.ndarray): Current centroids, shape (k, n_features).

    Returns:
    numpy.ndarray: A matrix of distances from each data point to each centroid, shape (n_samples, k).
    """
    # Calculate the Euclidean distance from each data point to each centroid

    # np.newaxis adds a new axis to X, making it (n_samples, 1, n_features), allowing broadcasting with centroids (k, n_features)
    # this allows broadcasting to pair up "every point" with "every centroid" for distance calculation
    distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
    # distances will have shape (n_samples, k), where each entry distances[i, j] is the distance from data point i to centroid j
    return distances

def update_centroids(X, distances, centroids):
    """
    Updates centroids by calculating the mean of the data points assigned to each cluster.

    Parameters:
    X (numpy.ndarray): Input data, shape (n_samples, n_features).
    distances (numpy.ndarray): A matrix of distances from each data point to each centroid, shape (n_samples, k).
    centroids (numpy.ndarray): Current centroids, shape (k, n_features).
    
    Returns:
    numpy.ndarray: Updated centroids, shape (k, n_features).
    """
    # find the index of the closest centroid for each data point
    closest_centroids = np.argmin(distances, axis=1) # Find the index of the closest centroid for each data point

    # initialize an array to hold the new centroids
    new_centroids = np.zeros_like(centroids)

    # for each centroid, calculate the mean of the points assigned to it
    for k in range(centroids.shape[0]):
        # select the points assigned to the current centroid
        points_assigned = X[closest_centroids == k]
        if len(points_assigned) > 0:
            new_centroids[k] = np.mean(points_assigned, axis=0)
        else:
            # If no points are assigned to this centroid, keep it unchanged
            new_centroids[k] = centroids[k]
    return new_centroids

def compute_inertia(X, centroids, distances):
    """
    Computes the inertia (sum of squared distances to the nearest centroid).

    Parameters:
    X (numpy.ndarray): Input data, shape (n_samples, n_features).
    centroids (numpy.ndarray): Current centroids, shape (k, n_features).
    distances (numpy.ndarray): A matrix of distances from each data point to each centroid, shape (n_samples, k).

    Returns:
    float: Inertia value.
    """
    # find the index of the closest centroid for each data point
    closest_centroids = np.argmin(distances, axis=1) # shape (n_samples,)
    # compute the inertia as the sum of squared distances from each data point to its closest centroid
    inertia = np.sum((X - centroids[closest_centroids]) ** 2)
    return inertia

def k_means(X, k, n_iterations=100):
    """
    Performs K-means clustering on the input data.

    Parameters:
    X (numpy.ndarray): Input data, shape (n_samples, n_features).
    k (int): Number of clusters.
    n_iterations (int): Number of iterations for the algorithm.

    Returns:
    tuple: Final centroids, cluster assignments, and inertia value.
    """
    centroids = initialize_centroids(X, k)

    for _ in range(n_iterations):
        distances = assign_clusters(X, centroids)
        centroids = update_centroids(X, distances, centroids)

    distances = assign_clusters(X, centroids) # sync distances with final centroids

    inertia = compute_inertia(X, centroids, distances)
    cluster_assignments = np.argmin(distances, axis=1)

    return centroids, cluster_assignments, inertia
