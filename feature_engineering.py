import numpy as np

def add_engineered_features(X):
    X = X.copy()

    X["Temperature Difference"] = (X["Process temperature [K]"] - X["Air temperature [K]"])
    X["Overstrain"] = (X["Tool wear [min]"] * X["Torque [Nm]"])
    X["Mechanical Power"] = (X["Torque [Nm]"] * X["Rotational speed [rpm]"] * 2 * np.pi / 60)

    return X
