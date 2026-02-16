#!/usr/bin/env python3

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression 

class LinearRegr:
    def fit(self, X, Y):
        # wejscie:
        #  X = np.array, shape = (n, m)
        #  Y = np.array, shape = (n)
        # Znajduje theta minimalizujace kwadratowa funkcje kosztu L uzywajac wzoru.
        # Uwaga: przed zastosowaniem wzoru do X nalezy dopisac kolumne zlozona z jedynek.
        
        # Dodaj kolumnę jedynek do X
        n, m = X.shape
        X_z_1 = np.hstack((np.ones((n, 1)), X))
        
        # Wzór: theta = (X^T X)^(-1) X^T Y
        self.theta = np.linalg.inv(X_z_1.T @ X_z_1) @ X_z_1.T @ Y
        return self

    def predict(self, X):
        # wejscie:
        #  X = np.array, shape = (k, m)
        # zwraca:
        #  Y = wektor(f(X_1), ..., f(X_k))
        
        k, m = X.shape
        X_z_1 = np.hstack((np.ones((k, 1)), X))
        return X_z_1 @ self.theta


def test_RegressionInOneDim():
    X = np.array([1,3,2,5]).reshape((4,1))
    Y = np.array([2,5,3,8])
    a = np.array([1,2,10]).reshape((3,1))
    expected = LinearRegression().fit(X, Y).predict(a)
    actual = LinearRegr().fit(X, Y).predict(a)
    assert list(actual) == pytest.approx(list(expected))

def test_RegressionInThreeDim():
    X = np.array([1,2,3,5,4,5,4,3,3,3,2,5]).reshape((4,3))
    Y = np.array([2,5,3,8])
    a = np.array([1,0,0, 0,1,0, 0,0,1, 2,5,7, -2,0,3]).reshape((5,3))
    expected = LinearRegression().fit(X, Y).predict(a)
    actual = LinearRegr().fit(X, Y).predict(a)
    assert list(actual) == pytest.approx(list(expected))

test_RegressionInOneDim()
test_RegressionInThreeDim()

import numpy as np
import pytest
from sklearn.linear_model import Ridge

class RidgeRegr:
    def __init__(self, alpha=0.0, c=0.01, max_iter=10000):
        self.alpha = alpha 
        self.c = c
        self.max_iter = max_iter

    def fit(self, X, Y):
        n, m = X.shape
        # Dodaj kolumnę jedynek 
        X_z_1 = np.hstack([np.ones((n, 1)), X])
        self.theta = np.zeros(m + 1)

        for _ in range(self.max_iter):
            y_pred = X_z_1 @ self.theta
            roznica = Y - y_pred  # (y_i - ŷ_i)

            # Gradient zgodny z wzorem: -sum(roznica * X_z_1[:, j])
            grad = np.zeros_like(self.theta)
            for j in range(m + 1):
                if j == 0:
                    grad[j] = -np.sum(roznica * X_z_1[:, j])  # Theta zero bez tego dodatku(bo we wzorze była suma od 1)
                else:
                    grad[j] = -np.sum(roznica * X_z_1[:, j]) + self.alpha * self.theta[j]

            # Aktualizacja
            self.theta -= self.c * grad

        return self

    def predict(self, X):
        X_z_1 = np.hstack([np.ones((X.shape[0], 1)), X])
        return X_z_1 @ self.theta


def test_RidgeRegressionInOneDim():
    X = np.array([1,3,2,5]).reshape((4,1))
    Y = np.array([2,5, 3, 8])
    X_test = np.array([1,2,10]).reshape((3,1))
    alpha = 0.3
    expected = Ridge(alpha).fit(X, Y).predict(X_test)
    actual = RidgeRegr(alpha).fit(X, Y).predict(X_test)
    assert list(actual) == pytest.approx(list(expected), rel=1e-5)

def test_RidgeRegressionInThreeDim():
    X = np.array([1,2,3,5,4,5,4,3,3,3,2,5]).reshape((4,3))
    Y = np.array([2,5, 3, 8])
    X_test = np.array([1,0,0, 0,1,0, 0,0,1, 2,5,7, -2,0,3]).reshape((5,3))
    alpha = 0.4
    expected = Ridge(alpha).fit(X, Y).predict(X_test)
    actual = RidgeRegr(alpha).fit(X, Y).predict(X_test)
    print(expected)
    print(actual)
    assert list(actual) == pytest.approx(list(expected), rel=1e-3)

test_RidgeRegressionInOneDim()
test_RidgeRegressionInThreeDim()