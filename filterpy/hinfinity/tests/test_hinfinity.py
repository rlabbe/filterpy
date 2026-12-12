# -*- coding: utf-8 -*-
"""Copyright 2014 Roger R Labbe Jr.

filterpy library.
http://github.com/rlabbe/filterpy

Documentation at:
https://filterpy.readthedocs.org

Supporting book at:
https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python

This is licensed under an MIT license. See the readme.MD file
for more information.
"""

from __future__ import (absolute_import, division, print_function,
                        unicode_literals)

import numpy as np
from numpy import array
import matplotlib.pyplot as plt
from filterpy.hinfinity import HInfinityFilter
from filterpy.kalman import KalmanFilter




def test_Hinfinity():
    dt = 0.1
    f = HInfinityFilter(2, 1, gamma=.4)

    f.F = array([[1., dt],
                 [0., 1.]])

    f.H = array([[0., 1.]])
    f.x = array([[0., 0.]]).T
    #f.G = array([[dt**2 / 2, dt]]).T

    f.P = 0.01
    f.W = array([[0.0003, 0.005],
                 [0.0050, 0.100]])/ 1000

    f.V = 0.01
    f.Q = 0.01

    xs = []
    vs = []

    for i in range(1,40):
        f.update (5)
        print(f.x.T)
        xs.append(f.x[0,0])
        vs.append(f.x[1,0])
        f.predict()

    plt.subplot(211)
    plt.plot(xs)
    plt.subplot(212)
    plt.plot(vs)

def test_against_reference_equations():
    """ Compare with the game theory H-Infinity filter of Simon,
    "Optimal State Estimation", eq. (11.89):

        L = (I - theta*S*P + H'V^-1 H P)^-1
        K = P L H' V^-1
        x <- F x + F K (z - H x)
        P <- F P L F' + W

    With theta = 0 it is the Kalman filter."""

    dt = 0.5
    F = np.array([[1., dt], [0., 1.]])
    H = np.array([[1., 0.]])
    W = np.diag([.01, .02])
    V = np.array([[.5]])
    S = np.eye(2)

    for gamma in (0., .01):
        f = HInfinityFilter(2, 1, gamma=gamma)
        f.F = F.copy()
        f.H = H.copy()
        f.W = W.copy()
        f.V = V.copy()
        f.Q = S.copy()
        f.P = np.eye(2) * 2.
        f.x = np.zeros((2, 1))

        kf = KalmanFilter(2, 1)
        kf.F, kf.H, kf.Q, kf.R = F, H, W, V
        kf.P = np.eye(2) * 2.

        x = np.zeros((2, 1))
        P = np.eye(2) * 2.
        for i in range(20):
            z = np.array([[i + np.sin(i)]])

            VI = np.linalg.inv(V)
            L = np.linalg.inv(np.eye(2) - gamma*S.dot(P) + H.T.dot(VI).dot(H).dot(P))
            K = P.dot(L).dot(H.T).dot(VI)
            x = F.dot(x) + F.dot(K).dot(z - H.dot(x))
            P = F.dot(P).dot(L).dot(F.T) + W

            f.update(z)
            f.predict()
            assert np.allclose(f.x, x)
            assert np.allclose(f.P, P)

            if gamma == 0.:
                kf.update(z)
                kf.predict()
                assert np.allclose(f.x, kf.x)
                assert np.allclose(f.P, kf.P)


if __name__ == "__main__":
    test_Hinfinity()
    test_against_reference_equations()