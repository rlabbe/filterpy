# -*- coding: utf-8 -*-
"""Copyright 2015 Roger R Labbe Jr.

FilterPy library.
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


import matplotlib.pyplot as plt
from numpy.random import randn
import numpy as np
from filterpy.memory import FadingMemoryFilter
from filterpy.gh import GHKFilter


def dotest_2d_data():
    """ tests having multidimensional data for x"""

    fm = FadingMemoryFilter(x0=np.array([[0.,2.],[0.,0.]]), dt=1, order=1, beta=.6)

    xs = [x for x in range(0,50)]

    for x in xs:
        data = [x+randn()*3, x+2+randn()*3]
        fm.update(data)
        plt.scatter(fm.x[0,0], fm.x[0,1], c = 'r')
        plt.scatter(data[0], data[1], c='b')



def dotest_1d(order, beta):
    fm = FadingMemoryFilter(x0=0, dt=1, order=order, beta=beta)

    xs = [x for x in range(0,50)]

    fxs = []
    for x in xs:
        data = x+randn()*3
        fm.update(data)
        plt.scatter(x, fm.x[0], c = 'r')
        fxs.append(fm.x[0])
        plt.scatter(x,data,c='b')

    plt.plot(fxs, c='r')


def test_ghk_formulation():
    beta = .6

    g = 1-beta**3
    h = 1.5*(1+beta)*(1-beta)**2
    k = 0.5*(1-beta)**3

    f1 = GHKFilter(0,0,0,1, g, h, k)
    f2 = FadingMemoryFilter(x0=0, dt=1, order=2, beta=beta)

    def fx(x):
        return .02*x**2 + 2*x - 3

    for i in range(1,100):
        z = fx(i)
        f1.update(z)
        f2.update(z)

        assert abs(f1.x-f2.x[0]) < 1.e-80



def test_variance_and_truncation_error():
    """ P must equal the steady state variance of the filter and e must
    equal the steady state error when tracking a polynomial of one order
    higher than the filter, for any dt."""
    from scipy.linalg import solve_discrete_lyapunov
    from filterpy.common import kinematic_state_transition

    for order in (0, 1, 2):
        for beta, dt in [(.6, 1.), (.8, .5), (.5, 2.)]:
            b = beta
            gains = [[1-b],
                     [1-b**2, (1-b)**2],
                     [1-b**3, 1.5*(1+b)*(1-b)**2, (1-b)**3]][order]
            K = np.array([gain / dt**i for i, gain in enumerate(gains)])
            n = order + 1
            F = kinematic_state_transition(order, dt)
            A = (np.eye(n) - np.outer(K, np.eye(n)[0])).dot(F)
            P = solve_discrete_lyapunov(A, np.outer(K, K))

            fm = FadingMemoryFilter(x0=0., dt=dt, order=order, beta=beta)
            assert np.allclose(fm.P, np.diag(P))

            # track x = t**(order+1), i.e. a coefficient of 1
            for i in range(2000):
                fm.update((i*dt)**n)
            t = i*dt
            truth = np.array([t**n, n*t**(n-1), n*(n-1)*t**max(n-2, 0)])
            assert np.allclose(truth[:n] - fm.x, fm.e, rtol=1e-6)


if __name__ == "__main__":
    test_ghk_formulation()
    test_variance_and_truncation_error()
    '''dotest_1d(0, .7)
    dotest_1d(1, .7)
    dotest_1d(2, .7)
    plt.figure(2)
    dotest_2d_data()'''