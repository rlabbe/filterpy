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

import pytest

from filterpy.common import kinematic_kf, Saver, inv_diagonal, outer_product_sum

import numpy as np
from filterpy.kalman import (MerweScaledSigmaPoints, UnscentedKalmanFilter,
                             ExtendedKalmanFilter, KalmanFilter,
                             InformationFilter, EnsembleKalmanFilter)

def test_kinematic_filter():
    # make sure the default matrices are shaped correctly
    for dim in range(1, 4):
        for order in range (0, 3):
            for dim_z in range(1, dim + 1):
                kf = kinematic_kf(dim=dim, order=order, dim_z=dim_z)
                kf.predict()
                kf.update(np.zeros((dim_z, 1)))

                kf = kinematic_kf(dim=dim, order=order, dim_z=dim_z, order_by_dim=False)
                kf.predict()
                kf.update(np.zeros((dim_z, 1)))


    # H is tricky, make sure it is shaped and assigned correctly
    kf = kinematic_kf(dim=2, order=2)
    assert kf.x.shape == (6, 1)
    assert kf.F.shape == (6, 6)
    assert kf.P.shape == (6, 6)
    assert kf.Q.shape == (6, 6)
    assert kf.R.shape == (1, 1)
    assert kf.H.shape == (1, 6)

    H = np.array([[1., 0, 0, 1, 0, 0]])
    assert np.array_equal(H, kf.H), "H is {}, should be {}".format(kf.H, H)


    kf = kinematic_kf(dim=2, order=2, order_by_dim=False)
    assert kf.x.shape == (6, 1)
    assert kf.F.shape == (6, 6)
    assert kf.P.shape == (6, 6)
    assert kf.Q.shape == (6, 6)
    assert kf.R.shape == (1, 1)
    assert kf.H.shape == (1, 6)

    H = np.array([[1., 1, 0, 0, 0, 0]])
    assert np.array_equal(H, kf.H), "H is\n{}\nshould be\n{}".format(kf.H, H)


    kf = kinematic_kf(dim=2, order=1, dim_z=2)
    H = np.array([[1, 0, 0, 0],
                  [0, 0, 1, 0.]])
    assert np.array_equal(H, kf.H), "H is\n{}\nshould be\n{}".format(kf.H, H)

    kf = kinematic_kf(dim=2, order=1, dim_z=2, order_by_dim=False)
    H = np.array([[1, 0, 0, 0],
                  [0, 1, 0, 0.]])
    assert np.array_equal(H, kf.H), "H is\n{}\nshould be\n{}".format(kf.H, H)

    try:
        kinematic_kf(dim=1, order=2, dim_z=3, order_by_dim=False)
        assert False, "should have raised ValueError for dim_z > dim"
    except ValueError:
        pass



def test_saver_UKF():
    def fx(x, dt):
        F = np.array([[1, dt, 0, 0],
                      [0, 1, 0, 0],
                      [0, 0, 1, dt],
                      [0, 0, 0, 1]], dtype=float)

        return np.dot(F, x)

    def hx(x):
        return np.array([x[0], x[2]])

    dt = 0.1
    points = MerweScaledSigmaPoints(4, .1, 2., -1)
    kf = UnscentedKalmanFilter(dim_x=4, dim_z=2, dt=dt, fx=fx, hx=hx, points=points)

    z_std = 0.1
    kf.R = np.diag([z_std**2, z_std**2]) # 1 standard
    kf.x = np.array([-1., 1., -1., 1])
    kf.P *= 1.

    zs = [[i, i] for i in range(40)]
    s = Saver(kf, skip_private=False, skip_callable=False, ignore=['z_mean'])
    for z in zs:
        kf.predict()
        kf.update(z)
        #print(kf.x, kf.log_likelihood, kf.P.diagonal())
        s.save()
    s.to_array()


def test_saver_kf():
    kf = kinematic_kf(3, 2, dt=0.1, dim_z=3)
    s = Saver(kf)

    for i in range(10):
        kf.predict()
        kf.update([i, i, i])
        s.save()

    # this will assert if the KalmanFilter did not properly assert
    s.to_array()
    assert len(s.x) == 10
    assert len(s.y) == 10
    assert len(s.K) == 10
    assert (len(s) == len(s.x))

    # Force an exception to occur my malforming K
    kf = kinematic_kf(3, 2, dt=0.1, dim_z=3)
    kf.K = 0.
    s2 = Saver(kf)

    for i in range(10):
        kf.predict()
        kf.update([i, i, i])
        s2.save()

    # this should raise an exception because K is malformed
    try:
        s2.to_array()
        assert False, "Should not have been able to convert s.K into an array"
    except:
        pass


def test_saver_kf_none_update():
    # regression test for issue 228: update(None) must store z with the
    # same shape as a normal update so Saver.to_array() does not fail

    kf = KalmanFilter(dim_x=1, dim_z=1)
    kf.x = np.array([0.])  # 1-D state
    s = Saver(kf)

    for i in range(5):
        kf.predict()
        if i == 2:
            kf.update(None)
        else:
            kf.update([i])
        s.save()

    s.to_array()


def test_saver_ukf_none_update():
    # regression test for issue 228: update(None) must store z with the
    # same shape as a normal update so Saver.to_array() does not fail

    def fx(x, dt):
        return x + dt

    def hx(x):
        return np.atleast_1d(x)

    dt = 0.1
    points = MerweScaledSigmaPoints(1, .1, 2., 2.)
    kf = UnscentedKalmanFilter(dim_x=1, dim_z=1, dt=dt, fx=fx, hx=hx, points=points)
    s = Saver(kf)

    for i in range(5):
        kf.predict()
        if i == 2:
            kf.update(None)
        else:
            kf.update(np.array([i]))
        s.save()

    s.to_array()


def test_saver_ensemble_kf_none_update():
    # regression test for issue 228: update(None) must store z with the
    # same shape as a normal update so Saver.to_array() does not fail

    def fx(x, dt):
        return x + dt

    def hx(x):
        return x.copy()

    kf = EnsembleKalmanFilter(x=np.array([0.]), P=np.eye(1), dim_z=1,
                              dt=0.1, N=100, hx=hx, fx=fx)
    s = Saver(kf)
    s.save()

    for i in range(5):
        kf.predict()
        if i == 2:
            kf.update(None)
        else:
            kf.update(np.array([i]))
        s.save()

    s.to_array()


def test_saver_information_filter_none_update():
    # regression test for issue 228: update(None) must store z with the
    # same shape as a normal update so Saver.to_array() does not fail

    kf = InformationFilter(dim_x=1, dim_z=1)
    kf.F = np.array([[1.]])
    kf.H = np.array([[1.]])
    s = Saver(kf)

    for i in range(5):
        kf.predict()
        if i == 2:
            kf.update(None)
        else:
            kf.update(i)
        s.save()

    s.to_array()
    assert s.z.shape == (5, 1, 1)


def test_saver_ekf():
    def HJ(x):
        return np.array([[1, 1]])

    def hx(x):
        return np.array([x[0]])

    kf = ExtendedKalmanFilter(2, 1)
    s = Saver(kf)

    for i in range(3):
        kf.predict()
        kf.update([[i]], HJ, hx)
        s.save()

    # this will assert if the KalmanFilter did not properly assert
    s.to_array()
    assert len(s.x) == 3
    assert len(s.y) == 3
    assert len(s.K) == 3


def test_inv_diagonal():

    for i in range(10000):

        n = np.random.randint(1, 50)
        if i == 0:
            n = 1 # test 1x1 matrix as special case

        S = np.diag(np.random.randn(n))

        assert np.allclose(inv_diagonal(S), np.linalg.inv(S))


def test_save_properties():
    global f, s

    class Foo(object):
        aa = 3

        def __init__(self):
            self.x = 7.
            self.a = None

        @property
        def ll(self):
            self.a = Foo.aa
            Foo.aa += 1
            return self.a

    f = Foo()
    assert f.a is None
    s = Saver(f)
    s.save() # try to trigger property writing to Foo.a

    assert s.a[0] == f.a
    assert s.ll[0] == f.a
    assert f.a == 3

    s.save()
    assert s.a[1] == f.a
    assert s.ll[1] == f.a
    assert f.a == 4


def test_saver_without_time():
    kf = kinematic_kf(1, 1, dt=0.1)
    s = Saver(kf)
    for i in range(3):
        kf.predict()
        kf.update([i])
        s.save()

    assert 't' not in s.keys
    assert not hasattr(s, 't')


def test_saver_explicit_time():
    kf = kinematic_kf(1, 1, dt=0.1)
    s = Saver(kf)
    times = [0.0, 0.25, 0.3, 1.7]
    for t in times:
        kf.predict()
        kf.update([t])
        s.save(t)

    assert s.t == times
    assert s['t'] == times
    assert len(s.t) == len(s.x) == len(s)

    s.to_array()
    assert isinstance(s.t, np.ndarray)
    assert np.allclose(s.t, times)


def test_saver_dt_time():
    kf = kinematic_kf(1, 1, dt=0.1)
    s = Saver(kf, dt=0.1)
    for i in range(5):
        kf.predict()
        kf.update([i])
        s.save()
    s.to_array()
    assert np.allclose(s.t, [0.1, 0.2, 0.3, 0.4, 0.5])
    assert s.t.shape == (5,)
    assert s.x.shape[0] == 5

    # the initial state is saved at t0, later states dt apart
    s = Saver(kf, save_current=True, dt=0.5, t0=2.0)
    s.save()
    s.save()
    assert np.allclose(s.t, [2.0, 2.5, 3.0])
    assert len(s.x) == 3


def test_saver_dt_time_ukf():
    # the UKF keeps its own _dt, which the Saver stores like any attribute
    def fx(x, dt):
        return np.array([x[0] + dt*x[1], x[1]])

    def hx(x):
        return x[:1]

    dt = 0.25
    points = MerweScaledSigmaPoints(2, .1, 2., -1)
    kf = UnscentedKalmanFilter(dim_x=2, dim_z=1, dt=dt, fx=fx, hx=hx, points=points)
    s = Saver(kf, dt=dt)
    for i in range(4):
        kf.predict()
        kf.update([i * dt])
        s.save()
    s.to_array()
    assert np.allclose(s.t, [0.25, 0.5, 0.75, 1.0])
    assert np.allclose(s._dt, dt)


def test_saver_explicit_time_resets_dt_clock():
    kf = kinematic_kf(1, 1, dt=1.)
    s = Saver(kf, dt=1.)
    s.save()       # 1
    s.save(10.)    # e.g. after a gap in the measurements
    s.save()       # 11
    assert np.allclose(s.t, [1., 10., 11.])


def test_saver_time_must_be_consistent():
    kf = kinematic_kf(1, 1, dt=0.1)

    s = Saver(kf)
    s.save()
    with pytest.raises(ValueError):
        s.save(1.)
    assert len(s) == 1 and len(s.x) == 1

    s = Saver(kf)
    s.save(1.)
    with pytest.raises(ValueError):
        s.save()
    assert len(s) == 1 and len(s.x) == 1 and len(s.t) == 1

    # reading s['t'] before saving must not count as a recorded time
    s = Saver(kf)
    assert s['t'] == []
    s.save()
    s.save()
    assert len(s) == 2


def test_saver_time_name_clash():
    class Foo(object):
        def __init__(self):
            self.x = 1.
            self.t = 5.

    f = Foo()
    s = Saver(f)
    with pytest.raises(ValueError):
        s.save(1.)
    assert len(s) == 0 and 'x' not in s.keys

    # without a recorded time the attribute is saved as before
    s = Saver(f)
    s.save()
    assert s.t == [5.]

    s = Saver(f, ignore=['t'])
    s.save(1.)
    assert s.t == [1.]
    assert s.x == [1.]


def test_outer_product():
    sigmas = np.random.randn(1000000, 2)
    x = np.random.randn(2)

    P1 = outer_product_sum(sigmas-x)

    P2 = 0
    for s in sigmas:
        y = s - x
        P2 += np.outer(y, y)
    assert np.allclose(P1, P2)





if __name__ == "__main__":
    #test_repeaters()
    '''test_save_properties()

    test_saver_kf()
    test_saver_ekf()
    test_inv_diagonal()

    ITERS = 1000000
    #test_mahalanobis()

    test_kinematic_filter()'''


