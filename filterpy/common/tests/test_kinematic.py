"""Tests for the kinematic Kalman filter helpers."""

import numpy as np

from filterpy.common import kinematic_kf, kinematic_state_transition


def test_kinematic_state_transition():
    expected = np.array([[1., 2., 2., 4. / 3.],
                         [0., 1., 2., 2.],
                         [0., 0., 1., 2.],
                         [0., 0., 0., 1.]])
    for order in range(4):
        size = order + 1
        np.testing.assert_allclose(
            kinematic_state_transition(order, dt=2.),
            expected[:size, :size],
        )


def test_kinematic_kf_resets_measurements_for_reused_filter():
    class AssignmentOnlyMatrix:
        def __init__(self, array):
            self.array = array

        def __setitem__(self, index, value):
            self.array[index] = value

    for dim_z in (1, 2):
        for order_by_dim in (True, False):
            previous = kinematic_kf(dim=2, order=1, dim_z=dim_z,
                                    order_by_dim=not order_by_dim)
            covariance = np.diag([1., 2., 3., 4.])
            previous.P = covariance
            measurement = AssignmentOnlyMatrix(previous.H)
            previous.H = measurement
            expected = kinematic_kf(dim=2, order=1, dim_z=dim_z,
                                    order_by_dim=order_by_dim)

            actual = kinematic_kf(dim=2, order=1, dim_z=dim_z,
                                  order_by_dim=order_by_dim, kf=previous)

            assert actual is previous
            assert actual.P is covariance
            assert actual.H is measurement
            np.testing.assert_array_equal(measurement.array, expected.H)
