import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from filterpy.kalman import (
    CubatureKalmanFilter, KalmanFilter, MerweScaledSigmaPoints,
    UnscentedKalmanFilter)


def _transition(state, time_step):
    return np.array([[1., time_step], [0., 1.]]).dot(state)


def _measurement(state):
    return state[:1]


def _filter_history(vary_time, vary_noise):
    time_steps = np.array([.2, 1.3, .4, 1.7, .6]) if vary_time else np.ones(5)
    noise_scales = np.array([.3, 1.4, .2, .8, 1.7]) if vary_noise else np.ones(5)
    transitions = [np.array([[1., step], [0., 1.]]) for step in time_steps]
    noises = [np.diag([.2, .3]) * scale for scale in noise_scales]
    observations = np.array([.4, -.8, .3, 1.2, -.6])
    initial_mean = np.array([.5, -.7])
    initial_covariance = np.array([[1.5, .4], [.4, .8]])
    measurement_variance = .7

    model = KalmanFilter(dim_x=2, dim_z=1)
    model.x = initial_mean.copy()
    model.P = initial_covariance.copy()
    model.H = np.array([[1., 0.]])
    model.R = np.array([[measurement_variance]])
    means, covariances, _, _ = model.batch_filter(
        observations, Fs=transitions, Qs=noises)

    state_count = len(observations)
    loadings = np.zeros((2 * state_count, 2 * (state_count + 1)))
    current_loading = np.zeros((2, 2 * (state_count + 1)))
    current_loading[:, :2] = np.eye(2)
    independent_covariance = np.zeros((2 * (state_count + 1),) * 2)
    independent_covariance[:2, :2] = initial_covariance
    for index, (transition, noise) in enumerate(zip(transitions, noises)):
        current_loading = transition.dot(current_loading)
        noise_slice = slice(2 * (index + 1), 2 * (index + 2))
        current_loading[:, noise_slice] = np.eye(2)
        loadings[2 * index:2 * (index + 1)] = current_loading
        independent_covariance[noise_slice, noise_slice] = noise
    prior_mean = loadings[:, :2].dot(initial_mean)
    prior_covariance = loadings.dot(independent_covariance).dot(loadings.T)
    observation_covariance = (prior_covariance[::2, ::2]
                              + np.eye(state_count) * measurement_variance)
    gain = np.linalg.solve(observation_covariance, prior_covariance[::2]).T
    expected_mean = prior_mean + gain.dot(observations - prior_mean[::2])
    expected_covariance = prior_covariance - gain.dot(prior_covariance[::2])
    expected_marginals = np.array([
        expected_covariance[2 * index:2 * (index + 1),
                            2 * index:2 * (index + 1)]
        for index in range(state_count)])
    return (means, covariances, time_steps, noises,
            expected_mean.reshape(-1, 2), expected_marginals)


@pytest.mark.parametrize('filter_kind', ['ukf', 'ckf-flat', 'ckf-column'])
@pytest.mark.parametrize('vary_time,vary_noise', [
    (True, False), (False, True), (True, True), (False, False)])
def test_sigma_point_rts_matches_joint_gaussian(
        filter_kind, vary_time, vary_noise):
    means, covariances, time_steps, noises, expected_mean, expected_covariance = (
        _filter_history(vary_time, vary_noise))
    if filter_kind == 'ukf':
        model = UnscentedKalmanFilter(
            dim_x=2, dim_z=1, dt=1., fx=_transition, hx=_measurement,
            points=MerweScaledSigmaPoints(2, alpha=.5, beta=2., kappa=0.))
    else:
        model = CubatureKalmanFilter(
            dim_x=2, dim_z=1, dt=1., fx=_transition, hx=_measurement)
        if filter_kind == 'ckf-column':
            means = means[:, :, None]
            expected_mean = expected_mean[:, :, None]

    original_means, original_covariances = means.copy(), covariances.copy()
    original_steps, original_noises = time_steps.copy(), np.array(noises)
    model_state, model_covariance = model.x.copy(), model.P.copy()
    smoothed_means, smoothed_covariances, gains = model.rts_smoother(
        means, covariances, Qs=noises, dts=time_steps)
    assert smoothed_means.shape == means.shape
    assert_allclose(smoothed_means, expected_mean, atol=1e-12)
    assert_allclose(smoothed_covariances, expected_covariance, atol=1e-12)
    assert_array_equal(smoothed_means[-1], means[-1])
    assert_array_equal(smoothed_covariances[-1], covariances[-1])
    assert_array_equal(gains[-1], np.zeros((2, 2)))
    assert_array_equal(means, original_means)
    assert_array_equal(covariances, original_covariances)
    assert_array_equal(time_steps, original_steps)
    assert_array_equal(noises, original_noises)
    assert_array_equal(model.x, model_state)
    assert_array_equal(model.P, model_covariance)

    if not vary_time and not vary_noise:
        model.Q = noises[0]
        for options in ({}, {'dts': 1.}):
            result = model.rts_smoother(means, covariances, **options)
            assert_allclose(result[0], expected_mean, atol=1e-12)
            assert_allclose(result[1], expected_covariance, atol=1e-12)
