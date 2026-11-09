"""Check the waveform diagnostics against direct signal transformations."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location("fresnel_validation",
    Path(__file__).resolve().parents[1] / "scripts/28_validate_fresnel_margin_theory.py")
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)


@pytest.mark.parametrize("order,sign", [(2, 1), (4, 1), (4, -1)])
def test_moments_match_direct_rotation_of_nonuniform_complex_waveforms(order, sign):
    rng = np.random.default_rng(4)
    waves = rng.normal(size=(7, 32)) + 1j*rng.normal(size=(7, 32))
    gamma = np.array([0, 0.4, 1.3])
    got = validation.waveform_moments(waves, gamma, order, sign)
    for j, g in enumerate(gamma):
        distorted = waves * np.exp(1j*sign*g*(np.arange(32)/32)**2)
        np.testing.assert_allclose(got[:,j],np.mean(distorted**order,axis=1),atol=1e-12)


def test_energy_weighted_radius_matches_direct_norm_and_both_signs():
    rng = np.random.default_rng(7)
    waves = (rng.normal(size=(5,64))+1j*rng.normal(size=(5,64))) * np.linspace(0.1,3,64)
    gamma = np.array([0, 0.2, 2])
    got = validation.waveform_iq_radius(waves,gamma)
    for sign in [-1,1]:
        for j,g in enumerate(gamma):
            distorted = waves*np.exp(1j*sign*g*(np.arange(64)/64)**2)
            expected = np.linalg.norm(distorted-waves,axis=1)/np.linalg.norm(waves,axis=1)
            np.testing.assert_allclose(got[:,j],expected,atol=1e-12)


def test_constant_samples_recover_exact_finite_sum_and_paired_bands():
    gamma = np.array([0, 0.7, 2])
    waves = np.ones((8,128),complex)
    moments = validation.waveform_moments(waves,gamma,4,-1)
    weights = np.eye(8)
    point,low,high = validation.paired_moment_bootstrap(moments,weights)
    expected = np.mean(np.exp(-4j*gamma[:,None]*(np.arange(128)/128)**2),axis=1)
    np.testing.assert_allclose(point,expected,atol=1e-12)
    np.testing.assert_allclose(low,abs(expected),atol=1e-12)
    np.testing.assert_allclose(high,abs(expected),atol=1e-12)


def test_near_zero_clean_moment_is_rejected_instead_of_normalized():
    moments = np.array([[1,2],[-1,3]],complex)
    with pytest.raises(ValueError,match="too close to zero"):
        validation.paired_moment_bootstrap(moments,np.eye(2))
