"""Guard unit conversion, worst-sign stars, zero envelopes, and screening audits."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    'carrier_screening', Path(__file__).resolve().parents[1] / 'scripts/43_plot_integrated_operating_rule_preview.py')
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)


def test_obsolete_plot_branches_removed():
    assert not hasattr(plot, 'render')
    assert not hasattr(plot, 'render_integrated_panels')
    assert callable(plot.render_calibration_panel)
    assert callable(plot.render_joint_screening)


def inputs():
    # Isolated synthetic cases. These are never used in a publication artifact.
    duration = .04
    factor = np.pi * duration**2
    scan = pd.DataFrame([
        dict(snr_db=snr, gamma_res=g, accuracy=a)
        for snr in [-4., 5.]
        for g, a in [(0., .9), (.5, .89), (.5, .885), (1., .8)]])
    rate = pd.DataFrame(dict(snr_db=[-4., 5.], delta=[.02,.02],
        gamma_amc_star=[.5,.5], e_mu_max_hz_per_s=np.array([.5,.5])/factor,
        gamma_lcb95_bonferroni_monotone=[0.,.3],
        e_mu_lcb95_bonferroni_monotone_hz_per_s=np.array([0.,.3])/factor,
        test_mu_abs_error_p90=np.array([.1,.2])/factor,
        test_mu_abs_error_p95=np.array([.2,.4])/factor,
        p90_satisfied_simultaneous_lcb95=[False,True],
        p95_satisfied_simultaneous_lcb95=[False,False]))
    joint = pd.DataFrame(dict(snr_db=[-4.,5.],delta=[.02,.02],
        eta_amc_star=[.4,.4], eta_lcb95_bonferroni_monotone=[0.,.2],
        test_joint_phase_bound_p90=[.2,.3],test_joint_phase_bound_p95=[.4,.5]))
    return scan, rate, joint, duration


def test_signed_curves_unit_conversion_and_zero_lcb():
    scan, values, flags = plot.prepare_screening(*inputs())
    assert scan.loc[(scan.snr_db==5)&(scan.gamma_res==.5),'accuracy'].item() == .885
    np.testing.assert_allclose(values.rate_p90,[.1,.2])
    np.testing.assert_allclose(values.rate_point,[.5,.5])
    assert values.rate_simultaneous_lcb95.iloc[0] == 0
    assert values.rate_p90_satisfied.tolist() == [False,True]
    assert len(flags)==2


def test_rejects_different_snr_sets():
    scan, rate, joint, duration = inputs()
    joint.loc[0,'snr_db']=-7
    with pytest.raises(ValueError,match='SNR strata'):
        plot.prepare_screening(scan,rate,joint,duration)


def test_rejects_double_conversion_and_inconsistent_flags():
    scan, rate, joint, duration = inputs()
    rate['e_mu_max_hz_per_s'] *= np.pi*duration**2
    with pytest.raises(ValueError,match='unit mismatch'):
        plot.prepare_screening(scan,rate,joint,duration)
    scan, rate, joint, duration = inputs()
    rate.loc[1,'p95_satisfied_simultaneous_lcb95']=True
    with pytest.raises(ValueError,match='screening flag'):
        plot.prepare_screening(scan,rate,joint,duration)


def test_rejects_noncontiguous_star():
    scan, rate, joint, duration = inputs()
    rate['gamma_amc_star']=1.
    rate['e_mu_max_hz_per_s']=1/(np.pi*duration**2)
    with pytest.raises(ValueError,match='contiguous'):
        plot.prepare_screening(scan,rate,joint,duration)
