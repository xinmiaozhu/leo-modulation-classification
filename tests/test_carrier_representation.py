import numpy as np
import pandas as pd

from src.experiments.carrier_representation import process_waveform, paired_rows, aggregate


def test_no_compensation_is_bit_exact_and_cfo_shares_estimate():
    rng = np.random.default_rng(4)
    iq = rng.normal(size=(2, 8192)).astype(np.float32)
    np.testing.assert_array_equal(process_waveform(iq, 200000, 123, -5500, 'no_comp'), iq)
    np.testing.assert_array_equal(process_waveform(iq, 200000, 123, -5500, 'cfo_only'),
                                  process_waveform(iq, 200000, 123, 0, 'proposed'))


def test_phase_correction_and_oracle_do_not_remove_amplitude_variations():
    fs, f0, mu = 200000, 123, -5500
    t = np.arange(8192) / fs
    base = (1 + .2*np.sin(13*t)) * np.exp(1j*(.3 + .05*np.sin(29*t)))
    received = base * np.exp(1j*(2*np.pi*f0*t + np.pi*mu*t*t))
    iq = np.stack((received.real, received.imag)).astype(np.float32)
    oracle = process_waveform(iq, fs, -999, 99, 'oracle', f0, mu)
    np.testing.assert_allclose(oracle[0] + 1j*oracle[1], base, atol=2e-7)
    cfo = process_waveform(iq, fs, f0, 99999, 'cfo_only')
    np.testing.assert_allclose(cfo[0] + 1j*cfo[1], base*np.exp(1j*np.pi*mu*t*t), atol=2e-7)


def test_signed_matched_seed_differences_and_interactions():
    rows = []
    # Deliberately include negative gains and anticorrelated cell accuracies.
    for seed, values in [(41, (80, 75, 90, 70)), (73, (50, 60, 40, 55))]:
        for (mode, rep), accuracy in zip(
            [('cfo_only', 'iq_only'), ('proposed', 'iq_only'),
             ('cfo_only', 'fusion'), ('proposed', 'fusion')], values):
            rows.append(dict(seed=seed, scope='overall', snr_db='all', mode=mode,
                             representation=rep, accuracy_percent=accuracy))
    pairs = paired_rows(pd.DataFrame(rows))
    gain = pairs[pairs.contrast == 'proposed - cfo_only | fusion'].difference_pp
    np.testing.assert_array_equal(gain, [-20, 15])
    interaction = pairs[pairs.contrast == '(proposed - cfo_only) | fusion - iq_only'].difference_pp
    np.testing.assert_array_equal(interaction, [-15, 5])
    summary = aggregate(pairs, ['contrast', 'scope', 'snr_db'], 'difference_pp')
    row = summary[summary.contrast == 'proposed - cfo_only | fusion'].iloc[0]
    assert row['mean'] == -2.5
    np.testing.assert_allclose(row.sample_sd, np.std([-20, 15], ddof=1))
