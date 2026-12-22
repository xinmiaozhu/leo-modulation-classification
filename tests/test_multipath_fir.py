import numpy as np

from src.signal.pilot_fir import RRC, design, fir, fit, held_predictions


def test_alignment_and_edges():
    x = np.zeros(8192, complex)
    x[0] = x[-1] = 1
    assert np.array_equal(fir(x, np.eye(9)[4]), x)
    assert fir(x, np.eye(9)[5])[0] == fir(x, np.eye(9)[3])[-1] == 0
    x[:] = 0
    x[128] = 1
    assert np.argmax(np.convolve(x, RRC, "same")) == 128
    rng = np.random.default_rng(5)
    x = rng.normal(size=8192) + 1j*rng.normal(size=8192)
    w = rng.normal(size=9) + 1j*rng.normal(size=9)
    X, valid = design(x, np.arange(0,1024,16))
    assert valid.sum() == 63 and not valid[0]
    r = np.convolve(fir(x,w), RRC, "same")
    np.testing.assert_allclose(X@w, r[::128][valid], atol=1e-11)
    np.testing.assert_allclose(r[36:-36], fir(np.convolve(x,RRC,"same"),w)[36:-36], atol=1e-11)


def test_gain_fallback_and_folds():
    b = np.ones(63, complex)
    X = np.zeros((63,9), complex)
    X[:,4] = 2-3j
    w, _, bad = fit(X,b)
    assert not bad and abs((2-3j)*w[4]-1) < .002
    held = np.arange(len(b)) % 2 == 0
    pred, _ = held_predictions(X,b,held)
    np.testing.assert_allclose(pred, 1)
    b[held] *= 1j
    np.testing.assert_array_equal(pred, held_predictions(X,b,held)[0])
    for invalid in [X[:8], X*np.nan]:
        w, _, bad = fit(invalid,b[:len(invalid)])
        assert bad and np.array_equal(w,np.eye(9)[4])
