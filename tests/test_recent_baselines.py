"""Reference transforms, whole-frame coverage and gradient checks."""
import numpy as np
import pytest
import torch
from scipy.signal import stft
from src.models.paper_baselines import TLDNNBaseline, STFGCNBaseline


def test_tldnn_ap_matches_author_numpy_formula():
    rng = np.random.default_rng(41)
    iq = rng.normal(size=(3, 2, 1024)).astype(np.float32)
    amp = np.abs(iq[:, 0] + 1j*iq[:, 1])
    amp = (amp-amp.min(1)[:, None])/(amp.max(1)-amp.min(1))[:, None]
    phase = np.arctan2(iq[:, 1], iq[:, 0])/np.pi
    expected = np.stack((amp, phase), 1)
    np.testing.assert_allclose(TLDNNBaseline.amplitude_phase(torch.from_numpy(iq)), expected, atol=2e-7)
    assert torch.isfinite(TLDNNBaseline.amplitude_phase(torch.zeros(2, 2, 1024))).all()


def test_stfgcn_declared_stft_matches_scipy():
    model = STFGCNBaseline(7)
    iq = np.random.default_rng(73).normal(size=(2, 2, 128)).astype(np.float32)
    z = iq[:, 0]+1j*iq[:, 1]
    _, _, spec = stft(z, fs=1, window='blackman', nperseg=31, noverlap=30,
                      nfft=128, return_onesided=False, boundary='zeros', padded=True)
    np.testing.assert_allclose(model.stft_features(torch.from_numpy(iq)), np.abs(spec[:, :40]), atol=3e-7)


@pytest.mark.parametrize('cls,length', [(TLDNNBaseline, 1024), (STFGCNBaseline, 128)])
def test_native_backbone_and_all_window_average(cls, length):
    torch.set_num_threads(1)
    model = cls(7).eval()
    iq = torch.randn(2, 2, length)
    with torch.no_grad():
        direct = model.core(model.amplitude_phase(iq)) if cls is TLDNNBaseline else model.core(torch.cat((iq, model.stft_features(iq)), 1))
        torch.testing.assert_close(model(iq), direct)
        long_iq = torch.randn(1, 2, 8192)
        expected = torch.stack([model(long_iq[..., i:i+length]) for i in range(0, 8192, length)]).mean(0)
        actual, aux = model(long_iq, return_aux=True)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
        assert aux['num_windows'] == 8192//length
    model.train()
    torch.nn.functional.cross_entropy(model(iq), torch.tensor([1, 3])).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
