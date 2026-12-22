import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.experiments.multipath_frames import sample, check_unique
from src.signal.pilot_fir import (fir, fit, design, RRC, held_predictions, compensate,
                                  equalize, descriptor, cd, CONST, MODS)
from src.utils.math_utils import to_complex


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


def test_streams_labels_and_original_cd():
    cfg = json.loads(Path("configs/experiment/multipath_fir_equalization.json").read_text(encoding="utf-8-sig"))
    frames = [sample(cfg,k,1,5,0) for k in cfg["counts"]]
    table = pd.DataFrame([m for _,m in frames])
    check_unique(table)
    with pytest.raises(ValueError):
        check_unique(pd.concat([table,table]))
    s = frames[0][0]
    p,b = s.pilot_indices,s.pilot_symbols
    np.testing.assert_array_equal(p,np.arange(0,1024,16))
    for other,_ in frames:
        np.testing.assert_array_equal(b,other.pilot_symbols)
        assert np.isclose(sum(abs(other.info["channel_taps"])**2),1)
    x,_ = compensate(s.iq,p,b)
    y = equalize(x,p,b)[0]
    s.label = 4
    x2,_ = compensate(s.iq,p,b)
    np.testing.assert_array_equal(x,x2)
    np.testing.assert_array_equal(y,equalize(x2,p,b)[0])
    r = np.convolve(to_complex(x),RRC,"same")
    _,t,g = min((e,t,g) for t in range(8) for g,e,_ in
                [cd._estimate_gain_and_pilot_evm(r,p,b,t,8)])
    residual,_ = cd._estimate_crossfit_pilot_evm(r,p,b,t,8)
    z = cd._prepare_symbols(cd._extract_equalized_symbols(r,g,t,8,p,8,0),True,True)
    evm,phase = cd._score_evm_all_candidates(z,MODS,CONST,np.array([0.]))
    ref,_ = cd._evm_feature_vector(evm,MODS,residual,z,CONST,phase,
                                    candidate_score_mode="exact_mixture")
    np.testing.assert_array_equal(descriptor(x,p,b),ref)

def test_paired_bootstrap():
    from src.experiments.multipath_report import bootstrap
    values = np.tile([1.,-1.],(5,7,11,5))
    # Each class has equal and opposite errors in every seed. Resampling
    # frames independently per seed would incorrectly shrink this interval.
    ci = bootstrap(values,10000,927)
    np.testing.assert_array_equal(ci,bootstrap(values,10000,927))
    assert .19 < ci[1,0] < .3
    assert .05 < ci[1,-1] < .1
    np.testing.assert_array_equal(bootstrap(values*0,100,927),0)


def test_shared_cache_and_backprop(tmp_path):
    import torch
    from src.experiments.multipath_training import Frames, build
    from src.experiments.multipath_frames import chunk
    cfg = json.loads(Path("configs/experiment/multipath_fir_equalization.json").read_text(encoding="utf-8-sig"))
    folder = tmp_path/"train"
    folder.mkdir()
    chunk((cfg,folder,"train",0,[(0,2,0),(1,5,0)]))
    meta = pd.read_csv(folder/"0000.csv")
    meta.to_csv(folder/"frames.csv",index=False)
    sets = {g:Frames(folder,g) for g in "ABCD"}
    for a,b in ("AB","CD"):
        assert torch.equal(sets[a].iq,sets[b].iq)
    assert not torch.equal(sets["A"].iq,sets["C"].iq)
    for group,data in sets.items():
        model = build(group)
        logits = model(data.iq,None,None,evm_features=data.features)
        assert logits.shape==(2,7)
        torch.nn.functional.cross_entropy(logits,data.label).backward()
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
    meta.loc[0,"x_hash"] = "corrupted"
    meta.to_csv(folder/"frames.csv",index=False)
    with pytest.raises(ValueError,match="mismatch"):
        Frames(folder,"B")


def test_resume_ignores_predictions(tmp_path):
    from src.experiments.multipath_frames import prepare
    folder = tmp_path/"static"
    folder.mkdir()
    cfg = {"counts":{"static":1},"snr":[5]}
    df = pd.DataFrame(dict(frame_id=range(7),payload_hash=range(7),raw_hash=range(7),
                           snr=5,measured_db=5,signal_power=1,noise_power=.316,
                           condition=1,rows=63,fallback=0,fold_failures=0))
    df.to_csv(folder/"0000.csv",index=False)
    (folder/"0000.npz").touch()
    df.to_csv(folder/"A_41.csv",index=False)
    prepare(cfg,tmp_path,["static"],1)
    assert len(pd.read_csv(folder/"frames.csv"))==7
