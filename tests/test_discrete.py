import numpy as np
import pytest

from mm_sim import InformedMarket, MarketParams, FixedSpread, run
from mm_sim.market import symmetric_pnl


def test_four_outcomes():
    params = MarketParams(sigma=0, A=1, dt=.5, k=1)
    market = InformedMarket(params, np.random.default_rng(0), 1, 2)
    b = np.array([False, True, False, True])
    a = np.array([False, False, True, True])
    move = market.next_mid(np.zeros(4), b, a)
    pnl = (b.astype(int)-a)*move + (b.astype(int)+a)*np.log(2)
    np.testing.assert_allclose(pnl, [0, np.log(2)-2, np.log(2)-2, 2*np.log(2)])
    assert symmetric_pnl(np.log(2), params, 2) == pytest.approx(pnl @ [9, 3, 3, 1]/16)


def test_simulated_mean():
    params = MarketParams(n_steps=1)
    x = run(FixedSpread(.746), params, 100000, 42,
            market=InformedMarket.factory(.5, 2)).pnl[:, -1]
    assert abs(x.mean()-symmetric_pnl(.746, params, 1)) < 4*x.std()/np.sqrt(len(x))


def test_invalid_gamma_and_windows():
    from mm_sim import AvellanedaStoikov
    from mm_sim.calibration import Trades, excursions
    for value in (0., -1., np.nan):
        with pytest.raises(ValueError, match="gamma"):
            AvellanedaStoikov(value)
        with pytest.raises(ValueError, match="window"):
            excursions(Trades(*[np.arange(10)]*4), value)
    for n in (0, 2):
        with pytest.raises(ValueError, match="window"):
            excursions(Trades(*[np.arange(n)]*4), 1.)
