import numpy as np
import pytest

from mm_sim import MarketMakingEnv, InformedMarket, MarketParams
from mm_sim.vec_env import VecMarketMakingEnv
from mm_sim.dp import policy_value


def test_flat_matches_dp_and_charges_both():
    params = MarketParams(n_steps=1, A=200., sigma=0.)
    scalar = MarketMakingEnv(params, fixed_cost=1., inventory_penalty=.01)
    vec = VecMarketMakingEnv(1, params, fixed_cost=1., inventory_penalty=.01)
    for ask, expected in [(0., -2.), (np.nan, -1.01)]:
        scalar.reset(seed=1)
        vec.reset(seed=1)
        assert scalar.step([0., ask])[1] == pytest.approx(expected)
        assert vec.step(0., ask)[1].item() == pytest.approx(expected)
        v = policy_value(lambda q, t: (0., ask), params, .01, .5, 2., flat_cost=True)
        assert v[0, 30] == pytest.approx(expected)
    for cls, args in [(MarketMakingEnv, ()), (VecMarketMakingEnv, (1,))]:
        with pytest.raises(ValueError):
            cls(*args, market=InformedMarket.factory(.5, 2), fixed_cost=1.)
