"""Isolated control run. Only read informed tables from the original directory."""
import argparse
import json
from multiprocessing import Pool

import numpy as np
import rl1_q_learning as base

OUT = base.ROOT / "results" / "flat_control"


def train(seed):
    agent, curve = base.train_q_learning(
        dict(inventory_penalty=base.PENALTY, fixed_cost=base.COST),
        base.TrainConfig(), seed=seed)
    agent.save(OUT / f"agent_{seed}.npz")
    (OUT / f"curve_{seed}.json").write_text(json.dumps(curve))
    print("trained", seed, flush=True)


def evaluate(job):
    flat, name = job
    if name.startswith("new"):
        policy = base.TabularQAgent.load(OUT / f"agent_{name[-1]}.npz")
    elif name == "dp":
        policy = base.DPPolicy(base.DEFAULT_LEVELS, base.DEFAULT_LEVELS, base.PARAMS,
                               base.PENALTY, .5, 2., flat_cost=flat)
    else:
        policy = base.make_policy("informed", name)
    kwargs = (dict(inventory_penalty=base.PENALTY, fixed_cost=base.COST)
              if flat else base.env_kwargs("informed"))
    env = base.MarketMakingEnv(base.PARAMS, **kwargs)
    rewards = []
    for seed in base.TEST_SEEDS:
        obs = env.reset(seed=seed)
        total = 0.
        done = False
        while not done:
            action = env.strategy_action(policy) if isinstance(policy, base.Strategy) else policy(obs)
            obs, reward, done = env.step(action)
            total += reward
        rewards.append(total)
    exact = base.policy_value(base.quote_fn(policy), base.PARAMS, base.PENALTY,
                              .5, 2., flat_cost=flat)[0, 30]
    return dict(rewards=rewards, exact=float(exact))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    with Pool(5) as pool:
        if not args.eval_only:
            OUT.mkdir(parents=True, exist_ok=False)
            pool.map(train, base.TRAIN_SEEDS)
        for flat in [True, False]:
            names = ["as", "as_c", "dp"] + [f"agent{i}" for i in base.TRAIN_SEEDS]
            if flat:
                names += [f"new{i}" for i in base.TRAIN_SEEDS]
            res = dict(zip(names, pool.map(evaluate, [(flat, name) for name in names])))
            (OUT / f"flat_{flat}.json").write_text(json.dumps(res))
            means = {}
            for key in ["as", "as_c", "dp", "agent"] + (["new"] if flat else []):
                group = [v for k, v in res.items() if k.rstrip("01234") == key]
                means[key] = np.array([np.mean([v["rewards"] for v in group]),
                                       np.mean([v["exact"] for v in group])])
                print(flat, key, means[key])
            for key in ["as", "as_c"]:
                print("agent minus", key, means["agent"] - means[key])
