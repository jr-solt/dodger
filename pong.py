"""Atari Pong for the brains, under the Atari 100k protocol.

Protocol (as in SimPLe / DER / CURL / DrQ / SPR / EfficientZero / BBF papers):
100k agent steps (= 400k frames, frame skip 4), no sticky actions, minimal action
set. Score = game return (our points - opponent points, -21..21). Random play
scores -20.7, a human 14.6.

The brain sees what it sees in the ball world: a 32x32 black-and-white image
(the playfield between the walls, any non-background pixel = white, 5x5 max-pool:
the ball is ~1 px, each paddle a 1x4 px bar). Moves: 0 stay, 1 up, 2 down.
Reward: +1 when we score, -1 when the opponent scores.

    python pong.py --brain object --shift learned --shared-error --chain 0.9 --delay 3
    python pong.py --random
"""
import argparse
import csv
import os
import time

import numpy as np

BG = np.array([144, 72, 17])
ACTIONS = [0, 2, 3]          # NOOP, RIGHT (paddle up), LEFT (paddle down)


class PongWorld:
    def __init__(self, seed=0):
        import gymnasium as gym
        import ale_py
        gym.register_envs(ale_py)
        self.env = gym.make("ALE/Pong-v5", frameskip=4, repeat_action_probability=0.0,
                            full_action_space=False)
        self.seed = seed
        self.n_actions = len(ACTIONS)
        self.episodes = []           # finished game returns
        self.ret = 0.0

    @staticmethod
    def render(obs):
        m = np.any(obs[34:194] != BG, axis=2)
        return m.reshape(32, 5, 32, 5).max(axis=(1, 3)).astype(float)

    def reset(self):
        obs, _ = self.env.reset(seed=self.seed)
        self.ret = 0.0
        return self.render(obs)

    def step(self, action):
        obs, r, term, trunc, _ = self.env.step(ACTIONS[action])
        self.ret += r
        done = term or trunc
        if done:
            self.episodes.append(self.ret)
            self.seed += 1000
            frame = self.reset()
        else:
            frame = self.render(obs)
        return frame, float(r), {"done": done}


def run(agent, steps, seed, log_every=5000):
    world = PongWorld(seed)
    frame, reward = world.reset(), 0.0
    t0 = time.time()
    for t in range(1, steps + 1):
        a = agent.act(frame, reward)
        frame, reward, info = world.step(a)
        if t % log_every == 0:
            last = world.episodes[-5:]
            avg = f"{np.mean(last):+6.1f}" if last else "   n/a"
            print(f"step {t:>7}  games {len(world.episodes):>3}  last-5 return {avg}  "
                  f"(in progress {world.ret:+.0f})  {time.time() - t0:5.0f}s", flush=True)
    return world.episodes


def main():
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from brain import RandomAgent
    from imagine_brain import ImagineAgent, ObjectAgent, HabitAgent

    p = argparse.ArgumentParser()
    p.add_argument("--random", action="store_true")
    p.add_argument("--brain", choices=["imagine", "object", "habit"], default="object")
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shift", choices=["builtin", "learned"], default="learned")
    p.add_argument("--shared-error", action="store_true")
    p.add_argument("--chain", type=float, default=0.0)
    p.add_argument("--chain-mode", choices=["global", "local"], default="global")
    p.add_argument("--delay", type=int, default=1)
    p.add_argument("--pretrain", type=int, default=20000)
    p.add_argument("--out", default="results/pong")
    a = p.parse_args()

    if a.random:
        agent, tag = RandomAgent(n_actions=len(ACTIONS), seed=a.seed), "random"
    else:
        cls = {"imagine": ImagineAgent, "object": ObjectAgent, "habit": HabitAgent}[a.brain]
        agent = cls(n_actions=len(ACTIONS), shift_mode=a.shift, shared_error=a.shared_error,
                    chain=a.chain, chain_mode=a.chain_mode, delay=a.delay,
                    pretrain=a.pretrain, seed=a.seed)
        tag = f"{a.brain}_c{a.chain}_d{a.delay}"
    eps = run(agent, a.steps, a.seed)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"games_{tag}_s{a.seed}.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows([("game", "return"), *enumerate(eps)])
    last = eps[-10:]
    print(f"\n{tag} seed {a.seed}: {len(eps)} games, mean return of last {len(last)} "
          f"{np.mean(last) if last else float('nan'):+.1f}  (random -20.7, human 14.6)")


if __name__ == "__main__":
    main()
