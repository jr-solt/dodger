"""Atari Pong for the brains, under the Atari 100k protocol.

Protocol (as in SimPLe / DER / CURL / DrQ / SPR / EfficientZero / BBF papers):
100k agent steps (= 400k frames, frame skip 4), no sticky actions, minimal action
set. Score = game return (our points - opponent points, -21..21). Random play
scores -20.7, a human 14.6.

The brain sees what it sees in the ball world: a 32x32 black-and-white image
(the playfield between the walls, any non-background pixel = white, 5x5 max-pool:
the ball is ~1 px, each paddle a 1x4 px bar). Moves: 0 stay, 1 up, 2 down.
Reward: +1 when we score, -1 when the opponent scores.

Graded outcomes (`--graded`): pain scales with how far the ball passed from our
paddle (a near miss hurts less), reward with how far it passed from the
opponent's paddle: clip((distance - 8 px) / 60 px, 0.1, 1). This is a sense (pain
intensity, like touch), but other Atari 100k agents only get the score, so
list it separately when comparing. The
reported score is always the real game return.

Return reward (`--return-reward R`, a touch sense): +R each time our paddle sends
the ball back (the ball turns from moving right to moving left at our side).

Body sense (`--body`): the paddle touching the top or bottom edge, the same wall
touch as in the ball world (context for the learned shift). Point reward
(`--point-reward`, default 1) can be set apart from the touch reward.

Denser optic lobe (`--stride 1`): patches every pixel instead of every 2, so the
ball (0.8 px/step sideways, 0.4 up/down; a paddle move shifts the ego view 0.5 px)
keeps its patch type and steps to the next cell instead of changing type in place.

Egocentric view (`--ego`): the frame is re-centred vertically on our paddle (a
fixed fixation on the agent's own body, nothing learned), like the camera in the
ball world: a position in view then means "relative to me", and moving the
paddle shifts the whole view. The canvas is twice the playfield height (walls
included) so the ball stays in view wherever it is, pooled 10x5 to 32x32.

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


PADDLE = np.array([92, 186, 92])   # our paddle (right side)
OPP = np.array([213, 130, 74])     # opponent paddle (left side)
BALL = np.array([236, 236, 236])


def _rows(obs, cols, color):
    ys = np.flatnonzero(np.all(obs[34:194, cols] == color, axis=2).any(1))
    return 34 + ys.mean() if ys.size else None


class PongWorld:
    def __init__(self, seed=0, ego=False, walls=True, graded=False, return_reward=0.0,
                 point_reward=1.0):
        self.ego, self.walls, self.paddle_y = ego, walls, 115.0
        self.point_reward = point_reward
        self.graded, self.return_reward = graded, return_reward
        self.prev_bx, self.prev_dx, self.returns = None, 0.0, 0
        self.miss_ours = self.miss_opp = 80.0          # last ball-paddle distance
        import gymnasium as gym
        import ale_py
        gym.register_envs(ale_py)
        self.env = gym.make("ALE/Pong-v5", frameskip=4, repeat_action_probability=0.0,
                            full_action_space=False)
        self.seed = seed
        self.n_actions = len(ACTIONS)
        self.episodes = []           # finished game returns
        self.ret = 0.0

    def body(self):
        """Wall touch (as in the ball world): our paddle at the top / bottom edge.
        Order: left, right, up, down; left/right never touch."""
        top, bot = self.paddle_y <= 39, self.paddle_y >= 189
        return {"touch": np.array([0.0, 0.0, float(top), float(bot)]),
                "pos": np.array([0.0, (self.paddle_y - 114) / 78])}

    def render(self, obs):
        if not self.ego:
            m = np.any(obs[34:194] != BG, axis=2)
            return m.reshape(32, 5, 32, 5).max(axis=(1, 3)).astype(float)
        ys = np.flatnonzero(np.all(obs[34:194, 140:144] == PADDLE, axis=2).any(1))
        if ys.size:
            self.paddle_y = 34 + ys.mean()
        m = np.any(obs[24:210] != BG, axis=2)            # playfield + walls
        if not self.walls:
            m[:10] = m[170:] = False
        canvas = np.zeros((320, 160), bool)
        top = int(round(160 - (self.paddle_y - 24)))     # paddle centre -> row 160
        lo, hi = max(top, 0), min(top + m.shape[0], 320)
        canvas[lo:hi] = m[lo - top:hi - top]
        return canvas.reshape(32, 10, 32, 5).max(axis=(1, 3)).astype(float)

    def reset(self):
        obs, _ = self.env.reset(seed=self.seed)
        self.ret = 0.0
        return self.render(obs)

    def _track(self, obs):
        """Remember how far the ball was from each paddle as it reached it.
        Returns True when our paddle just sent the ball back."""
        ys, xs = np.nonzero(np.all(obs[34:194] == BALL, axis=2))
        if not ys.size:
            self.prev_bx, self.prev_dx = None, 0.0
            return False
        by, bx = 34 + ys.mean(), xs.mean()
        hit = False
        if self.prev_bx is not None:
            dx = bx - self.prev_bx
            hit = self.prev_dx > 0 and dx < 0 and bx > 110
            if dx != 0:
                self.prev_dx = dx
        self.prev_bx = bx
        if bx >= 136:
            py = _rows(obs, slice(140, 144), PADDLE)
            if py is not None:
                self.miss_ours = abs(by - py)
        elif bx <= 24:
            py = _rows(obs, slice(16, 20), OPP)
            if py is not None:
                self.miss_opp = abs(by - py)
        return hit

    def step(self, action):
        obs, r, term, trunc, _ = self.env.step(ACTIONS[action])
        self.ret += r
        if self.graded or self.return_reward:
            hit = self._track(obs)
            if hit:
                self.returns += 1
        if self.graded:
            if r != 0:
                d = self.miss_ours if r < 0 else self.miss_opp
                r = float(np.sign(r) * np.clip((d - 8) / 60, 0.1, 1.0))
        if r > 0:
            r *= self.point_reward
        if self.return_reward and hit:
            r += self.return_reward
        done = term or trunc
        if done:
            self.episodes.append(self.ret)
            self.seed += 1000
            frame = self.reset()
        else:
            frame = self.render(obs)
        return frame, float(r), {"done": done}


def run(agent, steps, seed, log_every=5000, ego=False, walls=True, graded=False,
        return_reward=0.0, point_reward=1.0):
    world = PongWorld(seed, ego, walls, graded, return_reward, point_reward)
    body = getattr(agent, "body_on", False)
    frame, reward = world.reset(), 0.0
    t0 = time.time()
    for t in range(1, steps + 1):
        a = agent.act(frame, reward, world.body()) if body else agent.act(frame, reward)
        frame, reward, info = world.step(a)
        if t % log_every == 0:
            last = world.episodes[-5:]
            avg = f"{np.mean(last):+6.1f}" if last else "   n/a"
            print(f"step {t:>7}  games {len(world.episodes):>3}  last-5 return {avg}  "
                  f"returns {world.returns:>4}  "
                  f"(in progress {world.ret:+.0f})  {time.time() - t0:5.0f}s", flush=True)
    return world.episodes


def main():
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from brain import RandomAgent
    from imagine_brain import ImagineAgent, ObjectAgent, HabitAgent, WholeObjectAgent

    p = argparse.ArgumentParser()
    p.add_argument("--random", action="store_true")
    p.add_argument("--brain", choices=["imagine", "object", "habit", "whole"], default="object")
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shift", choices=["builtin", "learned", "transitions"], default="learned")
    p.add_argument("--shared-error", action="store_true")
    p.add_argument("--chain", type=float, default=0.0)
    p.add_argument("--chain-mode", choices=["global", "local"], default="global")
    p.add_argument("--delay", type=int, default=1)
    p.add_argument("--pretrain", type=int, default=20000)
    p.add_argument("--horizon", type=int, default=4, help="frames imagined ahead")
    p.add_argument("--motion", action="store_true", help="patches also see on/off pixels")
    p.add_argument("--freeze-shift", action="store_true", help="learn the shift only while watching")
    p.add_argument("--max-types", type=int, default=200, help="patch type cap")
    p.add_argument("--refresh", type=int, default=100, help="steps between imagination refreshes")
    p.add_argument("--ego", action="store_true", help="view centred on our paddle")
    p.add_argument("--no-walls", action="store_true", help="ego view without the walls")
    p.add_argument("--graded", action="store_true", help="pain/reward scaled by miss distance")
    p.add_argument("--return-reward", type=float, default=0.0, help="reward when we return the ball")
    p.add_argument("--point-reward", type=float, default=1.0, help="reward when we score a point")
    p.add_argument("--body", action="store_true", help="wall touch (paddle at top/bottom edge)")
    p.add_argument("--stride", type=int, default=2, help="patch spacing in pixels")
    p.add_argument("--out", default="results/pong")
    a = p.parse_args()

    if a.random:
        agent, tag = RandomAgent(n_actions=len(ACTIONS), seed=a.seed), "random"
    else:
        cls = {"imagine": ImagineAgent, "object": ObjectAgent, "habit": HabitAgent,
               "whole": WholeObjectAgent}[a.brain]
        agent = cls(n_actions=len(ACTIONS), shift_mode=a.shift, shared_error=a.shared_error,
                    chain=a.chain, chain_mode=a.chain_mode, delay=a.delay,
                    pretrain=a.pretrain, horizon=a.horizon, motion=a.motion,
                    freeze_shift=a.freeze_shift, max_types=a.max_types,
                    refresh=a.refresh, body=a.body, stride=a.stride, seed=a.seed)
        tag = (f"{a.brain}_c{a.chain}_d{a.delay}_h{a.horizon}" + ("_motion" if a.motion else "")
               + ("_trans" if a.shift == "transitions" else "")
               + ("_frozen" if a.freeze_shift else "") + (f"_T{a.max_types}" if a.max_types != 200 else "")
               + ("_body" if a.body else "") + (f"_stride{a.stride}" if a.stride != 2 else ""))
    if a.ego:
        tag += "_ego" + ("_nowalls" if a.no_walls else "")
    else:
        tag += "_raw"
    if a.graded:
        tag += "_graded"
    if a.return_reward:
        tag += f"_ret{a.return_reward}"
    if a.point_reward != 1.0:
        tag += f"_pt{a.point_reward}"
    eps = run(agent, a.steps, a.seed, ego=a.ego, walls=not a.no_walls, graded=a.graded,
              return_reward=a.return_reward, point_reward=a.point_reward)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"games_{tag}_s{a.seed}.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows([("game", "return"), *enumerate(eps)])
    last = eps[-10:]
    print(f"\n{tag} seed {a.seed}: {len(eps)} games, mean return of last {len(last)} "
          f"{np.mean(last) if last else float('nan'):+.1f}  (random -20.7, human 14.6)")


if __name__ == "__main__":
    main()
