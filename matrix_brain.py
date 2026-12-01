"""A node-matrix brain: spiking recurrent network, reward/pain are node firings.

Per frame:
  1. The frame fires a pattern on the sensory nodes (one tick).
  2. The network runs K ticks on its own: hidden nodes fire in sequence through
     recurrent connections; motor nodes listen to sensory + hidden nodes.
  3. The motor node that fired most picks the move (none fired -> stay).

Reflex: if enough of the screen is white, the motor node pointing away from
the white is forced to fire every tick.

Reward / pain: catching food fires the reward nodes, a hit fires the pain nodes.
Learning is modulated STDP: when a post node fires right after a pre node, that
connection gets a fading tag (centered: post firing minus its target rate, so
silence after a pre spike leaves a small negative tag). Reward-node firing turns tags into strengthening,
pain-node firing into weakening. Everything is local to the connection except
the reward/pain broadcast. Thresholds adapt so each node fires at a target rate.
"""
import numpy as np

from brain import Retina


class MatrixAgent:
    def __init__(self, res=32, n_actions=5, n_hidden=256, n_reward=10, n_pain=10,
                 ticks=4, p_conn=0.2, tag_decay=0.98, lr=0.05, w_max=1.0,
                 rate_hidden=0.05, rate_motor=0.1, homeo=0.01, leak=0.5,
                 noise=0.3, reflex=0.0, reflex_white=0.06, learn=True,
                 centered=True, seed=0):
        self.rng = np.random.default_rng(seed)
        self.retina = Retina(res)
        r = self.retina.out_res
        self.n_sens = 2 * r * r                       # brightness + ON change
        self.n_hid, self.n_mot = n_hidden, n_actions
        self.n_rew, self.n_pain = n_reward, n_pain
        n_pre = self.n_sens + n_hidden
        n_post = n_hidden + n_actions
        self.mask = self.rng.random((n_post, n_pre)) < p_conn
        self.mask[n_hidden:, : self.n_sens] = True    # motor sees every pixel
        self.W = self.rng.normal(0, 1, (n_post, n_pre)) / np.sqrt(p_conn * n_pre)
        self.W *= self.mask
        self.tag = np.zeros_like(self.W)
        self.theta = np.ones(n_post)
        self.target = np.r_[np.full(n_hidden, rate_hidden), np.full(n_actions, rate_motor)]
        self.v = np.zeros(n_post)
        self.hid = np.zeros(n_hidden)
        self.ticks, self.tag_decay, self.lr, self.w_max = ticks, tag_decay, lr, w_max
        self.homeo, self.leak, self.noise = homeo, leak, noise
        self.reflex, self.reflex_white = reflex, reflex_white
        self.learn_on = learn
        self.centered = centered
        self.res = res
        ys, xs = np.mgrid[0:res, 0:res]
        self._xs, self._ys = xs - res / 2 + 0.5, ys - res / 2 + 0.5
        # last-frame firing, for inspection
        self.reward_spikes = np.zeros(n_reward)
        self.pain_spikes = np.zeros(n_pain)

    def _reflex_node(self, frame):
        """Away from white: returns motor node index, or None."""
        white = frame > 0.5
        if self.reflex <= 0 or white.mean() < self.reflex_white:
            return None
        cx, cy = self._xs[white].mean(), self._ys[white].mean()
        if abs(cx) >= abs(cy):
            return 1 if cx > 0 else 2                 # white on right -> move left
        return 3 if cy > 0 else 4                     # white below -> move up

    def act(self, frame, reward):
        x, _, _ = self.retina(frame)
        r2 = self.retina.out_res ** 2
        sens = (x[: 2 * r2] > 0.25).astype(float)     # brightness + ON channels

        # reward / pain nodes fire on world events (one tick, start of frame)
        self.reward_spikes = np.full(self.n_rew, float(reward > 0))
        self.pain_spikes = np.full(self.n_pain, float(reward < 0))
        m = (self.reward_spikes.mean() - self.pain_spikes.mean()) * abs(reward)
        if self.learn_on and m != 0:
            self.W += self.lr * m * self.tag * self.mask
            np.clip(self.W, -self.w_max, self.w_max, out=self.W)

        forced = self._reflex_node(frame)
        counts = np.zeros(self.n_mot)
        pre_sens = sens
        for _ in range(self.ticks):
            pre = np.concatenate([pre_sens, self.hid])
            self.v = self.leak * self.v + self.W @ pre \
                + self.rng.normal(0, self.noise, self.v.shape)
            spk = (self.v > self.theta).astype(float)
            if forced is not None:
                spk[self.n_hid + forced] = 1.0
            self.v[spk > 0] = 0.0
            self.hid = spk[: self.n_hid]
            counts += spk[self.n_hid:]
            if self.learn_on:
                self.tag *= self.tag_decay
                if self.centered:                      # post vs its usual rate
                    self.tag += np.outer(spk - self.target, pre)
                else:
                    fired = np.flatnonzero(spk)
                    if fired.size:
                        self.tag[fired] += pre        # pre (t-1) -> post (t)
            self.theta += self.homeo * (spk - self.target)
            pre_sens = np.zeros_like(sens)            # input only on first tick
        if counts.max() == 0:
            return 0
        best = np.flatnonzero(counts == counts.max())
        return int(self.rng.choice(best))


def save_motor_maps(agent, path):
    """Direct sensory->motor weights (brightness part) for each move."""
    import matplotlib.pyplot as plt
    r = agent.retina.out_res
    W = agent.W[agent.n_hid:, : r * r]
    names = ["stay", "left", "right", "up", "down"]
    vmax = np.abs(W).max() + 1e-9
    fig, axes = plt.subplots(1, agent.n_mot, figsize=(3 * agent.n_mot, 3.2))
    for i, ax in enumerate(axes):
        ax.imshow(W[i].reshape(r, r), cmap="bwr", vmin=-vmax, vmax=vmax)
        ax.set_title(names[i]); ax.axis("off")
    fig.suptitle("Pixel -> motor weights (red excites, blue inhibits)")
    fig.tight_layout(); fig.savefig(path, dpi=80)
    plt.close(fig)
