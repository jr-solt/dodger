"""Opacity brain: fading node opacity = short-term memory, links = long-term memory.

Nodes: sensory (16x16 brightness + ON change), motor (5 moves), reward, pain.

Short-term memory: every node has an opacity `a` in [0, 1]. A node that fires is
set to a = 1; all opacities fade by `decay` every tick.

Recall (long -> short): when a node fires, every node linked to it gains
opacity in proportion to the link strength. A node pushed past `fire_at`
fires too (once per frame), so recall cascades into a sequence. By default
recall does not brighten sensory nodes: when it did, remembered pixels flooded
the eye's short-term memory and every snapshot linked everything to everything.

Long-term memory: when the reward nodes fire, the current opacities are
snapshotted and each link moves toward them: W_ij += eta * a_j * (a_i - W_ij),
so it settles at "how bright i was when j was bright at reward". When the pain
nodes fire, the same snapshot pulls links into motor nodes toward -a_i, so the
move that was bright at pain is suppressed when the scene returns.

Action: the motor node that recall brightened most this frame (total opacity
would just repeat the last move, which is still bright). If recall brightened
no motor node, babble a random move. The chosen move's motor node fires, so it is in short-term memory
when reward or pain arrives.
"""
import numpy as np

from brain import Retina


class OpacityAgent:
    def __init__(self, res=32, n_actions=5, n_reward=10, n_pain=10, ticks=4,
                 decay=0.95, fire_at=0.5, eta=0.01, recall_gain=1.0,
                 motor_min=0.0, explore=0.05, reflex=0.0, reflex_white=0.06,
                 recall_into_senses=False, shape_cells=False, learn=True, seed=0):
        self.rng = np.random.default_rng(seed)
        self.retina = Retina(res)
        r = self.retina.out_res
        self.shape_cells = shape_cells
        self.n_sens = (4 if shape_cells else 2) * r * r
        self.n_mot, self.n_rew, self.n_pain = n_actions, n_reward, n_pain
        self.mot = slice(self.n_sens, self.n_sens + n_actions)
        self.rew = slice(self.mot.stop, self.mot.stop + n_reward)
        self.pain = slice(self.rew.stop, self.rew.stop + n_pain)
        self.N = self.pain.stop
        self.W = np.zeros((self.N, self.N))   # W[i, j]: firing j raises a_i
        self.a = np.zeros(self.N)
        self.ticks, self.decay, self.fire_at = ticks, decay, fire_at
        self.eta, self.gain = eta, recall_gain
        self.motor_min, self.explore = motor_min, explore
        self.reflex, self.reflex_white = reflex, reflex_white
        self.learn_on = learn
        self.recall_into_senses = recall_into_senses
        ys, xs = np.mgrid[0:res, 0:res]
        self._xs, self._ys = xs - res / 2 + 0.5, ys - res / 2 + 0.5
        self.n_babble = self.n_recall = self.n_steps = 0

    # --- long-term memory -------------------------------------------------
    def _snapshot(self, sign):
        """Move each link toward the snapshot: W_ij += eta * a_j * (s * a_i - W_ij).

        Bounded: a link settles at the typical brightness of i when j was bright
        at reward (s=+1) / pain (s=-1). Pain only rewrites links into motor nodes.
        """
        a = self.a
        rows = slice(None) if sign > 0 else self.mot
        target = sign * a[rows][:, None]
        self.W[rows] += self.eta * a[None, :] * (target - self.W[rows])
        np.fill_diagonal(self.W, 0.0)

    # --- reflex -----------------------------------------------------------
    def _reflex_move(self, frame):
        white = frame > 0.5
        if self.reflex <= 0 or white.mean() < self.reflex_white:
            return None
        cx, cy = self._xs[white].mean(), self._ys[white].mean()
        if abs(cx) >= abs(cy):
            return 1 if cx > 0 else 2             # white on right -> move left
        return 3 if cy > 0 else 4                 # white below -> move up

    def act(self, frame, reward):
        self.n_steps += 1
        # world events fire reward / pain nodes, then memory snapshot
        if reward > 0:
            self.a[self.rew] = 1.0
            if self.learn_on:
                for _ in range(int(round(reward))):
                    self._snapshot(+1)
        elif reward < 0:
            self.a[self.pain] = 1.0
            if self.learn_on:
                for _ in range(int(round(-reward))):
                    self._snapshot(-1)

        x, _, _ = self.retina(frame)
        r2 = self.retina.out_res ** 2
        sens = x[: 2 * r2] > 0.25
        if self.shape_cells:                      # innate solid / hollow detectors
            b = x[:r2].reshape(self.retina.out_res, -1) > 0.5
            p = np.pad(b, 1)
            nb = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
            sens = np.concatenate([sens, (b & nb).ravel(), (~b & nb).ravel()])
        fired_this_frame = np.zeros(self.N, bool)
        firing = np.zeros(self.N, bool)
        firing[: self.n_sens] = sens
        recalled = np.zeros(self.n_mot)           # opacity recall adds to motors
        for _ in range(self.ticks):
            self.a *= self.decay
            if not firing.any():
                break
            self.a[firing] = 1.0
            fired_this_frame |= firing
            # recall: firing nodes raise linked nodes' opacity (mean-normalized)
            drive = self.gain * self.W[:, firing].sum(axis=1) / firing.sum()
            if not self.recall_into_senses:       # else recall floods the eye
                drive[: self.n_sens] = 0.0
            recalled += drive[self.mot]
            before = self.a
            self.a = np.clip(self.a + drive, 0.0, 1.0)
            # fire only when recall pushes a node over the threshold
            firing = (self.a > self.fire_at) & (before <= self.fire_at) & ~fired_this_frame
            self.n_recall += int(firing[self.n_sens:].sum())

        m = recalled                              # not total opacity: last move lingers
        forced = self._reflex_move(frame)
        if forced is not None:
            action = forced
        elif m.max() <= self.motor_min or self.rng.random() < self.explore:
            action = int(self.rng.integers(self.n_mot))
            self.n_babble += 1
        else:
            best = np.flatnonzero(m >= m.max() - 1e-9)
            action = int(self.rng.choice(best))
        self.a[self.mot.start + action] = 1.0     # the chosen move fires
        return action


def save_opacity_maps(agent, path):
    """Long-term links from brightness pixels into each motor node."""
    import matplotlib.pyplot as plt
    r = agent.retina.out_res
    W = agent.W[agent.mot, : r * r]
    names = ["stay", "left", "right", "up", "down"]
    vmax = np.abs(W).max() + 1e-9
    fig, axes = plt.subplots(1, agent.n_mot, figsize=(3 * agent.n_mot, 3.2))
    for i, ax in enumerate(axes):
        ax.imshow(W[i].reshape(r, r), cmap="bwr", vmin=-vmax, vmax=vmax)
        ax.set_title(names[i]); ax.axis("off")
    fig.suptitle("Pixel -> motor links (red recalls the move, blue suppresses it)")
    fig.tight_layout(); fig.savefig(path, dpi=80)
    plt.close(fig)
