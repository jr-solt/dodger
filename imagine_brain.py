"""Imagination brain: recognise -> predict reward/pain -> imagine moves -> act.

Perception: the patch layer from patch_brain (novelty-grown 5x5 patch types,
shared by every position). Feature nodes = (patch type, patch position) on the
14x14 patch grid, with fading opacity (short-term memory).

Outcome links (long-term memory): every frame, each feature's links to the
reward and pain nodes move toward what actually happened (1 if they fired,
else 0), weighted by the feature's opacity. Because opacity fades instead of
vanishing, features from a few frames earlier also learn to predict the
reward/pain that followed: "small solid ball near centre" -> pain is coming.
These links don't depend on the move made, so no move can lock in.

Imagination: for each move, slide the feature-opacity map the way repeating
that move for `horizon` frames would slide the view (built in: `shift` grid
cells per frame; moving left slides the view right). Score = predicted reward
minus predicted pain of the imagined map. The best move wins. Imagined maps sit
in a separate buffer: they never grow nodes or change links.

Phases: for `pretrain` steps the agent only watches (random moves); patch types
grow and outcome links already learn.
"""
import numpy as np

from patch_brain import PatchAgent

# image-grid shift (rows, cols) of the view per move: 0 stay, 1 left, 2 right, 3 up, 4 down
VIEW_SHIFT = np.array([[0, 0], [0, 1], [0, -1], [1, 0], [-1, 0]])


class ImagineAgent(PatchAgent):
    def __init__(self, horizon=4, shift=1, feat_decay=0.6, eta=0.005,
                 explore=0.05, pretrain=20000, learn=True, reflex=0.0, seed=0,
                 **patch_kw):
        super().__init__(mode="direct", feat_decay=feat_decay, explore=explore,
                         pretrain=pretrain, learn=learn, reflex=reflex, seed=seed,
                         **patch_kw)
        g = self.n_pos
        self.F = np.zeros((self.max_types, g, g))      # feature opacity map
        self.w_pain = np.zeros((self.max_types, g, g))
        self.w_rew = np.zeros((self.max_types, g, g))
        self.horizon, self.shift, self.eta_o = horizon, shift, eta
        self.last_scores = np.zeros(self.n_mot)

    @staticmethod
    def _slide(F, dr, dc):
        out = np.zeros_like(F)
        g = F.shape[1]
        rs, rd = (slice(0, g - dr), slice(dr, g)) if dr >= 0 else (slice(-dr, g), slice(0, g + dr))
        cs, cd = (slice(0, g - dc), slice(dc, g)) if dc >= 0 else (slice(-dc, g), slice(0, g + dc))
        out[:, rd, cd] = F[:, rs, cs]
        return out

    def imagine(self):
        """Predicted (reward - pain) of the view after repeating each move."""
        n = self.n_types
        F = self.F[:n]
        value = self.w_rew[:n] - self.w_pain[:n]
        k = int(round(self.horizon * self.shift))
        scores = np.empty(self.n_mot)
        for mv, (dr, dc) in enumerate(VIEW_SHIFT):
            scores[mv] = (self._slide(F, dr * k, dc * k) * value).sum()
        return scores

    def act(self, frame, reward):
        self.t += 1
        # outcome links learn from what really happened (opacity-weighted delta rule)
        if self.learn_on:
            pain, rew = float(reward < 0) * abs(reward), float(reward > 0) * reward
            n = self.n_types
            F = self.F[:n]
            self.w_pain[:n] += self.eta_o * F * (pain - self.w_pain[:n])
            self.w_rew[:n] += self.eta_o * F * (rew - self.w_rew[:n])

        self.see(frame, grow=self.learn_on)            # light patch types
        self.F *= self.feat_decay
        if self.lit_pos.size:
            r, c = self.lit_pos // self.n_pos, self.lit_pos % self.n_pos
            self.F[self.lit_types, r, c] = 1.0

        forced = self._reflex_move(frame)
        if forced is not None:
            return forced
        if self.t <= self.pretrain or self.rng.random() < self.explore:
            return int(self.rng.integers(self.n_mot))
        s = self.imagine()
        self.last_scores = s
        best = np.flatnonzero(s >= s.max() - 1e-12)
        return int(self.rng.choice(best))


def save_outcome_maps(agent, path):
    """Predicted pain/reward per patch type (summed over positions), top types."""
    import matplotlib.pyplot as plt
    n = agent.n_types
    net = (agent.w_rew[:n] - agent.w_pain[:n]).sum(axis=(1, 2))
    order = np.argsort(net)
    pick = np.r_[order[:10], order[-10:]]
    fig, axes = plt.subplots(2, 10, figsize=(12, 3.2))
    for ax, i in zip(axes.ravel(), pick):
        ax.imshow(agent.T[i].reshape(agent.patch, agent.patch), cmap="gray", vmin=0)
        ax.set_title(f"{net[i]:+.2f}", fontsize=8, color="red" if net[i] < 0 else "green")
        ax.axis("off")
    fig.suptitle("Patch types most linked to pain (top) and reward (bottom)")
    fig.tight_layout(); fig.savefig(path, dpi=80)
    plt.close(fig)
