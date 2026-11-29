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

With `shared_error=True` the links instead learn from one shared error: the whole
lit pattern makes one prediction, and every lit feature is corrected by the same
broadcast error (Rescorla-Wagner). Features shared by food and foe then can't
explain both outcomes, so the credit moves to the features that tell them apart.

Imagination: for each move, slide the feature-opacity map the way repeating
that move for `horizon` frames would slide the view (built in: `shift` grid
cells per frame; moving left slides the view right). Score = predicted reward
minus predicted pain of the imagined map. The best move wins. Imagined maps sit
in a separate buffer: they never grow nodes or change links.

Learned shift (`shift_mode="learned"`): instead of the built-in slide, learn how
each move moves each patch type. If type k is lit at p and, after move m, lit at
p+d on the next frame, the link K[m, k, d] strengthens (local co-firing). Types
partly encode size, so close balls can learn bigger shifts; the "stay" kernel
also learns the balls' own drift and growth. Imagination spreads the opacity map
through the learned kernel `horizon` times.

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
                 shift_mode="builtin", reach=4, shift_lr=0.01, refresh=100,
                 shared_error=False, rw_lr=0.05,
                 **patch_kw):
        super().__init__(mode="direct", feat_decay=feat_decay, explore=explore,
                         pretrain=pretrain, learn=learn, reflex=reflex, seed=seed,
                         **patch_kw)
        g = self.n_pos
        M = self.max_feat_types()
        self.F = np.zeros((M, g, g))                   # feature opacity map
        self.w_pain = np.zeros((M, g, g))
        self.w_rew = np.zeros((M, g, g))
        self.horizon, self.shift, self.eta_o = horizon, shift, eta
        self.shared_error, self.rw_lr = shared_error, rw_lr
        self.last_scores = np.zeros(self.n_mot)
        # learned shift: K[move, type, d] ~ P(type lit at p+d next frame | lit at p, move)
        self.shift_mode, self.shift_lr, self.refresh = shift_mode, shift_lr, refresh
        self.VK = None
        r = np.arange(-reach, reach + 1)
        self.D = np.array([(dr, dc) for dr in r for dc in r])
        self.K = np.zeros((self.n_mot, M, len(self.D)))
        self.B_prev = None                             # last frame's lit features (0/1)
        self.prev_action = None

    # --- feature layer (overridden by ObjectAgent) ---------------------------
    def max_feat_types(self):
        return self.max_types

    def n_feat_types(self):
        return self.n_types

    def feature_map(self, frame):
        """Binary map of lit features: (feature type, row, col)."""
        self.see(frame, grow=self.learn_on)            # light patch types
        B = np.zeros_like(self.F)
        if self.lit_pos.size:
            r, c = self.lit_pos // self.n_pos, self.lit_pos % self.n_pos
            B[self.lit_types, r, c] = 1.0
        return B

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
        if self.shift_mode == "learned":
            return self._imagine_learned()
        n = self.n_feat_types()
        F = self.F[:n]
        value = self.w_rew[:n] - self.w_pain[:n]
        k = int(round(self.horizon * self.shift))
        scores = np.empty(self.n_mot)
        for mv, (dr, dc) in enumerate(VIEW_SHIFT):
            scores[mv] = (self._slide(F, dr * k, dc * k) * value).sum()
        return scores

    def _learn_shift(self, B):
        """Local co-firing: type k lit at p, then at p+d after move m."""
        if self.B_prev is None or self.prev_action is None:
            return
        n = self.n_feat_types()
        prev = self.B_prev[:n]
        idx = np.flatnonzero(prev.any(axis=(1, 2)))
        if idx.size == 0:
            return
        P, C = prev[idx], B[idx]
        cnt = P.sum(axis=(1, 2))
        ov = np.empty((idx.size, len(self.D)))
        for j, (dr, dc) in enumerate(self.D):
            ov[:, j] = (self._slide(P, dr, dc) * C).sum(axis=(1, 2)) / cnt
        K = self.K[self.prev_action]
        K[idx] += self.shift_lr * (ov - K[idx])

    def _refresh_lookahead(self):
        """VK[m, k, p] = expected value at p after `horizon` frames of move m.

        = sum_d K^horizon[m, k, d] * value_k(p + d), via FFT. Kernels and outcome
        links change slowly, so this is recomputed every `refresh` steps.
        """
        n, g = self.n_feat_types(), self.n_pos
        reach = int(np.abs(self.D).max())
        N = g + 2 * reach * self.horizon                  # no wrap-around into the crop
        V = np.zeros((n, N, N))
        V[:, :g, :g] = self.w_rew[:n] - self.w_pain[:n]
        Vh = np.fft.rfft2(V)
        still = (np.abs(self.D).sum(1) == 0)
        self.VK = np.zeros((self.n_mot, self.max_feat_types(), g, g))
        for mv in range(self.n_mot):
            K = self.K[mv, :n]
            tot = K.sum(axis=1, keepdims=True)
            K = np.where(tot > 0, K / np.maximum(tot, 1e-12), still[None])  # unseen: stay put
            Kf = np.zeros((n, N, N))
            Kf[:, (-self.D[:, 0]) % N, (-self.D[:, 1]) % N] = K   # flipped: correlation
            self.VK[mv, :n] = np.fft.irfft2(Vh * np.fft.rfft2(Kf) ** self.horizon,
                                            s=(N, N))[:, :g, :g]

    def _imagine_learned(self):
        if self.VK is None or self.t % self.refresh == 0:
            self._refresh_lookahead()
        n = self.n_feat_types()
        return np.einsum("kij,mkij->m", self.F[:n], self.VK[:, :n])

    def act(self, frame, reward):
        self.t += 1
        # outcome links learn from what really happened (opacity-weighted delta rule)
        if self.learn_on:
            pain, rew = float(reward < 0) * abs(reward), float(reward > 0) * reward
            n = self.n_feat_types()
            F = self.F[:n]
            if self.shared_error:
                # one prediction from the whole lit pattern; every lit feature is
                # corrected by the same broadcast error (Rescorla-Wagner / NLMS)
                norm = (F * F).sum() + 1e-6
                for w, out in ((self.w_pain, pain), (self.w_rew, rew)):
                    err = out - (F * w[:n]).sum()
                    w[:n] += self.rw_lr * err * F / norm
            else:
                self.w_pain[:n] += self.eta_o * F * (pain - self.w_pain[:n])
                self.w_rew[:n] += self.eta_o * F * (rew - self.w_rew[:n])

        B = self.feature_map(frame)
        self.F *= self.feat_decay
        np.maximum(self.F, B, out=self.F)
        if self.shift_mode == "learned" and self.learn_on:
            self._learn_shift(B)
        self.B_prev = B

        forced = self._reflex_move(frame)
        if forced is not None:
            action = forced
        elif self.t <= self.pretrain or self.rng.random() < self.explore:
            action = int(self.rng.integers(self.n_mot))
        else:
            s = self.imagine()
            self.last_scores = s
            best = np.flatnonzero(s >= s.max() - 1e-12)
            action = int(self.rng.choice(best))
        self.prev_action = action
        return action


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


class ObjectAgent(ImagineAgent):
    """Imagination brain whose features are grown object nodes, not patch types.

    Object layer ("patch of patches"): at each lit patch position, the patch types
    lit in a `obj_win` x `obj_win` window around it form a vector. Object types grow
    by novelty from these vectors (cosine < `obj_new_at` -> new type) and are shared
    by every position; they only start growing after `obj_start` steps, once the
    patch vocabulary has settled. Outcome links and the learned shift then work on
    (object type, position).
    """

    def __init__(self, obj_win=7, obj_new_at=0.6, obj_lr=0.02, max_obj=300,
                 obj_start=5000, **kw):
        self.obj_win, self.obj_new_at, self.obj_lr = obj_win, obj_new_at, obj_lr
        self.obj_start = obj_start
        self.max_obj = max_obj
        super().__init__(**kw)
        self.O = np.zeros((max_obj, self.max_types))   # object prototypes (unit)
        self.n_obj = 0
        self.lit_obj = self.lit_obj_pos = np.zeros(0, int)

    def max_feat_types(self):
        return self.max_obj

    def n_feat_types(self):
        return self.n_obj

    def _window_counts(self, Bp):
        """Per position: patch types lit within the window (box sum)."""
        h = self.obj_win // 2
        g = self.n_pos
        P = np.pad(Bp, ((0, 0), (h + 1, h), (h + 1, h)))
        C = P.cumsum(1).cumsum(2)
        w = self.obj_win
        return C[:, w:w + g, w:w + g] - C[:, :g, w:w + g] - C[:, w:w + g, :g] + C[:, :g, :g]

    def feature_map(self, frame):
        self.see(frame, grow=self.learn_on)
        g, n = self.n_pos, self.n_types
        B = np.zeros_like(self.F)
        self.lit_obj = self.lit_obj_pos = np.zeros(0, int)
        if self.lit_pos.size == 0 or n == 0:
            return B
        Bp = np.zeros((n, g, g))
        Bp[self.lit_types, self.lit_pos // g, self.lit_pos % g] = 1.0
        H = self._window_counts(Bp)
        pos = np.unique(self.lit_pos)
        X = np.zeros((pos.size, self.max_types))
        X[:, :n] = H[:, pos // g, pos % g].T
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        if self.n_obj:
            sim = X @ self.O[: self.n_obj].T
            best = sim.argmax(1)
            bsim = sim[np.arange(pos.size), best]
        else:
            best = np.zeros(pos.size, int)
            bsim = np.full(pos.size, -1.0)
        grow = self.learn_on and self.t > self.obj_start   # patch vocabulary first
        novel = np.flatnonzero(bsim < self.obj_new_at)
        if grow and novel.size and self.n_obj < self.max_obj:
            i = novel[0]
            self.O[self.n_obj] = X[i]
            best[i], bsim[i] = self.n_obj, 1.0
            self.n_obj += 1
        ok = bsim >= self.obj_new_at
        if grow and ok.any():
            np.add.at(self.O, best[ok], self.obj_lr * (X[ok] - self.O[best[ok]]))
            u = np.unique(best[ok])
            self.O[u] /= np.linalg.norm(self.O[u], axis=1, keepdims=True)
        self.lit_obj, self.lit_obj_pos = best[ok], pos[ok]
        B[self.lit_obj, self.lit_obj_pos // g, self.lit_obj_pos % g] = 1.0
        return B
