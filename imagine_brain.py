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

Chained value (`chain`, 0 = off): outcome links also learn from the next
frame's own prediction (TD), so value reaches balls that are still far.
`chain_mode="global"` bootstraps from the whole next scene; `"local"` keeps
separate long-run links that bootstrap only from what lights nearby next frame
(the same ball), so food's value can't leak onto a foe that is close at the
same time.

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

Type transitions (`shift_mode="transitions"`): learn K[m, k, k2, d] instead: type
k lit at p, then type k2 lit at p+d after move m. Motion smaller than a grid cell
shows up as a type change in place, and growing balls change type; both are
invisible to the same-type shift. Imagination runs the value map backwards
through the normalised transitions `horizon` times.

Phases: for `pretrain` steps the agent only watches (random moves); patch types
grow and outcome links already learn.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from patch_brain import PatchAgent

# image-grid shift (rows, cols) of the view per move: 0 stay, 1 left, 2 right, 3 up, 4 down
VIEW_SHIFT = np.array([[0, 0], [0, 1], [0, -1], [1, 0], [-1, 0]])


class ImagineAgent(PatchAgent):
    def __init__(self, horizon=4, shift=1, feat_decay=0.6, eta=0.005,
                 explore=0.05, pretrain=20000, learn=True, reflex=0.0, seed=0,
                 shift_mode="builtin", reach=4, shift_lr=0.01, refresh=100,
                 trans_reach=2, freeze_shift=False,
                 shared_error=False, rw_lr=0.05, chain=0.0, chain_mode="global",
                 chain_win=5, delay=1, **patch_kw):
        super().__init__(mode="direct", feat_decay=feat_decay, explore=explore,
                         pretrain=pretrain, learn=learn, reflex=reflex, seed=seed,
                         **patch_kw)
        g = self.n_pos
        M = self.max_feat_types()
        self.F = np.zeros((M, g, g))                   # feature opacity map
        self.w_pain = np.zeros((M, g, g))
        self.w_rew = np.zeros((M, g, g))
        self.horizon, self.shift, self.eta_o = horizon, shift, eta
        self.shared_error, self.rw_lr, self.chain = shared_error, rw_lr, chain
        self.chain_mode, self.chain_win = chain_mode, chain_win
        # outcome delay: real outcomes are linked to the map from `delay` frames
        # before (1 = the frame just before)
        self.delay, self.F_hist = delay, []
        # local chain: separate long-run links, learned from nearby next-frame value
        self.c_pain = np.zeros((M, g, g))
        self.c_rew = np.zeros((M, g, g))
        self.last_scores = np.zeros(self.n_mot)
        # learned shift: K[move, type, d] ~ P(type lit at p+d next frame | lit at p, move)
        self.shift_mode, self.shift_lr, self.refresh = shift_mode, shift_lr, refresh
        # freeze_shift: learn the shift only while watching (random moves); once the
        # brain acts, its moves follow the ball and would confound the transitions
        self.freeze_shift = freeze_shift
        self.VK = None
        r = np.arange(-reach, reach + 1)
        self.D = np.array([(dr, dc) for dr in r for dc in r])
        self.K = np.zeros((self.n_mot, M, len(self.D)))
        # type transitions: KT[move, k, k2, d] ~ type k2 lit at p+d after k at p
        if shift_mode == "transitions":
            r = np.arange(-trans_reach, trans_reach + 1)
            self.Dt = np.array([(dr, dc) for dr in r for dc in r])
            self.KT = np.zeros((self.n_mot, M, M, len(self.Dt)), np.float32)
        self.B_prev = None                             # last frame's lit features (0/1)
        self.prev_action = None

    def value(self, n):
        """Predicted reward - pain per (feature type, position)."""
        v = self.w_rew[:n] - self.w_pain[:n]
        if self.chain_mode == "local" and self.chain > 0:
            v = v + self.c_rew[:n] - self.c_pain[:n]
        return v

    def _box(self, X):
        """Sum over a chain_win x chain_win window of grid cells (same size out)."""
        h, g, w = self.chain_win // 2, X.shape[-1], self.chain_win
        P = np.pad(X, ((h + 1, h), (h + 1, h)))
        C = P.cumsum(0).cumsum(1)
        return C[w:w + g, w:w + g] - C[:g, w:w + g] - C[w:w + g, :g] + C[:g, :g]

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
        if self.shift_mode in ("learned", "transitions"):
            return self._imagine_learned()
        n = self.n_feat_types()
        F = self.F[:n]
        value = self.value(n)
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

    def _learn_trans(self, B):
        """Local co-firing across types: type k lit at p, then type k2 at p+d after
        move m. Catches motion smaller than a grid cell (the patch changes type in
        place) and balls that change type as they grow."""
        if self.B_prev is None or self.prev_action is None:
            return
        n, g = self.n_feat_types(), self.n_pos
        prev = self.B_prev[:n]
        idx = np.flatnonzero(prev.any(axis=(1, 2)))
        if idx.size == 0:
            return
        P = prev[idx]
        cnt = P.sum(axis=(1, 2))[:, None]
        Bn = B[:n].reshape(n, g * g).T
        O = np.empty((idx.size, n, len(self.Dt)), np.float32)
        for j, (dr, dc) in enumerate(self.Dt):
            O[:, :, j] = (self._slide(P, dr, dc).reshape(idx.size, -1) @ Bn) / cnt
        K = self.KT[self.prev_action]
        K[idx, :n] += self.shift_lr * (O - K[idx, :n])

    def _refresh_transitions(self):
        """VK[m] = value after `horizon` frames of move m, run backwards through
        the normalised type transitions: V(k, p) <- sum_{k2, d} KT(k->k2, d) V(k2, p+d)."""
        n, g = self.n_feat_types(), self.n_pos
        still = np.flatnonzero((self.Dt == 0).all(1))[0]
        self.VK = np.zeros((self.n_mot, self.max_feat_types(), g, g))
        V0 = self.value(n)
        for mv in range(self.n_mot):
            K = self.KT[mv, :n, :n].astype(float)
            tot = K.sum(axis=(1, 2))
            K /= np.maximum(tot, 1e-12)[:, None, None]
            unseen = np.flatnonzero(tot <= 0)
            K[unseen, unseen, still] = 1.0                 # unseen: stays as it is
            V = V0
            for _ in range(self.horizon):
                Vn = np.zeros((n, g * g))
                for j, (dr, dc) in enumerate(self.Dt):
                    Vn += K[:, :, j] @ self._slide(V, -dr, -dc).reshape(n, -1)
                V = Vn.reshape(n, g, g)
            self.VK[mv, :n] = V

    def _refresh_lookahead(self):
        """VK[m, k, p] = expected value at p after `horizon` frames of move m.

        = sum_d K^horizon[m, k, d] * value_k(p + d), via FFT. Kernels and outcome
        links change slowly, so this is recomputed every `refresh` steps.
        """
        n, g = self.n_feat_types(), self.n_pos
        reach = int(np.abs(self.D).max())
        N = g + 2 * reach * self.horizon                  # no wrap-around into the crop
        V = np.zeros((n, N, N))
        V[:, :g, :g] = self.value(n)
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
            if self.shift_mode == "transitions":
                self._refresh_transitions()
            else:
                self._refresh_lookahead()
        n = self.n_feat_types()
        return np.einsum("kij,mkij->m", self.F[:n], self.VK[:, :n])

    def act(self, frame, reward):
        self.t += 1
        F_old = None
        if self.learn_on:
            self.F_hist.append(self.F.copy())
            self.F_hist = self.F_hist[-self.delay:]
            F_old = self.F_hist[-1]
        B = self.feature_map(frame)
        self.F *= self.feat_decay
        np.maximum(self.F, B, out=self.F)
        if self.learn_on:
            self._learn_outcomes(F_old, reward)
        shift_on = self.learn_on and not (self.freeze_shift and self.t > self.pretrain)
        if self.shift_mode == "learned" and shift_on:
            self._learn_shift(B)
        elif self.shift_mode == "transitions" and shift_on:
            self._learn_trans(B)
        self.B_prev = B

        action = self.decide(frame)
        self.prev_action = action
        return action

    def _learn_outcomes(self, F_old, reward):
        """Last frame's opacity map learns to predict what happened.

        Chained value (`chain > 0`): the target is what happened now plus `chain`
        times what the current pattern predicts (local TD): "this leads to
        something that leads to food". After a reward or pain event the chain is
        cut (the ball that caused it is gone).
        """
        pain, rew = float(reward < 0) * abs(reward), float(reward > 0) * reward
        n = self.n_feat_types()
        F, F_now = F_old[:n], self.F[:n]
        local = self.chain_mode == "local" and self.chain > 0
        boot = self.chain if (reward == 0 and not local) else 0.0
        # Delay: up close food and foe look alike (a ring wider than the view is
        # nearly all white), so outcomes are linked to the map `delay` frames
        # earlier, when they still look different (and dodging is still possible).
        maps = self.F_hist + [self.F]
        if len(maps) > self.delay:
            Fi, Fi_next = maps[0][:n], maps[1][:n]
        else:
            Fi, Fi_next = F, F_now
        if self.shared_error:
            # one prediction from the whole lit pattern; every lit feature is
            # corrected by the same broadcast error (Rescorla-Wagner / NLMS)
            norm = (Fi * Fi).sum() + 1e-6
            for w, out in ((self.w_pain, pain), (self.w_rew, rew)):
                target = out + (boot * (Fi_next * w[:n]).sum() if boot else 0.0)
                err = target - (Fi * w[:n]).sum()
                w[:n] += self.rw_lr * err * Fi / norm
        else:
            for w, out in ((self.w_pain, pain), (self.w_rew, rew)):
                target = out + (boot * (F_now * w[:n]).sum() / max(F_now.sum(), 1e-6)
                                if boot else 0.0)
                w[:n] += self.eta_o * F * (target - w[:n])
        if local:
            # Local chain: around each position, the old pattern's long-run
            # prediction moves toward chain x (immediate + long-run) value of what
            # lights nearby on the next frame, i.e. mostly the same ball. A shared
            # error per neighbourhood, so a food ball's future can't leak onto a
            # foe elsewhere in the view.
            # Mean value per lit cell (not sums): an approaching ball lights more
            # cells each frame, and sums would then grow geometrically.
            act_old = self._box(F.sum(0)) + 1e-6
            act_now = self._box(F_now.sum(0)) + 1e-6
            for c, w in ((self.c_pain, self.w_pain), (self.c_rew, self.w_rew)):
                nxt = self._box((F_now * (w[:n] + c[:n])).sum(0)) / act_now
                old = self._box((F * c[:n]).sum(0)) / act_old
                c[:n] += self.rw_lr * F * (self.chain * nxt - old)[None]

    def decide(self, frame):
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
    net = agent.value(n).sum(axis=(1, 2))
    order = np.argsort(net)
    pick = np.r_[order[:10], order[-10:]]
    fig, axes = plt.subplots(2, 10, figsize=(12, 3.2))
    for ax, i in zip(axes.ravel(), pick):
        ax.imshow(agent.T[i][: agent.patch ** 2].reshape(agent.patch, agent.patch), cmap="gray", vmin=0)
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

    Top-down feedback (`topdown`): separate object -> patch type -> pixel synapses,
    learned by co-firing, let a cue alone light an image (`recall`, `cue_value`,
    `complete`).
    """

    def __init__(self, obj_win=7, obj_new_at=0.6, obj_lr=0.02, max_obj=300,
                 obj_start=5000, topdown=True, td_lr=0.01, **kw):
        self.obj_win, self.obj_new_at, self.obj_lr = obj_win, obj_new_at, obj_lr
        self.obj_start = obj_start
        self.max_obj = max_obj
        super().__init__(**kw)
        self.O = np.zeros((max_obj, self.max_types))   # object prototypes (unit)
        self.n_obj = 0
        self.lit_obj = self.lit_obj_pos = np.zeros(0, int)
        self.topdown, self.td_lr = topdown, td_lr
        if topdown:
            self.init_topdown()

    # --- top-down feedback ----------------------------------------------------
    # Separate feedback synapses, learned by co-firing like the forward ones:
    #   object -> patch types: G[o, k, dy, dx] ~ P(type k lit at offset (dy, dx)
    #                          from where object o is lit)
    #   patch type -> pixels : Tdown[k] ~ mean pixels of the patches k lit on
    # Lighting an object node alone (a cue) then runs down to a pixel image.
    def init_topdown(self):
        self.topdown = True
        self.td_lr = getattr(self, "td_lr", 0.01)
        w = self.obj_win
        self.Tdown = np.zeros((self.max_types, self.patch * self.patch), np.float32)
        self.G = np.zeros((self.max_obj, self.max_types, w, w), np.float32)
        self.td_seen = np.zeros(self.max_obj)          # frames each object was learned on

    def _windows(self, Bp, r, c):
        """Patch-type maps (n, w, w) around grid positions (r, c)."""
        h = self.obj_win // 2
        P = np.pad(Bp, ((0, 0), (h, h), (h, h)))
        W = sliding_window_view(P, (self.obj_win, self.obj_win), axis=(1, 2))
        return W[:, r, c].transpose(1, 0, 2, 3)

    def _learn_topdown(self, Bp):
        lr, n = self.td_lr, Bp.shape[0]
        k, inv = np.unique(self.lit_types, return_inverse=True)
        H = np.zeros((k.size, inv.size), np.float32)   # which lit patch -> which type
        H[inv, np.arange(inv.size)] = 1.0
        H /= H.sum(1, keepdims=True)
        self.Tdown[k] += lr * (H @ self.lit_raw - self.Tdown[k])
        if self.lit_obj.size == 0:
            return
        g = self.n_pos
        X = self._windows(Bp, self.lit_obj_pos // g, self.lit_obj_pos % g)
        o, inv = np.unique(self.lit_obj, return_inverse=True)
        H = np.zeros((o.size, inv.size), np.float32)
        H[inv, np.arange(inv.size)] = 1.0
        H /= H.sum(1, keepdims=True)
        mean = (H @ X.reshape(inv.size, -1).astype(np.float32)).reshape(o.size, *X.shape[1:])
        self.G[o, :n] += lr * (mean - self.G[o, :n])
        self.td_seen[o] += 1

    def type_map(self, cue, at=None):
        """Top-down: light object nodes (cue: {object: strength}) at grid position
        `at` (default centre) and return the patch-type activations (n, g, g)."""
        g, n, h = self.n_pos, self.n_types, self.obj_win // 2
        r, c = at if at is not None else (g // 2, g // 2)
        A = np.zeros((n, g + 2 * h, g + 2 * h))
        for o, s in cue.items():
            np.maximum(A[:, r:r + 2 * h + 1, c:c + 2 * h + 1], s * self.G[o, :n],
                       out=A[:, r:r + 2 * h + 1, c:c + 2 * h + 1])
        return A[:, h:h + g, h:h + g]

    def render_types(self, A, sharp=0.0):
        """Patch-type activations (n, g, g) -> pixels through the type->pixel
        synapses; overlapping patches average. sharp > 0: a position fires if its
        summed type activation (chance that anything is there) is at least
        `sharp`, and then only its strongest type (one instance, not a blur)."""
        g, p, s = self.n_pos, self.patch, self.stride
        if sharp > 0 and A.shape[0]:
            k = A.argmax(0)
            on = A.sum(0) >= sharp
            A = np.zeros_like(A)
            r, c = np.nonzero(on)
            A[k[r, c], r, c] = 1.0
        res = getattr(self, "res", 32)                  # last row/col may lie outside every patch
        Q = np.einsum("kij,kq->ijq", A, self.Tdown[: A.shape[0]])
        img, cov = np.zeros((res, res)), np.zeros((res, res))
        for dy in range(p):
            for dx in range(p):
                img[dy:dy + s * g:s, dx:dx + s * g:s] += Q[:, :, dy * p + dx]
                cov[dy:dy + s * g:s, dx:dx + s * g:s] += 1
        return img / np.maximum(cov, 1)

    def recall(self, cue, at=None, sharp=0.0):
        """Imagine from a cue alone: an object index, or {object: strength}."""
        if not isinstance(cue, dict):
            cue = {int(cue): 1.0}
        return self.render_types(self.type_map(cue, at), sharp)

    def cue_value(self, sign=1, top=3):
        """The objects the brain values most (sign=1, 'something good') or least
        (sign=-1, 'something bad'): mean value over positions where it was learned."""
        n = self.n_obj
        v = self.value(n).reshape(n, -1)
        seen = (v != 0).sum(1)
        mv = np.where(seen > 0, v.sum(1) / np.maximum(seen, 1), 0.0)
        mv[self.td_seen[:n] < 20] = 0.0               # too rarely seen to recall
        order = np.argsort(-sign * mv)[:top]
        return [(int(o), float(mv[o])) for o in order]

    def complete(self, frame, steps=1, sharp=0.0, mask=None):
        """Pattern completion: objects lit by a partial view feed back down and
        fill in what they expect around them; with steps > 1 the filled-in image
        is seen again (settling into an attractor). mask: pixels actually seen
        (kept as seen); elsewhere the top-down image. Returns the image."""
        learn, self.learn_on = self.learn_on, False
        seen = np.ones_like(frame, bool) if mask is None else mask
        img = frame
        for _ in range(steps):
            self.feature_map(img)
            g = self.n_pos
            A = np.zeros((self.n_types, g, g))
            for o, p in zip(self.lit_obj, self.lit_obj_pos):
                np.maximum(A, self.type_map({o: 1.0}, (p // g, p % g)), out=A)
            img = np.where(seen, frame, self.render_types(A, sharp))
        self.learn_on = learn
        return img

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
        if self.learn_on and getattr(self, "topdown", False):
            self._learn_topdown(Bp)
        return B


class HabitAgent(ObjectAgent):
    """Object brain + habits: "this salient object here -> this move" shortcuts.

    Key: the most salient lit object right now (the lit object feature with the
    strongest predicted reward or pain), as (object type, region of a 4x4 grid).
    Whole scenes almost never repeat (median best match 0.36), so habits keyed on
    whole scenes never collected votes; a salient-object key recurs often.

    Forming: a decision counts when imagination clearly preferred one move (its
    margin over the median move beats the running average margin), or when it
    came from a habit. It then waits up to `window` frames:
      pain            -> that move's vote -1
      reward          -> +1
      window passes   -> +`safe_vote` (nothing bad happened)
    Votes are only written from real outcomes, never from imagination.

    Using: if the key's top move has >= `min_votes` and twice the runner-up,
    take it without imagining.
    """

    def __init__(self, window=6, safe_vote=0.25, min_votes=3.0, habits=True, **kw):
        super().__init__(**kw)
        self.window, self.safe_vote, self.min_votes = window, safe_vote, min_votes
        self.habits_on = habits
        self.HV = np.zeros((self.max_obj * 16, self.n_mot))   # key -> move votes
        self.pending = []            # [key, move, frames left]
        self.margin_avg = 0.0
        self.n_habit_moves = self.n_imagined = 0
        self.use_imagination = True

    @property
    def n_habits(self):
        return int((np.abs(self.HV).sum(1) > 0).sum())

    def _key(self):
        n = self.n_obj
        if n == 0 or self.B_prev is None:
            return None
        sal = self.B_prev[:n] * np.abs(self.value(n))
        i = int(sal.argmax())
        if sal.flat[i] <= 1e-6:
            return None
        k, r, c = np.unravel_index(i, sal.shape)
        reg = self.region
        return int(k * 16 + reg[r] * 4 + reg[c])

    def _settle(self, reward):
        """Real outcomes write votes into the pending decisions."""
        keep = []
        for key, move, left in self.pending:
            if reward < 0:
                self.HV[key, move] -= 1.0
            elif reward > 0:
                self.HV[key, move] += 1.0
            elif left <= 1:
                self.HV[key, move] += self.safe_vote
            else:
                keep.append([key, move, left - 1])
        self.pending = keep if reward == 0 else []

    def act(self, frame, reward):
        if self.habits_on and self.learn_on:
            self._settle(reward)
        return super().act(frame, reward)

    def decide(self, frame):
        forced = self._reflex_move(frame)
        if forced is not None:
            return forced
        if self.t <= self.pretrain or self.rng.random() < self.explore:
            return int(self.rng.integers(self.n_mot))
        key = self._key() if self.habits_on else None
        if key is not None:
            v = np.sort(self.HV[key])
            if v[-1] >= self.min_votes and v[-1] >= 2 * max(v[-2], 0):
                move = int(self.HV[key].argmax())
                self.n_habit_moves += 1
                if self.learn_on:
                    self.pending.append([key, move, self.window])
                return move
        if not self.use_imagination:
            return int(self.rng.integers(self.n_mot))
        s = self.imagine()
        self.last_scores = s
        self.n_imagined += 1
        best = np.flatnonzero(s >= s.max() - 1e-12)
        move = int(self.rng.choice(best))
        margin = s.max() - np.median(s)
        self.margin_avg += 0.01 * (margin - self.margin_avg)
        if key is not None and self.learn_on and margin > self.margin_avg:
            self.pending.append([key, move, self.window])
        return move
