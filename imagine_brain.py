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

from grow_error import ErrorGrowth

from patch_brain import PatchAgent

# image-grid shift (rows, cols) of the view per move: 0 stay, 1 left, 2 right, 3 up, 4 down
VIEW_SHIFT = np.array([[0, 0], [0, 1], [0, -1], [1, 0], [-1, 0]])


class ImagineAgent(PatchAgent):
    def __init__(self, horizon=4, shift=1, feat_decay=0.6, eta=0.005,
                 explore=0.05, pretrain=20000, learn=True, reflex=0.0, seed=0,
                 shift_mode="builtin", reach=4, shift_lr=0.01, refresh=100,
                 trans_reach=2, freeze_shift=False,
                 shared_error=False, rw_lr=0.05, chain=0.0, chain_mode="global",
                 chain_win=5, delay=1, body=False, place_bins=0, body_value=False, body_lr=0.05,
                 ctx_grow=False, ctx_distract=0, ctx_split=6.0, ctx_min=300, **patch_kw):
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
        self.body_on = body
        if body:
            self.init_body(place_bins, body_lr, body_value)
            self.ctx_grow = ctx_grow
            if ctx_grow:
                self.init_ctx_grow(ctx_distract, ctx_split, ctx_min, seed)

    # --- body sense -------------------------------------------------------------
    # Body nodes: wall touch (4 sides), optionally + place (x and y population
    # codes over the camera position, `place_bins`). They are plain senses; nothing
    # says what a wall does.
    # Context-gated shift (emergent wall handling): the learned view shift is kept
    # per context, i.e. per pattern of active body nodes, next to the context-free
    # one. The same co-firing rule learns both. A context leans on the general
    # kernel until it has its own evidence: per (move, type) the two are blended
    # by counts, n/(n + ctx_prior) on the context's own kernel. At the left wall, "move left" thus learns from vision alone that the
    # view doesn't slide, and imagination uses the kernel of the current context.
    # Optional `body_value`: body nodes join the visual features in the one shared
    # value prediction, and a body forward model Kb[m] (LMS) carries their value
    # into imagination. It hurts: always-on place nodes turn into "being here is
    # good" (wherever food happened to be caught) and pull the agent to one spot;
    # touch nodes take credit from vision. See FINDINGS section 14.
    def init_body(self, place_bins=0, body_lr=0.05, body_value=False, ctx_prior=20.0):
        self.place_bins, self.body_lr, self.body_value = place_bins, body_lr, body_value
        nb = 4 + 2 * place_bins
        self.bc = np.linspace(-1, 1, place_bins)
        self.b = np.zeros(nb)
        self.b_hist = []
        self.wb_pain, self.wb_rew = np.zeros(nb), np.zeros(nb)
        self.Kb = np.tile(np.eye(nb), (self.n_mot, 1, 1))
        self.b_prev = None
        self.ctx = self.ctx_prev = ()
        self.ctx_K, self.ctx_VK, self.ctx_seen = {}, {}, {}
        self.ctx_n, self.ctx_prior = {}, ctx_prior

    def encode_body(self, body):
        if self.place_bins == 0:
            return np.asarray(body["touch"], float)
        s = (self.bc[1] - self.bc[0])
        px = np.exp(-0.5 * ((body["pos"][0] - self.bc) / s) ** 2)
        py = np.exp(-0.5 * ((body["pos"][1] - self.bc) / s) ** 2)
        return np.concatenate([body["touch"], px, py])

    def _context(self, b):
        """Context = which (binary) body nodes are on (hand-made), or the leaf of
        the grown context tree that the current sense bits fall in."""
        if getattr(self, "ctx_grow", False):
            self.x = self._ctx_bits(b)
            key = ()
            while self.tree[key] is not None:
                j = self.tree[key]
                key = key + ((j, int(self.x[j])),)
            return key
        return tuple(int(i) for i in np.flatnonzero(b[:4] > 0.5))

    # --- grown contexts (PLAN step 1) ------------------------------------------
    # Start with one context (the root). Every context keeps, for each candidate
    # sense bit j and its value v, a candidate kernel learned only on the steps
    # where bit j == v (backed off to the context's own kernel, like the contexts
    # themselves). Each step, before learning, both predict the observed shift:
    # gain_j += error(context) - error(candidate j). The prediction is made before
    # the update, so a bit that only splits the data without explaining it gains
    # nothing (it loses, from noisier kernels). A context splits on the bit with
    # the most significant residual difference (Welch t > `ctx_split`, see _ctx_t) and both halves have seen
    # `ctx_min` steps; the halves start from the candidate kernels. Candidate bits:
    # body senses (touch, place bins > 0.5) and `ctx_distract` irrelevant random
    # bits that flip slowly (test: they must never be chosen).
    def init_ctx_grow(self, n_distract, split, n_min, seed):
        self.ctx_split, self.ctx_min = split, n_min
        self.d_rng = np.random.default_rng(seed + 7919)
        self.dbits = self.d_rng.integers(0, 2, n_distract)
        self.d_flip = 0.005                            # mean run ~200 steps, like a wall stay
        self.J = len(self.b) + n_distract
        self.x = self.x_prev = np.zeros(self.J, int)
        self.tree = {(): None}                          # key -> split bit, None = leaf
        self.cand = {}
        self.splits = []                                # (step, context, bit, gain ratio)

    def _ctx_bits(self, b):
        if self.dbits.size:
            flip = self.d_rng.random(self.dbits.size) < self.d_flip
            self.dbits = np.where(flip, 1 - self.dbits, self.dbits)
        return np.concatenate([(b > 0.5).astype(int), self.dbits])

    def _cand(self, key):
        if key not in self.cand:
            sh = (2, self.J) + self.K.shape
            self.cand[key] = dict(K=np.zeros(sh, np.float32), n=np.zeros(sh[:-1], np.float32),
                                  gain=np.zeros(self.J), err=0.0, steps=np.zeros((2, self.J)),
                                  bg=np.zeros(self.J), bq=np.zeros(self.J), be=0.0, hist=[],
                                  # signed mean-shift residual per (value, bit, move, axis)
                                  rs=np.zeros((2, self.J, self.n_mot, 2)),
                                  rq=np.zeros((2, self.J, self.n_mot, 2)),
                                  rn=np.zeros((2, self.J, self.n_mot)))
        return self.cand[key]

    def _grow_step(self, key, m, idx, ov):
        """Score the candidate splits of context `key` on this step, learn them,
        and split when one keeps predicting the shift better."""
        self._ctx_kernel(key)
        a = (self.ctx_n[key][m, idx] / (self.ctx_n[key][m, idx] + self.ctx_prior))[:, None]
        Kl = a * self.ctx_K[key][m, idx] + (1 - a) * self.K[m, idx]
        eL = ((ov - Kl) ** 2).sum()
        c, x = self._cand(key), self.x_prev
        for j in range(self.J):
            v = x[j]
            Kj, nj = c["K"][v, j, m], c["n"][v, j, m]
            aj = (nj[idx] / (nj[idx] + self.ctx_prior))[:, None]
            d = eL - ((ov - (aj * Kj[idx] + (1 - aj) * Kl)) ** 2).sum()
            c["gain"][j] += d
            c["bg"][j] += d
            c["bq"][j] += d * d
            nj[idx] += 1
            lr = np.maximum(1.0 / nj[idx], self.shift_lr)[:, None]
            Kj[idx] += lr * (ov - Kj[idx])
            c["steps"][v, j] += 1
        c["err"] += eL
        c["be"] += eL
        # Signed residual of the mean view shift: observed minus predicted mean
        # displacement, averaged over the lit types. A sense bit "explains" the
        # error if the residual differs when the bit is on vs off.
        so, sp = ov.sum(1), Kl.sum(1)
        ok = (so > 0) & (sp > 0)
        if ok.any():
            mo = (ov[ok] @ self.D) / so[ok, None]
            mp = (Kl[ok] @ self.D) / sp[ok, None]
            res = (mo - mp).mean(0)
            ar = np.arange(self.J)
            c["rs"][x, ar, m] += res
            c["rq"][x, ar, m] += res * res
            c["rn"][x, ar, m] += 1
        if self.ctx_seen[key] % 2000 == 1999:           # block stats: gain ratio, z
            c["hist"].append((self.t, (c["bg"] / c["be"]).round(4).tolist(),
                              self._ctx_t(c).round(1).tolist()))
            c["bg"][:], c["bq"][:], c["be"] = 0, 0, 0.0
        if self.ctx_seen[key] % 250 or c["err"] <= 0:
            return
        r = np.where(c["steps"].min(0) >= self.ctx_min, self._ctx_t(c), -np.inf)
        j = int(np.argmax(r))
        if r[j] > self.ctx_split:
            self.tree[key] = j
            for v in (0, 1):
                ch = key + ((j, v),)
                self.tree[ch] = None
                self.ctx_K[ch] = c["K"][v, j].astype(float)
                self.ctx_n[ch] = c["n"][v, j].astype(float)
                self.ctx_seen[ch] = int(c["steps"][v, j])
            self.splits.append((self.t, key, j, float(r[j])))
            del self.cand[key]
            self.ctx_VK.pop(key, None)

    @staticmethod
    def _ctx_t(c):
        """Per bit: largest Welch t (over moves and axes) of the residual
        difference between bit on and bit off."""
        n = np.maximum(c["rn"], 1)[..., None]
        mu = c["rs"] / n
        var = np.maximum(c["rq"] / n - mu ** 2, 1e-12)
        se = np.sqrt(var[0] / n[0] + var[1] / n[1])
        t = np.abs(mu[1] - mu[0]) / se
        t[(c["rn"].min(0) < 30)] = 0
        return t.reshape(t.shape[0], -1).max(1)

    def ctx_report(self):
        """Splits made, leaves with their step counts, and the best candidate
        gain ratios still pending per leaf."""
        lines = [f"splits: {[(t, k, j, round(r, 3)) for t, k, j, r in self.splits]}"]
        for key, j in self.tree.items():
            if j is None:
                c = self.cand.get(key)
                r = (c["gain"] / max(c["err"], 1e-12)).round(3).tolist() if c else None
                tt = self._ctx_t(c).round(1).tolist() if c else None
                lines.append(f"  leaf {key}: seen {self.ctx_seen.get(key, 0)}  gain ratio per bit {r}\n    t per bit {tt}")
                for h in (c["hist"] if c else []):
                    lines.append(f"    block t={h[0]}: ratio {h[1]}  cum. t {h[2]}")
        return "\n".join(lines)

    def _ctx_kernel(self, key):
        if key not in self.ctx_K:
            self.ctx_K[key] = np.zeros_like(self.K)
            self.ctx_n[key] = np.zeros(self.K.shape[:2])
            self.ctx_seen[key] = 0
        return self.ctx_K[key]

    def _ctx_effective(self, key):
        """Context kernel, backed off to the general one where evidence is thin."""
        K = self._ctx_kernel(key)
        a = (self.ctx_n[key] / (self.ctx_n[key] + self.ctx_prior))[..., None]
        return a * K + (1 - a) * self.K

    def _learn_body(self, b_now):
        if self.b_prev is None or self.prev_action is None:
            return
        m, b = self.prev_action, self.b_prev
        err = b_now - self.Kb[m] @ b
        self.Kb[m] += self.body_lr * np.outer(err, b) / (b @ b + 1e-6)

    def body_scores(self, vis):
        """Add the body's own imagined future value to the move scores."""
        s = vis.copy()
        vb = self.wb_rew - self.wb_pain
        for m in range(self.n_mot):
            bh = self.b
            for _ in range(self.horizon):
                bh = self.Kb[m] @ bh
            s[m] += bh @ vb
        return s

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
        if getattr(self, "_body_now", False):
            key = self.ctx_prev
            Kc, nc = self._ctx_kernel(key)[self.prev_action], self.ctx_n[key][self.prev_action]
            if getattr(self, "ctx_grow", False):
                self._grow_step(key, self.prev_action, idx, ov)   # before own update
            nc[idx] += 1
            lr = np.maximum(1.0 / nc[idx], self.shift_lr)[:, None]   # count-based start
            Kc[idx] += lr * (ov - Kc[idx])
            self.ctx_seen[key] += 1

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

    def _refresh_lookahead(self, KK=None):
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
        KK = self.K if KK is None else KK
        self.VK = np.zeros((self.n_mot, self.max_feat_types(), g, g))
        for mv in range(self.n_mot):
            K = KK[mv, :n]
            tot = K.sum(axis=1, keepdims=True)
            K = np.where(tot > 0, K / np.maximum(tot, 1e-12), still[None])  # unseen: stay put
            Kf = np.zeros((n, N, N))
            Kf[:, (-self.D[:, 0]) % N, (-self.D[:, 1]) % N] = K   # flipped: correlation
            self.VK[mv, :n] = np.fft.irfft2(Vh * np.fft.rfft2(Kf) ** self.horizon,
                                            s=(N, N))[:, :g, :g]

    def _imagine_learned(self):
        if getattr(self, "_body_now", False) and self.shift_mode == "learned":
            key = self.ctx                              # kernel of the current context
            VK, t0 = self.ctx_VK.get(key, (None, -10 ** 9))
            if VK is None or self.t - t0 >= self.refresh:
                self._refresh_lookahead(self._ctx_effective(key))
                self.ctx_VK[key] = (self.VK, self.t)
            n = self.n_feat_types()
            return np.einsum("kij,mkij->m", self.F[:n], self.ctx_VK[key][0][:, :n])
        if self.VK is None or self.t % self.refresh == 0:
            if self.shift_mode == "transitions":
                self._refresh_transitions()
            else:
                self._refresh_lookahead()
        n = self.n_feat_types()
        return np.einsum("kij,mkij->m", self.F[:n], self.VK[:, :n])

    def act(self, frame, reward, body=None):
        self.t += 1
        F_old = None
        body_on = getattr(self, "body_on", False) and body is not None
        self._body_now = body_on
        if self.learn_on:
            self.F_hist.append(self.F.copy())
            self.F_hist = self.F_hist[-self.delay:]
            F_old = self.F_hist[-1]
            if body_on:
                self.b_hist = (self.b_hist + [self.b.copy()])[-self.delay:]
        if body_on:
            self.b = self.encode_body(body)
            self.ctx = self._context(self.b)
            if self.learn_on and self.body_value:
                self._learn_body(self.b)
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
        if body_on:
            self.b_prev = self.b.copy()
            self.ctx_prev = self.ctx
            if getattr(self, "ctx_grow", False):
                self.x_prev = self.x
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
            body = getattr(self, "_body_now", False) and self.body_value
            if body:
                bm = self.b_hist + [self.b]
                bi, bi_next = (bm[0], bm[1]) if len(bm) > self.delay else (bm[-2], bm[-1])
            norm = (Fi * Fi).sum() + (bi @ bi if body else 0.0) + 1e-6
            for w, wb, out in ((self.w_pain, getattr(self, "wb_pain", None), pain),
                               (self.w_rew, getattr(self, "wb_rew", None), rew)):
                nxt = (Fi_next * w[:n]).sum() + (bi_next @ wb if body else 0.0)
                target = out + (boot * nxt if boot else 0.0)
                err = target - (Fi * w[:n]).sum() - (bi @ wb if body else 0.0)
                w[:n] += self.rw_lr * err * Fi / norm
                if body:
                    wb += self.rw_lr * err * bi / norm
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
        s = self.scores()
        self.last_scores = s
        best = np.flatnonzero(s >= s.max() - 1e-12)
        return int(self.rng.choice(best))

    def scores(self):
        s = self.imagine()
        if getattr(self, "_body_now", False) and self.body_value:
            s = self.body_scores(s)
        return s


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
                 obj_start=5000, topdown=True, td_lr=0.01, obj_cost=None,
                 value_worth=0.0, **kw):
        self.obj_win, self.obj_new_at, self.obj_lr = obj_win, obj_new_at, obj_lr
        self.obj_start = obj_start
        self.max_obj = max_obj
        super().__init__(**kw)
        self.O = np.zeros((max_obj, self.max_types))   # object prototypes (unit)
        self.n_obj = 0
        # error growth (PLAN step 2): object types also live on the error they remove
        self.ogrow = ErrorGrowth(self.O, self.node_cost if obj_cost is None else obj_cost,
                                 self._prune_obj, on_birth=self._birth_obj,
                                 **self.grow_kw) if self.grow_rule == "error" else None
        self.value_worth = value_worth if self.ogrow is not None else 0.0
        if self.value_worth:
            self.init_value_worth()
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
        self.type_seen = np.zeros(self.max_types)

    def _windows(self, Bp, r, c):
        """Patch-type maps (n, w, w) around grid positions (r, c)."""
        h = self.obj_win // 2
        P = np.pad(Bp, ((0, 0), (h, h), (h, h)))
        W = sliding_window_view(P, (self.obj_win, self.obj_win), axis=(1, 2))
        return W[:, r, c].transpose(1, 0, 2, 3)

    def _learn_tdown(self):
        """Patch type -> pixels: running mean of the patches each type lit on."""
        k, inv = np.unique(self.lit_types, return_inverse=True)
        H = np.zeros((k.size, inv.size), np.float32)   # which lit patch -> which type
        H[inv, np.arange(inv.size)] = 1.0
        H /= H.sum(1, keepdims=True)
        # running mean: 1/count at first (full strength from the start), td_lr later
        if not hasattr(self, "type_seen"):
            self.type_seen = np.zeros(self.max_types)
        lr = np.maximum(1.0 / (self.type_seen[k] + 1), self.td_lr)[:, None]
        self.Tdown[k] += lr * (H @ self.lit_raw - self.Tdown[k])
        self.type_seen[k] += 1

    def _learn_topdown(self, Bp):
        self._learn_tdown()
        if self.lit_obj.size == 0:
            return
        g = self.n_pos
        X = self._windows(Bp, self.lit_obj_pos // g, self.lit_obj_pos % g)
        self._learn_G(self.lit_obj, X)

    def _learn_G(self, objs, X):
        """Object -> patch types: running mean of the type layout around each lit object."""
        n = X.shape[1]
        o, inv = np.unique(objs, return_inverse=True)
        lr = np.maximum(1.0 / (self.td_seen[o] + 1), self.td_lr)[:, None, None, None]
        H = np.zeros((o.size, inv.size), np.float32)
        H[inv, np.arange(inv.size)] = 1.0
        H /= H.sum(1, keepdims=True)
        mean = (H @ X.reshape(inv.size, -1).astype(np.float32)).reshape(o.size, *X.shape[1:])
        self.G[o, :n] += lr * (mean - self.G[o, :n])
        self.td_seen[o] += 1

    def type_map(self, cue, at=None):
        """Top-down: light object nodes (cue: {object: strength}) at grid position
        `at` (default centre) and return the patch-type activations (n, g, g)."""
        g, n, h = self.n_pos, self.n_types, self.G.shape[-1] // 2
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

    def n_alive_obj(self):
        og = getattr(self, "ogrow", None)
        return og.n_alive if og is not None else self.n_obj

    def _prune_patch(self, k, heir):
        """Patch type k died: objects that held it now hold its heir instead
        (merge, not delete), and its feedback synapses go to the heir."""
        super()._prune_patch(k, heir)
        if heir >= 0:
            self.O[:, heir] += self.O[:, k]
        self.O[:, k] = 0
        nz = np.flatnonzero(self.O.any(1))
        self.O[nz] /= np.linalg.norm(self.O[nz], axis=1, keepdims=True)
        if getattr(self, "topdown", False):
            if heir >= 0:
                self.G[:, heir] = np.minimum(self.G[:, heir] + self.G[:, k], 1)
            self.G[:, k] = 0
            self.Tdown[k] = 0
            self.type_seen[k] = 0

    # --- value worth (PLAN step 2, second error) -------------------------------
    # An object type is also worth what value prediction loses without it: merged
    # into its nearest type (heir), the value read at its lit positions changes
    # from its own links to the heir's, by delta. Worth += value_worth * delta^2
    # (pain and reward). Candidates have shadow value links, learned from the same
    # shared value error on the positions they would take over; they explain the
    # residual the current types leave, and earn value_worth * (their readout)^2.
    # (Starting a promoted type from its parent's links plus its shadow links made
    # the value links blow up; new types start blank.)
    def init_value_worth(self):
        og, g = self.ogrow, self.n_pos
        nc = og.C.shape[0]
        self.Fc = np.zeros((nc, g, g))
        self.Fc_hist = []
        self.wc_pain, self.wc_rew = np.zeros((nc, g, g)), np.zeros((nc, g, g))
        self.c_gen_seen = og.c_gen.copy()
        self.heir = np.zeros(self.max_obj, int)
        self.cand_slot = self.cand_pos = np.zeros(0, int)
        self.vdiag = np.zeros(2)                       # running mean: value part of worth, types / cands

    def _learn_outcomes(self, F_old, reward):
        if not (getattr(self, "value_worth", 0) and self.shared_error and self.learn_on):
            return super()._learn_outcomes(F_old, reward)
        n = self.n_feat_types()
        maps = self.F_hist + [self.F]
        if len(maps) > self.delay:
            Fi, Fi_next = maps[0][:n], maps[1][:n]
        else:
            Fi, Fi_next = F_old[:n], self.F[:n]
        pain, rew = float(reward < 0) * abs(reward), float(reward > 0) * reward
        boot = self.chain if (reward == 0 and self.chain_mode != "local") else 0.0
        errs = [out + boot * (Fi_next * w[:n]).sum() - (Fi * w[:n]).sum()
                for w, out in ((self.w_pain, pain), (self.w_rew, rew))]
        norm = (Fi * Fi).sum() + 1e-6
        super()._learn_outcomes(F_old, reward)
        og = self.ogrow
        new = np.flatnonzero(og.c_gen != self.c_gen_seen)   # re-seeded slots start blank
        if new.size:
            self.Fc[new] = 0
            self.wc_pain[new] = self.wc_rew[new] = 0
            for A in self.Fc_hist:
                A[new] = 0
            self.c_gen_seen[new] = og.c_gen[new]
        self.Fc *= self.feat_decay
        g = self.n_pos
        self.Fc[self.cand_slot, self.cand_pos // g, self.cand_pos % g] = 1.0
        self.cand_slot = self.cand_pos = np.zeros(0, int)
        self.Fc_hist = (self.Fc_hist + [self.Fc.copy()])[-(self.delay + 1):]
        Fci = self.Fc_hist[0]
        # each candidate fits the residual as if it were one more node (LMS, its own
        # readout included), so its links converge to what the current types miss
        nc = norm + (Fci * Fci).sum((1, 2))
        for wc, e in ((self.wc_pain, errs[0]), (self.wc_rew, errs[1])):
            ec = e - (Fci * wc).sum((1, 2))
            wc += self.rw_lr * (ec / nc)[:, None, None] * Fci
        Dc = ((self.Fc * self.wc_pain).sum((1, 2)) ** 2
              + (self.Fc * self.wc_rew).sum((1, 2)) ** 2)
        Dc[~og.c_on] = 0
        if self.t % 100 == 0 and n:
            S = self.O[:n] @ self.O[:n].T
            S[:, ~og.alive[:n]] = -2
            np.fill_diagonal(S, -2)
            self.heir[:n] = S.argmax(1)
        h, F = self.heir[:n], self.F[:n]
        Dt = ((F * (self.w_pain[h] - self.w_pain[:n])).sum((1, 2)) ** 2
              + (F * (self.w_rew[h] - self.w_rew[:n])).sum((1, 2)) ** 2)
        Dt[~og.alive[:n]] = 0
        og.credit(self.value_worth * Dt, self.value_worth * Dc)
        self.vdiag += 0.001 * (np.array([Dt.sum(), Dc.sum()]) - self.vdiag)

    def _birth_patch(self, k, parent):
        """New patch type k splits inputs off `parent`: objects that held the parent
        also hold k, so object matching doesn't jump when the split happens."""
        self.O[:, k] = self.O[:, parent]
        nz = np.flatnonzero(self.O[:, k])
        self.O[nz] /= np.linalg.norm(self.O[nz], axis=1, keepdims=True)
        if getattr(self, "topdown", False):
            self.G[:, k] = self.G[:, parent]
            self.Tdown[k] = self.Tdown[parent]
            self.type_seen[k] = min(self.type_seen[parent], 10)

    def _birth_obj(self, o, parent):
        """New object type o starts from its parent's value links and shift kernels
        (a refinement of what the parent stood for), not from nothing."""
        for A in (self.w_pain, self.w_rew, self.c_pain, self.c_rew):
            A[o] = A[parent]
        self.K[:, o] = self.K[:, parent]
        if getattr(self, "body_on", False):
            for key in self.ctx_K:
                self.ctx_K[key][:, o] = self.ctx_K[key][:, parent]
                self.ctx_n[key][:, o] = self.ctx_n[key][:, parent]
            self.ctx_VK.clear()
        self.VK = None
        if getattr(self, "topdown", False):
            self.G[o] = self.G[parent]
            self.td_seen[o] = min(self.td_seen[parent], 10)

    def _prune_obj(self, o, heir):
        """Object type o died: clear every map and link indexed by it."""
        for A in (self.F, self.w_pain, self.w_rew, self.c_pain, self.c_rew):
            A[o] = 0
        for A in self.F_hist:
            A[o] = 0
        if self.B_prev is not None:
            self.B_prev[o] = 0
        self.K[:, o] = 0
        if getattr(self, "body_on", False):
            for key in self.ctx_K:
                self.ctx_K[key][:, o] = 0
                self.ctx_n[key][:, o] = 0
            self.ctx_VK.clear()
            for c in getattr(self, "cand", {}).values():
                c["K"][:, :, :, o] = 0
                c["n"][..., o] = 0
        self.VK = None
        if getattr(self, "topdown", False):
            self.G[o] = 0
            self.td_seen[o] = 0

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
        grow = self.learn_on and self.t > self.obj_start   # patch vocabulary first
        og = getattr(self, "ogrow", None)
        if og is not None:
            best, bsim = og.match(X, grow)
            self.n_obj = og.n
            if grow and getattr(self, "value_worth", 0):
                cw = og.last_cwin
                self.cand_slot, self.cand_pos = cw[cw >= 0], pos[cw >= 0]
        elif self.n_obj:
            sim = X @ self.O[: self.n_obj].T
            best = sim.argmax(1)
            bsim = sim[np.arange(pos.size), best]
        else:
            best = np.zeros(pos.size, int)
            bsim = np.full(pos.size, -1.0)
        novel = np.flatnonzero(bsim < self.obj_new_at)
        if grow and novel.size and self.n_obj < self.max_obj and og is None:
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


class WholeObjectAgent(ObjectAgent):
    """Adds whole-object nodes, centred on the whole object, on top of the part nodes.

    Lit patches that touch form one group (one ball: a ring is one connected loop).
    A whole-object node is matched by what the group is made of: the bag of part
    nodes lit inside it (parts are ~98% food- or foe-pure) plus a soft code of its
    size. One whole node fires per group, at the group's centre. Its top-down
    synapses (object -> patch types at offsets from that centre) therefore store the
    shape in one consistent frame: the object's own centre. Groups that touch the
    edge of the view are not learned from (the brain knows that view is cut).

    Two sets of feedback synapses: whole -> patch types (`Gw`, on the 2-px patch
    grid) and whole -> pixels (`Gpix`, centred on the object to the pixel, like a
    fixation). The pixel route keeps small detail (a ring's hole) that averaging
    on the patch grid blurs away.

    Behaviour and value still use the part nodes, as in ObjectAgent; the whole
    layer is for recall and completion.
    """

    def __init__(self, whole_win=13, max_whole=500, whole_new_at=0.85, whole_lr=0.02,
                 whole_start=60000,
                 size_bins=16, size_step=0.5, size_sigma=0.5, size_weight=1.0, **kw):
        super().__init__(**kw)
        self.whole_win, self.max_whole, self.whole_new_at = whole_win, max_whole, whole_new_at
        self.whole_start = whole_start      # parts settle first, then wholes grow
        self.whole_lr, self.size_bins, self.size_weight = whole_lr, size_bins, size_weight
        self.size_step, self.size_sigma = size_step, size_sigma    # in log2(cells)
        self.Wp = np.zeros((max_whole, self.max_obj + size_bins), np.float32)
        self.n_whole = 0
        W = whole_win
        self.Gw = np.zeros((max_whole, self.max_types, W, W), np.float32)
        self.whole_seen = np.zeros(max_whole)
        self.whole_kind = np.zeros((max_whole, self.max_obj))   # parts each whole holds
        # whole -> pixels, in a frame centred on the object to the pixel (a fixation)
        self.pix_win = 29
        self.Gpix = np.zeros((max_whole, self.pix_win, self.pix_win), np.float32)
        self.lit_whole = self.lit_whole_pos = np.zeros(0, int)

    def _prune_patch(self, k, heir):
        super()._prune_patch(k, heir)
        if heir >= 0:
            self.Gw[:, heir] = np.minimum(self.Gw[:, heir] + self.Gw[:, k], 1)
        self.Gw[:, k] = 0

    def _birth_patch(self, k, parent):
        super()._birth_patch(k, parent)
        self.Gw[:, k] = self.Gw[:, parent]

    def _prune_obj(self, o, heir):
        """Wholes that held part o now hold its heir."""
        super()._prune_obj(o, heir)
        if heir >= 0:
            self.Wp[:, heir] += self.Wp[:, o]
            self.whole_kind[:, heir] += self.whole_kind[:, o]
        self.Wp[:, o] = 0
        self.whole_kind[:, o] = 0
        nz = np.flatnonzero(self.Wp.any(1))
        self.Wp[nz] /= np.linalg.norm(self.Wp[nz], axis=1, keepdims=True)

    @staticmethod
    def _groups(occ):
        """Connected groups of occupied grid cells (8-neighbours): label per cell."""
        g, big = occ.shape[0], occ.size
        lab = np.where(occ, np.arange(big).reshape(occ.shape), big)
        while True:
            P = np.pad(lab, 1, constant_values=big)
            m = np.min([P[1 + dy:1 + dy + g, 1 + dx:1 + dx + g]
                        for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)
            m = np.where(occ, m, big)
            if (m == lab).all():
                return lab
            lab = m

    def _layout(self, Bp, r, c):
        h = self.whole_win // 2
        P = np.pad(Bp, ((0, 0), (h, h), (h, h)))
        return P[:, r:r + 2 * h + 1, c:c + 2 * h + 1]

    @staticmethod
    def _blur(X):
        W = X.shape[-1]
        P = np.pad(X, [(0, 0)] * (X.ndim - 2) + [(1, 1), (1, 1)])
        return sum(P[..., 1 + dy:1 + dy + W, 1 + dx:1 + dx + W]
                   for dy in (-1, 0, 1) for dx in (-1, 0, 1))

    def _lit_map(self):
        g, n = self.n_pos, self.n_types
        Bp = np.zeros((n, g, g))
        Bp[self.lit_types, self.lit_pos // g, self.lit_pos % g] = 1.0
        return Bp

    def _descriptors(self, Bp):
        """Per group: centre, touches the view edge?, descriptor (bag of parts + size)."""
        g = self.n_pos
        occ = Bp.any(0)
        lab = self._groups(occ)
        part_at = np.full(g * g, -1)
        part_at[self.lit_obj_pos] = self.lit_obj
        out = []
        for L in np.unique(lab[occ]):
            rr, cc = np.nonzero(lab == L)
            cen = (int(round(rr.mean())), int(round(cc.mean())))
            edge = bool(rr.min() == 0 or cc.min() == 0 or rr.max() == g - 1 or cc.max() == g - 1)
            parts = part_at[rr * g + cc]
            parts = parts[parts >= 0]
            out.append((cen, edge, self._code(parts, rr.size), (rr, cc)))
        return out

    def _pix_centre(self, frame, cells):
        """Centre of the lit pixels under a group's patches, to the pixel."""
        rr, cc = cells
        m = np.zeros(frame.shape, bool)
        p, s = self.patch, self.stride
        for r, c in zip(rr, cc):
            m[s * r:s * r + p, s * c:s * c + p] = True
        ys, xs = np.nonzero(m & (frame > 0))
        if ys.size == 0:
            return None
        return int(round(ys.mean())), int(round(xs.mean()))

    def _pix_crop(self, frame, y, x):
        h = self.pix_win // 2
        P = np.pad(frame, h)
        return P[y:y + 2 * h + 1, x:x + 2 * h + 1]

    def _code(self, parts, cells):
        bag = np.bincount(parts, minlength=self.max_obj).astype(np.float32)
        if bag.any():
            bag /= np.linalg.norm(bag)
        b = np.arange(self.size_bins)
        size = np.exp(-0.5 * ((b - np.log2(cells) / self.size_step) / self.size_sigma) ** 2)
        size = size.astype(np.float32)
        size *= self.size_weight / np.linalg.norm(size)
        x = np.concatenate([bag, size])
        return x / np.linalg.norm(x)

    def feature_map(self, frame):
        B = super().feature_map(frame)                 # part nodes (value, behaviour)
        self.lit_whole = self.lit_whole_pos = np.zeros(0, int)
        if self.lit_pos.size == 0 or self.n_types == 0 or self.n_obj == 0:
            return B
        Bp = self._lit_map()
        g = self.n_pos
        grow = self.learn_on and self.topdown and self.t > getattr(self, "whole_start", 0)
        lw, lp = [], []
        for (r, c), edge, x, cells in self._descriptors(Bp):
            if self.n_whole:
                sim = self.Wp[: self.n_whole] @ x
                k = int(sim.argmax())
                ks = float(sim[k])
            else:
                k, ks = -1, -1.0
            if ks < self.whole_new_at:
                if not grow or edge or self.n_whole >= self.max_whole:
                    continue
                k = self.n_whole
                self.Wp[k] = x
                self.n_whole += 1
            lw.append(k); lp.append(r * g + c)
            if grow and not edge:                       # learn only from uncut views
                self.Wp[k] += self.whole_lr * (x - self.Wp[k])
                self.Wp[k] /= np.linalg.norm(self.Wp[k])
                n = self.n_types
                lr = max(1.0 / (self.whole_seen[k] + 1), self.td_lr)
                self.Gw[k, :n] += lr * (self._layout(Bp, r, c) - self.Gw[k, :n])
                bag = x[: self.max_obj]
                self.whole_kind[k] += lr * (bag - self.whole_kind[k])
                yx = self._pix_centre(frame, cells)
                if yx is not None:
                    self.Gpix[k] += lr * (self._pix_crop(frame, *yx) - self.Gpix[k])
                self.whole_seen[k] += 1
        self.lit_whole, self.lit_whole_pos = np.array(lw, int), np.array(lp, int)
        return B

    def whole_map(self, cue, at=None):
        """Top-down from whole nodes (cue: {node: strength}) placed at `at`."""
        g, n, h = self.n_pos, self.n_types, self.whole_win // 2
        r, c = at if at is not None else (g // 2, g // 2)
        A = np.zeros((n, g + 2 * h, g + 2 * h))
        for k, s in cue.items():
            np.maximum(A[:, r:r + 2 * h + 1, c:c + 2 * h + 1], s * self.Gw[k, :n],
                       out=A[:, r:r + 2 * h + 1, c:c + 2 * h + 1])
        return A[:, h:h + g, h:h + g]

    def recall_whole(self, cue, at=None, sharp=0.0):
        if not isinstance(cue, dict):
            cue = {int(cue): 1.0}
        return self.render_types(self.whole_map(cue, at), sharp)

    def cue_value_whole(self, sign=1, top=3):
        """Whole nodes valued most / least: value of the parts each one holds."""
        n, k = self.n_obj, self.n_whole
        v = self.value(n).reshape(n, -1)
        seen = (v != 0).sum(1)
        pv = np.where(seen > 0, v.sum(1) / np.maximum(seen, 1), 0.0)
        mix = self.whole_kind[:k, :n]
        wv = mix @ pv / (mix.sum(1) + 1e-9)
        wv[self.whole_seen[:k] < 20] = 0.0
        order = np.argsort(-sign * wv)[:top]
        return [(int(o), float(wv[o])) for o in order]

    def complete(self, frame, steps=1, sharp=0.0, mask=None):
        """Pattern completion through the whole -> pixel synapses (see
        complete_pixels); `complete_types` goes through the patch types instead."""
        seen = np.ones_like(frame, bool) if mask is None else mask
        return self.complete_pixels(frame, seen)

    def complete_types(self, frame, sharp=0.0, mask=None, reach=4, cands=8,
                       bag_weight=1.0, blur_fit=False):
        """Pattern completion with whole-object nodes: for each group of lit patches,
        the whole nodes whose parts best match what is visible are tried at centres
        near the group's own (the real centre may be hidden); the node and centre
        whose shape best fits the visible patches fill in the rest top-down."""
        learn, self.learn_on = self.learn_on, False
        seen = np.ones_like(frame, bool) if mask is None else mask
        g, p, s, n = self.n_pos, self.patch, self.stride, self.n_types
        vis = np.array([[seen[s * r:s * r + p, s * c:s * c + p].all() for c in range(g)]
                        for r in range(g)], float)
        super().feature_map(frame)                      # parts lit by the visible view
        A = np.zeros((n, g, g))
        self.last_choice = []
        if self.lit_pos.size and self.n_whole:
            Bp = self._lit_map()
            for (r0, c0), _, x, _ in self._descriptors(Bp):
                bag_sim = self.Wp[: self.n_whole, : self.max_obj] @ x[: self.max_obj]
                best = (-1.0, None, None)
                for k in np.argsort(-bag_sim)[:cands]:
                    Gb = self._blur(self.Gw[k, :n]) if blur_fit else self.Gw[k, :n]
                    for r in range(max(r0 - reach, 0), min(r0 + reach + 1, g)):
                        for c in range(max(c0 - reach, 0), min(c0 + reach + 1, g)):
                            vm = self._layout(vis[None], r, c)[0] > 0
                            xl = self._layout(Bp, r, c)
                            xv = (self._blur(xl) if blur_fit else xl)[:, vm].ravel()
                            gv = Gb[:, vm].ravel()
                            sc = gv @ xv / (np.linalg.norm(gv) * np.linalg.norm(xv) + 1e-9)
                            sc += bag_weight * bag_sim[k]
                            if sc > best[0]:
                                best = (float(sc), int(k), (r, c))
                if best[1] is not None:
                    self.last_choice.append(best)
                    np.maximum(A, self.whole_map({best[1]: 1.0}, best[2]), out=A)
        self.learn_on = learn
        return np.where(seen, frame, self.render_types(A, sharp))

    def recall_pixels(self, k, at=None):
        """Imagine whole node k straight down to pixels (its centred pixel template)."""
        res, h = getattr(self, "res", 32), self.pix_win // 2
        y, x = at if at is not None else (res // 2, res // 2)
        pad = h + res                                  # centre may lie outside the view
        img = np.zeros((res + 2 * pad, res + 2 * pad))
        img[pad - h + y:pad + h + 1 + y, pad - h + x:pad + h + 1 + x] = self.Gpix[k]
        return img[pad:pad + res, pad:pad + res]

    def complete_pixels(self, frame, mask, reach=8, min_seen=5):
        """Pattern completion through the whole -> pixel synapses: every whole node
        is tried at every pixel centre near the visible part; the one whose template
        best explains the visible pixels (least squared error, so predicting pixels
        that are not there costs too) fills in the hidden ones."""
        learn, self.learn_on = self.learn_on, False
        res, h = frame.shape[0], self.pix_win // 2
        ys, xs = np.nonzero(frame * mask)
        self.last_choice = []
        if ys.size == 0 or self.n_whole == 0:
            self.learn_on = learn
            return frame * mask
        y0, x0 = int(round(ys.mean())), int(round(xs.mean()))
        ok = np.flatnonzero(self.whole_seen[: self.n_whole] >= min_seen)
        T = self.Gpix[ok].reshape(ok.size, -1)
        best = (np.inf, None, None)
        pad = h + reach
        Mp, Fp = np.pad(mask, pad), np.pad(frame * mask, pad)
        for y in range(y0 - reach, y0 + reach + 1):
            for x in range(x0 - reach, x0 + reach + 1):
                win = (slice(y + reach, y + reach + 2 * h + 1), slice(x + reach, x + reach + 2 * h + 1))
                M = Mp[win].ravel()
                F = Fp[win].ravel()
                if M.sum() == 0:
                    continue
                err = (((T[:, M] - F[M]) ** 2).sum(1))
                i = int(err.argmin())
                if err[i] < best[0]:
                    best = (float(err[i]), int(ok[i]), (y, x))
        self.last_choice.append(best)
        img = self.recall_pixels(best[1], best[2])
        self.learn_on = learn
        return np.where(mask, frame, img)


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

    def act(self, frame, reward, body=None):
        if self.habits_on and self.learn_on:
            self._settle(reward)
        return super().act(frame, reward, body)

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
        s = self.scores()
        self.last_scores = s
        self.n_imagined += 1
        best = np.flatnonzero(s >= s.max() - 1e-12)
        move = int(self.rng.choice(best))
        margin = s.max() - np.median(s)
        self.margin_avg += 0.01 * (margin - self.margin_avg)
        if key is not None and self.learn_on and margin > self.margin_avg:
            self.pending.append([key, move, self.window])
        return move
