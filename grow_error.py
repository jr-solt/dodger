"""Grow, prune, pay: node types that live on the error they remove (PLAN step 2).

Replaces novelty growth ("a patch unlike every type -> new type, until the cap")
for one layer of prototype nodes (patch types, object types). Inputs are unit
vectors; a type reconstructs an input by projection, so the squared error left is
1 - max(sim, 0)^2 (1 when nothing matches).

- **Worth** of a type: per step, the error that would come back without it, i.e. on
  every input it wins, (best sim)^2 - (second-best sim)^2. A slow running average
  (count-based at first, then 1/tau). A near-duplicate is worth ~0 (its twin is
  second best); a type that rarely wins is worth little.
- **Cost:** every type pays `cost` per step. A type whose worth stays below
  `prune_frac * cost` after a grace period dies (prune slowly). It hands its
  downstream links to its nearest surviving type (`on_prune(k, heir)`).
- **Growth on persistent error:** the worst-reconstructed input of each step seeds a
  candidate (unless a candidate already covers it). Candidates are not nodes: they
  don't light, they only measure how much error they *would* remove (the same worth,
  against the current types) and drift to the inputs they would win. A candidate
  whose worth exceeds `cost` for `cand_age` steps becomes a type (grow fast). Error
  from a one-off pattern (a random spawn) never adds up to the cost.
- **No caps:** `P` is only an allocation; `n` is the high-water mark of slots used.
  Dead slots are reused first. `full` counts steps a promotion found no slot.
"""
import numpy as np


class ErrorGrowth:
    def __init__(self, P, cost, on_prune=None, n_cand=16, cand_age=100, cand_lr=0.02,
                 tau=5000, grace=3000, prune_frac=0.5, prune_every=100, on_birth=None,
                 inherit=0, promote_frac=1.0, z=0.0, on_promote=None):
        self.P = P                              # (alloc, dim) prototypes, owned by caller
        cap = P.shape[0]
        self.cost, self.on_prune = cost, on_prune
        # inherit: a new type starts from the links of its parent, the live type
        # closest to it (the one whose inputs it splits off), via on_birth(k, parent)
        self.on_birth, self.inherit = on_birth, bool(inherit)
        self.on_promote = on_promote            # on_promote(k, c, parent), always
        self.promote_frac = promote_frac        # grow when worth > promote_frac * cost
        # z > 0: grow only when the candidate's worth is surely above the cost:
        # mean - z * standard error (gains come in bursts, so a short lucky run
        # isn't enough; the best of 16 noisy candidates is otherwise always lucky)
        self.z = z
        self.tau, self.grace, self.prune_frac, self.prune_every = tau, grace, prune_frac, prune_every
        self.alive = np.zeros(cap, bool)
        self.worth = np.zeros(cap)
        self.age = np.zeros(cap)
        self.n = 0
        self.C = np.zeros((n_cand, P.shape[1]))  # candidate prototypes
        self.c_on = np.zeros(n_cand, bool)
        self.cw = np.zeros(n_cand)
        self.cw2 = np.zeros(n_cand)             # running mean of squared gain
        self.c_age = np.zeros(n_cand)
        self.c_hits = np.zeros(n_cand)
        self.cand_age, self.cand_lr = cand_age, cand_lr
        self.t = 0
        self.born = self.died = self.full = 0
        self.hist = []                          # (t, alive, born, died)
        self.deaths = []                        # (t, age) of each dead type
        # extra worth from outside (value error, see credit()); added at the next step
        self.pend_t = np.zeros(cap)
        self.pend_c = np.zeros(n_cand)
        self.c_gen = np.zeros(n_cand, int)      # bumped when a slot is re-seeded
        self.last_cwin = np.zeros(0, int)       # per input: candidate that would win it, or -1

    @property
    def n_alive(self):
        return int(self.alive.sum())

    def _top2(self, X):
        n = self.n
        m = X.shape[0]
        if n == 0 or not self.alive[:n].any():
            z = np.full(m, -1.0)
            return np.zeros(m, int), z, z
        S = X @ self.P[:n].T
        S[:, ~self.alive[:n]] = -2.0
        best = S.argmax(1)
        r = np.arange(m)
        s1 = S[r, best]
        if n > 1:
            S[r, best] = -2.0
            s2 = S.max(1)
        else:
            s2 = np.full(m, -1.0)
        return best, s1, np.maximum(s2, -1.0)

    def match(self, X, grow):
        """Best type and its similarity per input row; learns when `grow`."""
        best, s1, s2 = self._top2(X)
        if grow and X.shape[0]:
            nb = self.born + self.died
            self._learn(X, best, s1, s2)
            if self.born + self.died != nb:         # a type was born or died: re-match
                best, s1, _ = self._top2(X)
        return best, s1

    def _learn(self, X, best, s1, s2):
        self.t += 1
        n = self.n
        a1 = np.maximum(s1, 0) ** 2
        a2 = np.maximum(s2, 0) ** 2
        # --- worth of live types
        if n:
            al = self.alive[:n]
            lit = s1 > 0
            contrib = np.bincount(best[lit], a1[lit] - a2[lit], minlength=n)[:n] + self.pend_t[:n]
            self.age[:n][al] += 1
            lr = 1.0 / np.maximum(np.minimum(self.age[:n], self.tau), 1)
            self.worth[:n] = np.where(al, self.worth[:n] + lr * (contrib - self.worth[:n]), 0)
        # --- candidates: the error they would remove, against the current types
        on = np.flatnonzero(self.c_on)
        if on.size:
            SC = X @ self.C[on].T
            gain = np.maximum(np.maximum(SC, 0) ** 2 - a1[:, None], 0)
            self.c_age[on] += 1
            lr = 1.0 / np.minimum(self.c_age[on], self.tau)
            gs = gain.sum(0) + self.pend_c[on]
            self.cw[on] += lr * (gs - self.cw[on])
            self.cw2[on] += lr * (gs ** 2 - self.cw2[on])
            # drift toward the inputs each would win
            win = gain.argmax(1)
            g = gain[np.arange(X.shape[0]), win] > 0
            for j in np.unique(win[g]):
                c = on[j]
                xm = X[g & (win == j)].mean(0)
                self.c_hits[c] += 1
                self.C[c] += max(1.0 / self.c_hits[c], self.cand_lr) * (xm - self.C[c])
                self.C[c] /= np.linalg.norm(self.C[c]) + 1e-12
            cover = SC.max(1)
            self.last_cwin = np.where(g, on[win], -1)
        else:
            cover = np.full(X.shape[0], -1.0)
            self.last_cwin = np.full(X.shape[0], -1)
        self.pend_t[:] = 0
        self.pend_c[:] = 0
        # --- seed: the worst-reconstructed input, unless a candidate already beats its type
        i = int(a1.argmin())
        if cover[i] <= s1[i]:
            free = np.flatnonzero(~self.c_on)
            if free.size:
                c = free[0]
            else:
                old = np.flatnonzero(self.c_age >= self.cand_age)
                c = old[self.cw[old].argmin()] if old.size else -1
            if c >= 0 and not (self.c_on[c] and self.cw[c] > self.promote_frac * self.cost):
                self.C[c] = X[i]
                self.c_on[c], self.cw[c], self.c_age[c], self.c_hits[c] = True, 0.0, 0, 1
                self.cw2[c] = 0.0
                self.c_gen[c] += 1
        # --- promote (grow fast): the best ripe candidate worth more than its cost
        sure = self.cw
        if self.z > 0:
            var = np.maximum(self.cw2 - self.cw ** 2, 0)
            sure = self.cw - self.z * np.sqrt(var / np.maximum(np.minimum(self.c_age, self.tau), 1))
        ripe = np.flatnonzero(self.c_on & (self.c_age >= self.cand_age)
                              & (sure > self.promote_frac * self.cost))
        if ripe.size:
            c = ripe[sure[ripe].argmax()]
            self._promote(c)
        # --- prune (slowly)
        if n and self.t % self.prune_every == 0:
            weak = np.flatnonzero(self.alive[:n] & (self.age[:n] >= self.grace)
                                  & (self.worth[:n] < self.prune_frac * self.cost))
            for k in weak:
                self._kill(k)
        if self.t % 1000 == 0:
            self.hist.append((self.t, self.n_alive, self.born, self.died))

    def _promote(self, c):
        dead = np.flatnonzero(~self.alive[: self.n])
        if dead.size:
            k = dead[0]
        elif self.n < self.P.shape[0]:
            k = self.n
            self.n += 1
        else:
            self.full += 1
            return
        live = np.flatnonzero(self.alive[: self.n])
        parent = int(live[(self.P[live] @ self.C[c]).argmax()]) if live.size else -1
        self.P[k] = self.C[c]
        self.alive[k] = True
        if self.inherit and self.on_birth is not None and parent >= 0:
            self.on_birth(k, parent)
        if self.on_promote is not None:
            self.on_promote(k, c, parent)
        self.worth[k], self.age[k] = self.cw[c], 0
        self.c_on[c] = False
        self.born += 1

    def credit(self, types=None, cands=None):
        """Add worth from another error (e.g. value) for this step; it is folded into
        the running averages at the next step, the same way as reconstruction."""
        if types is not None:
            self.pend_t[: types.size] += types
        if cands is not None:
            self.pend_c += cands

    def _kill(self, k):
        self.alive[k] = False
        others = np.flatnonzero(self.alive[: self.n])
        heir = int(others[(self.P[others] @ self.P[k]).argmax()]) if others.size else -1
        if self.on_prune is not None:
            self.on_prune(k, heir)
        self.deaths.append((self.t, int(self.age[k])))
        self.P[k] = 0
        self.worth[k] = self.age[k] = 0
        self.died += 1
