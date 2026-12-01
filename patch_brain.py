"""Patch brain: shared patch nodes (optic lobe) -> optional scene nodes -> motor.

Patch layer: every frame is cut into 5x5 patches (stride 2 on the 32x32 image).
Patch types grow by novelty and are shared by every position, so "ring edge",
"hole", "solid spot" are a few dozen types repeated across the eye. Each
non-blank patch lights its best-matching type (if similar enough).

Feature nodes: one per (patch type, coarse region of a 4x4 grid). A feature
node fires if its type is lit anywhere in its region; its opacity then fades.
Coarse regions keep "hole, upper left" but drop exact pixel positions.

Two ways on to the motor nodes:
  direct: feature nodes link straight to motor nodes. Several balls simply add
          their votes.
  scene : scene nodes grow (by novelty) from the feature-node opacity pattern,
          light by similarity, and link to motor nodes (as in grow_brain).

Links: reward/pain snapshots move links toward +/- motor opacity, weighted by
the opacity of the linked node. Move: strongest opacity-weighted link drive.

Phases: for `pretrain` steps the agent only watches (random moves): patch types
and scene nodes grow, no links are learned.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from grow_error import ErrorGrowth


class PatchAgent:
    def __init__(self, res=32, n_actions=5, patch=5, stride=2, grid=4,
                 patch_new_at=0.6, patch_lr=0.02, max_types=200,
                 mode="direct", feat_decay=0.6, scene_match_at=0.8,
                 scene_new_at=0.8, scene_decay=0.6, scene_lr=0.05,
                 max_scenes=3000, motor_decay=0.8, eta=0.05, explore=0.05,
                 pretrain=20000, learn=True, reflex=0.0, reflex_white=0.06,
                 centered=False, motion=False, motion_trace=0.0, grow_rule="novelty",
                 node_cost=0.01, grow_kw=None, seed=0):
        self.rng = np.random.default_rng(seed)
        self.res = res
        self.patch, self.stride, self.grid = patch, stride, grid
        self.n_pos = (res - patch) // stride + 1
        # region index of each patch position along one axis
        self.region = np.arange(self.n_pos) * grid // self.n_pos
        self.patch_new_at, self.patch_lr, self.max_types = patch_new_at, patch_lr, max_types
        # motion: each patch also holds its pixels that just turned on / off, so a
        # moving ball gets a type per direction
        # motion_trace > 0: compare with a fading trace of recent frames instead of
        # the last frame only, so a slow object keeps a trail (its direction) even
        # on steps it doesn't move a whole pixel
        self.motion, self.prev_frame, self.motion_trace = motion, None, motion_trace
        self.T = np.zeros((max_types, patch * patch * (3 if motion else 1)))  # prototypes
        self.n_types = 0
        # grow_rule "error": types live on the reconstruction error they remove and
        # pay `node_cost` per step (grow_error.py); max_types is then only an allocation
        self.grow_rule, self.node_cost, self.grow_kw = grow_rule, node_cost, grow_kw or {}
        self.pgrow = ErrorGrowth(self.T, node_cost, self._prune_patch,
                                 on_birth=self._birth_patch, **self.grow_kw) \
            if grow_rule == "error" else None
        self.type_hits = np.zeros((max_types, 2))       # diagnostics: foe / food
        self.mode = mode
        self.n_feat = max_types * grid * grid
        self.fa = np.zeros(self.n_feat)                 # feature-node opacity
        self.feat_decay = feat_decay
        # scene layer
        self.S = np.zeros((max_scenes if mode == "scene" else 1, self.n_feat), np.float32)
        self.sa = np.zeros(self.S.shape[0])
        self.n_scenes = 0
        self.scene_match_at, self.scene_new_at = scene_match_at, scene_new_at
        self.scene_decay, self.scene_lr, self.max_scenes = scene_decay, scene_lr, max_scenes
        n_src = self.S.shape[0] if mode == "scene" else self.n_feat
        self.L = np.zeros((n_src, n_actions))           # node -> motor links
        self.m = np.zeros(n_actions)
        self.n_mot = n_actions
        self.motor_decay, self.eta, self.explore = motor_decay, eta, explore
        self.pretrain, self.learn_on, self.t = pretrain, learn, 0
        self.reflex, self.reflex_white = reflex, reflex_white
        self.lit_types = np.zeros(0, int)
        self.centered = centered
        ys, xs = np.mgrid[0:res, 0:res]
        self._xs, self._ys = xs - res / 2 + 0.5, ys - res / 2 + 0.5

    # --- optic lobe ---------------------------------------------------------
    def _patches(self, frame):
        w = sliding_window_view(frame, (self.patch, self.patch))
        w = w[:: self.stride, :: self.stride].reshape(self.n_pos * self.n_pos, -1)
        return w

    def see(self, frame, grow=True):
        """Light patch types at every position; return active feature indices."""
        P = self._patches(frame)
        if self.motion:
            prev = frame if self.prev_frame is None else self.prev_frame
            P = np.hstack([P, self._patches(np.clip(frame - prev, 0, 1)),
                           self._patches(np.clip(prev - frame, 0, 1))])
            tr = getattr(self, "motion_trace", 0.0)
            self.prev_frame = np.maximum(frame, tr * prev) if tr else frame.copy()
        norms = np.linalg.norm(P, axis=1)
        live = np.flatnonzero(norms > 0)                # skip blank patches
        if live.size == 0:
            self.lit_types = self.lit_pos = np.zeros(0, int)
            self.lit_raw = np.zeros((0, self.patch * self.patch))
            return np.zeros(0, int)
        X = P[live] / norms[live, None]
        if getattr(self, "pgrow", None) is not None:
            best, bsim = self.pgrow.match(X, grow)
            self.n_types = self.pgrow.n
        elif self.n_types:
            sim = X @ self.T[: self.n_types].T
            best = sim.argmax(axis=1)
            bsim = sim[np.arange(len(live)), best]
        else:
            best = np.zeros(len(live), int)
            bsim = np.full(len(live), -1.0)
        novel = np.flatnonzero(bsim < self.patch_new_at)
        if grow and novel.size and self.n_types < self.max_types \
                and getattr(self, "pgrow", None) is None:
            i = novel[0]                                # one new type per frame
            self.T[self.n_types] = X[i]
            best[i], bsim[i] = self.n_types, 1.0
            self.n_types += 1
        ok = bsim >= self.patch_new_at
        if grow and ok.any():                           # matches adapt a little
            np.add.at(self.T, best[ok], self.patch_lr * (X[ok] - self.T[best[ok]]))
            u = np.unique(best[ok])
            self.T[u] /= np.linalg.norm(self.T[u], axis=1, keepdims=True)
        pos = live[ok]
        types = best[ok]
        self.lit_types, self.lit_pos = types, pos
        self.lit_raw = P[pos, : self.patch * self.patch]  # raw pixels of lit patches
        ry, rx = self.region[pos // self.n_pos], self.region[pos % self.n_pos]
        return np.unique(types * self.grid * self.grid + ry * self.grid + rx)

    def _prune_patch(self, k, heir):
        """Patch type k died (error growth): clear what hangs on it."""
        self.type_hits[k] = 0

    def _birth_patch(self, k, parent):
        """Patch type k split off `parent` (error growth with inherit)."""

    def n_alive_types(self):
        return self.pgrow.n_alive if getattr(self, "pgrow", None) is not None else self.n_types

    # --- central brain ------------------------------------------------------
    def _scenes(self, grow):
        self.sa[: self.n_scenes] *= self.scene_decay
        n = np.linalg.norm(self.fa)
        if n == 0:
            return
        x = self.fa / n
        if self.n_scenes:
            sim = self.S[: self.n_scenes] @ x
            k = int(sim.argmax())
            lit = np.clip((sim - self.scene_match_at) / (1 - self.scene_match_at), 0, 1) ** 2
            self.sa[: self.n_scenes] = np.maximum(self.sa[: self.n_scenes], lit)
            if sim[k] >= self.scene_new_at:
                if grow:
                    self.S[k] += self.scene_lr * (x - self.S[k])
                    self.S[k] /= np.linalg.norm(self.S[k])
                return
        if grow and self.n_scenes < self.max_scenes:
            self.S[self.n_scenes] = x
            self.sa[self.n_scenes] = 1.0
            self.n_scenes += 1

    def _source(self):
        return self.sa[: self.n_scenes] if self.mode == "scene" else self.fa

    def _snapshot(self, sign):
        a = self._source()
        k = len(a)
        m = self.m - self.m.mean() if self.centered else self.m
        self.L[:k] += self.eta * a[:, None] * (sign * m[None, :] - self.L[:k])

    def _reflex_move(self, frame):
        white = frame > 0.5
        if self.reflex <= 0 or white.mean() < self.reflex_white:
            return None
        cx, cy = self._xs[white].mean(), self._ys[white].mean()
        if abs(cx) >= abs(cy):
            return 1 if cx > 0 else 2
        return 3 if cy > 0 else 4

    def act(self, frame, reward):
        self.t += 1
        learning = self.learn_on and self.t > self.pretrain
        if learning and reward:
            for _ in range(int(round(abs(reward)))):
                self._snapshot(np.sign(reward))
        grow = self.learn_on
        feats = self.see(frame, grow)
        self.fa *= self.feat_decay
        self.fa[feats] = 1.0
        if self.mode == "scene":
            self._scenes(grow)
        self.m *= self.motor_decay

        forced = self._reflex_move(frame)
        a = self._source()
        if forced is not None:
            action = forced
        elif self.t <= self.pretrain or a.sum() < 1e-3 or self.rng.random() < self.explore:
            action = int(self.rng.integers(self.n_mot))
        else:
            drive = a @ self.L[: len(a)] / a.sum()
            best = np.flatnonzero(drive >= drive.max() - 1e-12)
            action = int(self.rng.choice(best))
        self.m[action] = 1.0
        return action


def save_patch_types(agent, path, purity=None):
    import matplotlib.pyplot as plt
    n = agent.n_types
    cols = 20
    rows = max(1, int(np.ceil(n / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 0.8, rows * 0.95), squeeze=False)
    for i, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if i < n:
            ax.imshow(agent.T[i][: agent.patch ** 2].reshape(agent.patch, agent.patch), cmap="gray", vmin=0)
            if purity is not None and not np.isnan(purity[i]):
                ax.set_title(f"{purity[i]:.0%}", fontsize=7,
                             color="green" if purity[i] > 0.7 else
                             "red" if purity[i] < 0.3 else "black")
    fig.suptitle("Grown patch types (title: share of firings on food, near balls)")
    fig.tight_layout(); fig.savefig(path, dpi=80)
    plt.close(fig)
