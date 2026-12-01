"""Growing brain: starts with only motor, reward and pain nodes, grows pattern nodes.

Input pattern each frame: current 16x16 brightness (shape) + a fading brightness
trace (where the ball has been = motion), as one vector.

Pattern nodes: each stores one pattern. Its opacity is set by how similar the
current input is (cosine similarity, thresholded) and otherwise fades. So the
node opacities change every frame: they are "what am I looking at".

Growth (novelty): if no node matches the input above `new_at`, a new node is
created holding the current pattern. Otherwise the best match moves a little
toward the input (so similar scenes share a node and growth stays bounded).

Consequences: when reward or pain nodes fire, the moment is snapshotted:
links from pattern nodes to motor nodes move toward +motor opacity (reward)
or -motor opacity (pain), weighted by how bright each pattern node is.

Action: motor drive = opacity-weighted links from bright pattern nodes; best
move wins (ties random). No bright nodes -> random move.

Phases: for the first `pretrain` steps the agent only watches (random moves,
nodes grow, no links learned) so it learns to tell scenes apart first.
"""
import numpy as np


class GrowingAgent:
    def __init__(self, res=32, n_actions=5, pool=2, trace=0.6, node_decay=0.6,
                 motor_decay=0.8, match_at=0.8, new_at=0.8, proto_lr=0.05,
                 max_nodes=10000, eta=0.05, explore=0.05, pretrain=20000,
                 learn=True, reflex=0.0, reflex_white=0.06, seed=0):
        self.rng = np.random.default_rng(seed)
        self.pool, self.r = pool, res // pool
        self.dim = 2 * self.r * self.r
        self.trace_decay, self.node_decay, self.motor_decay = trace, node_decay, motor_decay
        self.match_at, self.new_at, self.proto_lr = match_at, new_at, proto_lr
        self.max_nodes, self.eta, self.explore = max_nodes, eta, explore
        self.pretrain, self.learn_on = pretrain, learn
        self.reflex, self.reflex_white = reflex, reflex_white
        self.n_mot = n_actions
        self.P = np.zeros((max_nodes, self.dim))    # stored patterns (unit length)
        self.L = np.zeros((max_nodes, n_actions))   # pattern node -> motor links
        self.a = np.zeros(max_nodes)                # pattern node opacity
        self.m = np.zeros(n_actions)                # motor opacity
        self.n = 0
        self.tr = np.zeros(self.r * self.r)
        self.t = 0
        self.winner = -1
        ys, xs = np.mgrid[0:res, 0:res]
        self._xs, self._ys = xs - res / 2 + 0.5, ys - res / 2 + 0.5

    def _pattern(self, frame):
        p, r = self.pool, self.r
        f = frame.reshape(r, p, r, p).mean(axis=(1, 3)).ravel()
        self.tr = self.trace_decay * self.tr + f
        x = np.concatenate([f, self.tr / (1 + self.trace_decay)])
        n = np.linalg.norm(x)
        return x / n if n > 0 else None

    def recognize(self, x):
        """Update pattern-node opacities from similarity; grow on novelty."""
        self.a[: self.n] *= self.node_decay
        self.winner = -1
        if x is None:
            return
        if self.n:
            sim = self.P[: self.n] @ x
            k = int(sim.argmax())
            lit = np.clip((sim - self.match_at) / (1 - self.match_at), 0, 1) ** 2
            self.a[: self.n] = np.maximum(self.a[: self.n], lit)
            if sim[k] >= self.new_at or self.n >= self.max_nodes:
                self.winner = k
                if sim[k] >= self.new_at:             # only true matches adapt
                    self.P[k] += self.proto_lr * (x - self.P[k])
                    self.P[k] /= np.linalg.norm(self.P[k])
                return
        if self.n < self.max_nodes:                   # novelty: grow a node
            self.P[self.n] = x
            self.a[self.n] = 1.0
            self.winner = self.n
            self.n += 1

    def _snapshot(self, sign):
        a = self.a[: self.n, None]
        self.L[: self.n] += self.eta * a * (sign * self.m[None, :] - self.L[: self.n])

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
        self.recognize(self._pattern(frame))
        self.m *= self.motor_decay

        forced = self._reflex_move(frame)
        a = self.a[: self.n]
        if forced is not None:
            action = forced
        elif self.t <= self.pretrain or a.sum() < 1e-3 \
                or self.rng.random() < self.explore:
            action = int(self.rng.integers(self.n_mot))
        else:
            drive = a @ self.L[: self.n] / a.sum()
            best = np.flatnonzero(drive >= drive.max() - 1e-12)
            action = int(self.rng.choice(best))
        self.m[action] = 1.0                          # chosen move fires
        return action
