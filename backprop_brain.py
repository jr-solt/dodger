"""Baseline: a standard deep RL agent trained with backpropagation (DQN).

For comparison with the local-rule brains. Same eye (32x32 black-and-white
frames), same 5 moves, same reward (+1 food caught, -1 foe hit). Nothing about
balls, food or foes is built in.

Network (plain numpy, ~302k weights, about the size of the object brain's
behaviour-relevant weights: patch types 5k + object prototypes 60k + value
links 118k + shift kernels 122k = ~305k):

    input  4 x 32 x 32   last 4 frames (short-term memory, like fading opacity)
    conv1  16 x 5x5, stride 2, ReLU  -> 16 x 14 x 14   (the 14x14 patch grid)
    conv2  32 x 3x3, stride 2, ReLU  -> 32 x 6 x 6
    fc1    1152 -> 256, ReLU
    out    256 -> 5 Q-values (one per move)

Body (`body=True`, train.py `--body`): the 4 wall-touch bits of the last 4
frames (16 inputs) join the conv output at fc1 (+4k weights). Like the object
brain's `--body`, only touch is used, not position.

Learning: double DQN with experience replay, a target network, Huber loss,
n-step returns and Adam. All weights learn from one global error, backpropagated
through every layer (the thing the other brains avoid).

Phases mirror the object brain: for `pretrain` steps exploration decays from
random to `explore` (0.05, the object brain's exploration rate).
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def im2col(x, k, s):
    """x (N, C, H, W) -> cols (N, Ho, Wo, C*k*k)."""
    w = sliding_window_view(x, (k, k), axis=(2, 3))[:, :, ::s, ::s]   # N C Ho Wo k k
    N, C, Ho, Wo = w.shape[:4]
    return w.transpose(0, 2, 3, 1, 4, 5).reshape(N, Ho, Wo, C * k * k)


def col2im(dcols, shape, k, s):
    """Adjoint of im2col: dcols (N, Ho, Wo, C*k*k) -> dx (N, C, H, W)."""
    N, C, H, W = shape
    Ho, Wo = dcols.shape[1:3]
    d = dcols.reshape(N, Ho, Wo, C, k, k)
    dx = np.zeros(shape, dcols.dtype)
    for i in range(k):
        for j in range(k):
            dx[:, :, i:i + s * Ho:s, j:j + s * Wo:s] += d[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    return dx


class ConvQNet:
    """Conv-conv-fc-fc Q-network with manual forward/backward passes."""

    def __init__(self, in_ch=4, res=32, n_out=5, c1=16, c2=32, hidden=256, n_extra=0, seed=0):
        rng = np.random.default_rng(seed)
        self.k1, self.s1, self.k2, self.s2 = 5, 2, 3, 2
        h1 = (res - self.k1) // self.s1 + 1
        h2 = (h1 - self.k2) // self.s2 + 1
        flat = c2 * h2 * h2 + n_extra
        self.n_extra = n_extra
        he = lambda fan_in, shape: (rng.normal(0, np.sqrt(2 / fan_in), shape)).astype(np.float32)
        self.p = {
            "W1": he(in_ch * 25, (in_ch * self.k1 ** 2, c1)), "b1": np.zeros(c1, np.float32),
            "W2": he(c1 * 9, (c1 * self.k2 ** 2, c2)), "b2": np.zeros(c2, np.float32),
            "W3": he(flat, (flat, hidden)), "b3": np.zeros(hidden, np.float32),
            "W4": (rng.normal(0, 0.01, (hidden, n_out))).astype(np.float32),
            "b4": np.zeros(n_out, np.float32),
        }

    def n_params(self):
        return sum(v.size for v in self.p.values())

    def copy_from(self, other):
        self.p = {k: v.copy() for k, v in other.p.items()}

    def forward(self, x, keep=False, extra=None):
        p = self.p
        c1 = im2col(x, self.k1, self.s1)                       # N 14 14 100
        a1 = np.maximum(c1 @ p["W1"] + p["b1"], 0)             # N 14 14 16
        a1c = a1.transpose(0, 3, 1, 2)                         # N 16 14 14
        c2 = im2col(a1c, self.k2, self.s2)                     # N 6 6 144
        a2 = np.maximum(c2 @ p["W2"] + p["b2"], 0)             # N 6 6 32
        f = a2.reshape(len(x), -1)
        if self.n_extra:
            f = np.concatenate([f, extra.reshape(len(x), -1)], 1)
        h = np.maximum(f @ p["W3"] + p["b3"], 0)
        q = h @ p["W4"] + p["b4"]
        if keep:
            self.cache = (c1, a1, a1c.shape, c2, a2, f, h)
        return q

    def backward(self, dq):
        """Gradients of sum(dq * q) w.r.t. every weight (after forward(keep=True))."""
        p = self.p
        c1, a1, a1shape, c2, a2, f, h = self.cache
        g = {"W4": h.T @ dq, "b4": dq.sum(0)}
        dh = (dq @ p["W4"].T) * (h > 0)
        g["W3"], g["b3"] = f.T @ dh, dh.sum(0)
        df = dh @ p["W3"].T
        if self.n_extra:
            df = df[:, :-self.n_extra]
        da2 = df.reshape(a2.shape) * (a2 > 0)
        g["W2"] = c2.reshape(-1, c2.shape[-1]).T @ da2.reshape(-1, da2.shape[-1])
        g["b2"] = da2.sum((0, 1, 2))
        dc2 = da2 @ p["W2"].T
        da1 = col2im(dc2, a1shape, self.k2, self.s2).transpose(0, 2, 3, 1) * (a1 > 0)
        g["W1"] = c1.reshape(-1, c1.shape[-1]).T @ da1.reshape(-1, da1.shape[-1])
        g["b1"] = da1.sum((0, 1, 2))
        return g


class Adam:
    def __init__(self, params, lr=2.5e-4, b1=0.9, b2=0.999, eps=1e-6):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads, clip=10.0):
        norm = np.sqrt(sum(float((g ** 2).sum()) for g in grads.values()))
        scale = min(1.0, clip / (norm + 1e-8))
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for k, g in grads.items():
            g = g * scale
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            params[k] -= (self.lr * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + self.eps)).astype(np.float32)


class BackpropAgent:
    """Double DQN on stacked frames. act(frame, reward) like the other brains:
    `reward` is the outcome of the previous move."""

    def __init__(self, n_actions=5, stack=4, gamma=0.97, n_step=3, lr=2.5e-4, batch=32,
                 buffer=100_000, train_every=1, target_every=2000, pretrain=20000,
                 explore=0.05, learn_start=2000, hidden=256, body=False, learn=True, seed=0, **_):
        self.rng = np.random.default_rng(seed)
        self.n_act, self.stack, self.gamma, self.n_step = n_actions, stack, gamma, n_step
        self.batch, self.train_every, self.target_every = batch, train_every, target_every
        self.pretrain, self.explore, self.learn_start = pretrain, explore, learn_start
        self.learn_on = learn
        self.body_on = body
        n_extra = 4 * stack if body else 0
        self.net = ConvQNet(in_ch=stack, hidden=hidden, n_extra=n_extra, seed=seed)
        self.target = ConvQNet(in_ch=stack, hidden=hidden, n_extra=n_extra, seed=seed)
        self.target.copy_from(self.net)
        self.opt = Adam(self.net.p, lr=lr)
        # replay: frames stored once; a state is the last `stack` frame indices
        self.cap = buffer
        self.frames = np.zeros((buffer, 32, 32), np.uint8)
        self.touch = np.zeros((buffer, 4), np.uint8)
        self.acts = np.zeros(buffer, np.int64)
        self.rews = np.zeros(buffer, np.float32)
        self.n_stored, self.t = 0, 0
        self.hist, self.thist = [], []     # last `stack` frames / touches (current state)
        self.prev_a = None
        self.last_loss = 0.0

    def n_params(self):
        return self.net.n_params()

    def _state(self, idx):
        """Stacked states (frames, touches) for buffer indices idx (idx is the newest)."""
        j = (idx[:, None] + np.arange(-self.stack + 1, 1)) % self.cap
        return self.frames[j].astype(np.float32), self.touch[j].astype(np.float32)

    def _epsilon(self):
        if self.t >= self.pretrain:
            return self.explore
        return 1.0 + (self.explore - 1.0) * self.t / self.pretrain

    def act(self, frame, reward, body=None):
        self.t += 1
        f = (frame > 0.5).astype(np.uint8)
        tc = (np.asarray(body["touch"]) > 0.5).astype(np.uint8) if body is not None \
            else np.zeros(4, np.uint8)
        if self.learn_on:
            # buffer slot i holds frame_i, the move taken on it, and the reward that followed
            i = (self.t - 1) % self.cap
            if self.prev_a is not None:
                j = (i - 1) % self.cap
                self.acts[j], self.rews[j] = self.prev_a, reward
            self.frames[i], self.touch[i] = f, tc
            self.n_stored = min(self.n_stored + 1, self.cap)
        self.hist = (self.hist + [f])[-self.stack:]
        self.thist = (self.thist + [tc])[-self.stack:]
        while len(self.hist) < self.stack:
            self.hist.insert(0, f)
        while len(self.thist) < self.stack:
            self.thist.insert(0, tc)
        if self.rng.random() < (self._epsilon() if self.learn_on else 0.0):
            a = int(self.rng.integers(self.n_act))
        else:
            q = self.net.forward(np.stack(self.hist)[None].astype(np.float32),
                                 extra=np.stack(self.thist)[None].astype(np.float32))[0]
            a = int(np.argmax(q))
        self.prev_a = a
        if self.learn_on and self.t > self.learn_start and self.t % self.train_every == 0:
            self._train()
            if self.t % self.target_every == 0:
                self.target.copy_from(self.net)
        return a

    def _train(self):
        # a transition starting at slot i needs frames i-stack+1 .. i+n (all
        # filled, i+n older than the current slot) and its n rewards known
        cur = (self.t - 1) % self.cap
        span = self.n_stored - self.stack - self.n_step - 1
        if span < self.batch:
            return
        back = self.rng.integers(self.n_step + 1, self.n_step + 1 + span, self.batch)
        idx = (cur - back) % self.cap
        n, g = self.n_step, self.gamma
        R = sum(g ** k * self.rews[(idx + k) % self.cap] for k in range(n))
        (s, ts), (s2, ts2) = self._state(idx), self._state((idx + n) % self.cap)
        # double DQN: online net picks the next move, target net values it
        a2 = self.net.forward(s2, extra=ts2).argmax(1)
        q2 = self.target.forward(s2, extra=ts2)[np.arange(self.batch), a2]
        y = R + g ** n * q2
        q = self.net.forward(s, keep=True, extra=ts)
        a = self.acts[idx]
        err = q[np.arange(self.batch), a] - y
        dq = np.zeros_like(q)
        dq[np.arange(self.batch), a] = np.clip(err, -1, 1) / self.batch     # Huber
        self.opt.step(self.net.p, self.net.backward(dq))
        self.last_loss = float(np.mean(err ** 2))


def grad_check(seed=0):
    """Compare backprop gradients with finite differences on a tiny batch."""
    net = ConvQNet(in_ch=2, n_extra=8, seed=seed)
    for k in net.p:
        net.p[k] = net.p[k].astype(np.float64)
    rng = np.random.default_rng(seed)
    x = (rng.random((3, 2, 32, 32)) > 0.8).astype(np.float64)
    e = (rng.random((3, 8)) > 0.5).astype(np.float64)
    dq = rng.normal(size=(3, 5))
    net.forward(x, keep=True, extra=e)
    g = net.backward(dq)
    worst = 0.0
    for k, w in net.p.items():
        for _ in range(5):
            i = tuple(rng.integers(s) for s in w.shape)
            old = w[i]
            w[i] = old + 1e-5; lp = (net.forward(x, extra=e) * dq).sum()
            w[i] = old - 1e-5; lm = (net.forward(x, extra=e) * dq).sum()
            w[i] = old
            num = (lp - lm) / 2e-5
            worst = max(worst, abs(num - g[k][i]) / max(1e-6, abs(num) + abs(g[k][i])))
    return worst


if __name__ == "__main__":
    print("params", ConvQNet().n_params(), "with body", ConvQNet(n_extra=16).n_params(), " grad check worst rel err", grad_check())
