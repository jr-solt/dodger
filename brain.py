"""A brain-style agent that learns with LOCAL rules only (no backprop).

Pipeline per frame:
  retina   : fixed preprocessing — downsample, plus ON/OFF change channels
  cortex   : sparse predictive-coding layer. Latent units try to reconstruct
             the retina; error units = input - prediction. Weights change by
             (error at one end) x (activity at the other end). Local.
  world    : predicts the next cortex state from current state + own action
             (efference copy). Delta rule: (prediction error) x (input). Local.
  actor    : picks a move. Three-factor rule: pre x post activity leaves a
             fading tag (eligibility trace); a global "dopamine" signal
             (reward prediction error from the critic) turns tags into
             permanent weight changes.
  critic   : predicts future reward; its surprise is the dopamine signal.
  reflex   : optional innate looming-escape bias (evolution's pre-training).
"""
import numpy as np


def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


class Retina:
    def __init__(self, res=32, pool=2):
        self.pool = pool
        self.out_res = res // pool
        self.prev = None

    def __call__(self, frame):
        p = self.pool
        r = self.out_res
        f = frame.reshape(r, p, r, p).mean(axis=(1, 3))
        if self.prev is None:
            self.prev = f
        d = f - self.prev
        self.prev = f
        on, off = np.maximum(d, 0), np.maximum(-d, 0)
        return np.concatenate([f.ravel(), on.ravel(), off.ravel()]), f, on

    def reset(self):
        self.prev = None


class Cortex:
    """Sparse coding / predictive coding (Olshausen-Field, Rao-Ballard style)."""

    def __init__(self, n_in, n_latent=128, lam=0.05, infer_steps=15,
                 infer_rate=0.2, lr=0.01, rng=None):
        rng = rng or np.random.default_rng(0)
        self.D = rng.normal(0, 1, (n_in, n_latent))
        self.D /= np.linalg.norm(self.D, axis=0, keepdims=True)
        self.lam, self.steps, self.eta, self.lr = lam, infer_steps, infer_rate, lr

    def infer(self, x):
        z = np.zeros(self.D.shape[1])
        for _ in range(self.steps):
            err = x - self.D @ z                  # error units
            z = np.maximum(z + self.eta * (self.D.T @ err - self.lam), 0)
        err = x - self.D @ z
        return z, err

    def learn(self, z, err):
        if z.any():
            self.D += self.lr * np.outer(err, z)  # error x latent activity
            self.D /= np.linalg.norm(self.D, axis=0, keepdims=True) + 1e-8


class WorldModel:
    """Predict next latent state from current state + own action."""

    def __init__(self, n_latent, n_actions, lr=0.01):
        self.W = np.zeros((n_latent, n_latent + n_actions + 1))
        self.n_actions = n_actions
        self.lr = lr

    def _inp(self, z, a):
        oh = np.zeros(self.n_actions)
        oh[a] = 1
        return np.concatenate([z, oh, [1.0]])

    def predict(self, z, a):
        return self.W @ self._inp(z, a)

    def learn(self, z, a, z_next):
        inp = self._inp(z, a)
        err = z_next - self.W @ inp
        self.W += self.lr * np.outer(err, inp)    # delta rule: error x input
        return float((err ** 2).mean())


class Agent:
    def __init__(self, res=32, n_actions=5, n_latent=128, reflex=0.0,
                 learn=True, gamma=0.95, trace_decay=0.8, lr_actor=0.05,
                 lr_critic=0.05, curiosity=0.0, seed=0):
        self.rng = np.random.default_rng(seed)
        self.retina = Retina(res)
        n_in = 3 * self.retina.out_res ** 2
        self.cortex = Cortex(n_in, n_latent, rng=self.rng)
        self.world = WorldModel(n_latent, n_actions)
        self.n_state = n_latent + 1
        self.theta = np.zeros((n_actions, self.n_state))   # actor
        self.w = np.zeros(self.n_state)                     # critic
        self.e_theta = np.zeros_like(self.theta)            # eligibility tags
        self.e_w = np.zeros_like(self.w)
        self.n_actions = n_actions
        self.reflex = reflex
        self.learn_on = learn
        self.gamma, self.lam_tr = gamma, trace_decay
        self.lr_a, self.lr_c = lr_actor, lr_critic
        self.curiosity = curiosity
        self.prev = None          # (s, z, a, pi)
        self.last_dopamine = 0.0
        self.last_pred_err = 0.0

    def _looming_bias(self, on):
        """Innate escape: expansion concentrated on one side -> move away."""
        r = on.shape[0]
        h = r // 2
        L, R = on[:, :h].sum(), on[:, h:].sum()
        T, B = on[:h, :].sum(), on[h:, :].sum()
        bias = np.zeros(self.n_actions)
        bias[1], bias[2] = R - L, L - R     # left / right
        bias[3], bias[4] = B - T, T - B     # up / down
        return self.reflex * bias

    def act(self, frame, reward):
        x, f, on = self.retina(frame)
        z, err = self.cortex.infer(x)
        # divisive normalization (cortex does this too): keeps learning stable
        s = np.concatenate([z / (np.linalg.norm(z) + 1e-6), [1.0]])

        if self.learn_on:
            self.cortex.learn(z, err)
            if self.prev is not None:
                ps, pz, pa, ppi = self.prev
                self.last_pred_err = self.world.learn(pz, pa, z)
                r = reward + self.curiosity * self.last_pred_err
                # dopamine = reward prediction error
                delta = r + self.gamma * self.w @ s - self.w @ ps
                self.last_dopamine = delta
                self.w += self.lr_c * delta * self.e_w
                self.theta += self.lr_a * delta * self.e_theta

        logits = self.theta @ s + self._looming_bias(on)
        pi = softmax(logits)
        a = self.rng.choice(self.n_actions, p=pi)

        if self.learn_on:
            # tag the synapses that were just used (pre x post), fading
            self.e_w = self.gamma * self.lam_tr * self.e_w + s
            post = -pi
            post[a] += 1
            self.e_theta = self.gamma * self.lam_tr * self.e_theta + np.outer(post, s)

        self.prev = (s, z, a, pi)
        return a


class RandomAgent:
    def __init__(self, n_actions=5, seed=0):
        self.rng = np.random.default_rng(seed)
        self.n = n_actions

    def act(self, frame, reward):
        return self.rng.integers(self.n)
