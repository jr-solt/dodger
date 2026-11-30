"""3D ball world rendered to a low-res black-and-white camera image.

The camera sits at z=0 and can slide in x/y. Balls spawn far away (z=far),
aimed at where the camera is at spawn time (plus noise), and fly toward z=0.
A ball that reaches z=0 within `hit_radius` of the camera is a hit.

Forage task (food_frac > 0): each ball is either a foe (solid disk, -1 on hit)
or food (hollow ring, +1 on catch). A looming reflex dodges both, so it can't
win; the agent has to learn to tell them apart and catch food.
"""
import numpy as np

# 0 stay, 1 left (-x), 2 right (+x), 3 up (-y), 4 down (+y)
ACTIONS = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], dtype=float)


class BallWorld:
    def __init__(self, res=32, seed=0, spawn_every=12, ball_speed=0.5,
                 ball_radius=0.6, hit_radius=0.9, arena=3.0, move_step=0.25,
                 far=15.0, fov_half=0.6, aim_noise=0.4, spawn_spread=2.0,
                 food_frac=0.0, ring_inner=0.55):
        self.res = res
        self.rng = np.random.default_rng(seed)
        self.spawn_every = spawn_every
        self.ball_speed = ball_speed
        self.ball_radius = ball_radius
        self.hit_radius = hit_radius
        self.arena = arena
        self.move_step = move_step
        self.far = far
        self.fov_half = fov_half
        self.aim_noise = aim_noise
        self.spawn_spread = spawn_spread
        self.food_frac = food_frac
        self.ring_inner = ring_inner
        ys, xs = np.mgrid[0:res, 0:res]
        self._xs = xs + 0.5
        self._ys = ys + 0.5
        self.reset()

    def reset(self):
        self.cam = np.zeros(2)
        self.moved = 0.0
        self.balls = []  # list of [pos(3), vel(3), is_food]
        self.t = 0
        return self.render()

    def _spawn(self):
        target = self.cam + self.rng.normal(0, self.aim_noise, 2)
        start_xy = target + self.rng.uniform(-self.spawn_spread, self.spawn_spread, 2)
        steps = self.far / self.ball_speed
        vel = np.array([*(target - start_xy) / steps, -self.ball_speed])
        is_food = self.rng.random() < self.food_frac
        self.balls.append([np.array([*start_xy, self.far]), vel, is_food])

    def body(self):
        """Body senses (not vision): wall touch on each side (left, right, up,
        down) and where the camera is (proprioception, scaled to [-1, 1]).
        `moved` (whether the last move moved the camera) is kept for analysis;
        no brain uses it."""
        a = self.arena - 1e-9
        touch = np.array([self.cam[0] <= -a, self.cam[0] >= a,
                          self.cam[1] <= -a, self.cam[1] >= a], dtype=float)
        return {"pos": self.cam / self.arena, "touch": touch, "moved": self.moved}

    def step(self, action):
        old = self.cam.copy()
        self.cam = np.clip(self.cam + ACTIONS[action] * self.move_step,
                           -self.arena, self.arena)
        self.moved = float(not np.allclose(old, self.cam))
        hits = arrived = eaten = food_arrived = 0
        alive = []
        for ball in self.balls:
            pos, vel, is_food = ball
            pos += vel
            if pos[2] <= 0:
                touch = np.linalg.norm(pos[:2] - self.cam) < self.hit_radius
                if is_food:
                    food_arrived += 1
                    eaten += touch
                else:
                    arrived += 1
                    hits += touch
            else:
                alive.append(ball)
        self.balls = alive
        self.t += 1
        if self.t % self.spawn_every == 0:
            self._spawn()
        reward = float(eaten) - hits
        return self.render(), reward, {"hits": hits, "arrived": arrived,
                                       "eaten": eaten, "food_arrived": food_arrived}

    def render(self):
        img = np.zeros((self.res, self.res))
        half = self.res / 2
        for pos, _, is_food in self.balls:
            z = pos[2]
            if z < 0.3:
                continue
            rel = pos[:2] - self.cam
            u = rel / z / self.fov_half          # normalized screen coords [-1, 1]
            px, py = (u + 1) * half
            r = self.ball_radius / z / self.fov_half * half
            r = max(r, 0.5)
            d2 = (self._xs - px) ** 2 + (self._ys - py) ** 2
            mask = d2 <= r ** 2
            if is_food:                       # hollow ring (needs r >~ 1.5 px)
                mask &= d2 > (self.ring_inner * r) ** 2
            img[mask] = 1.0
        return img
