"""Run the ball-dodging experiment.

Examples:
  python train.py --mode random
  python train.py --mode reflex
  python train.py --mode learn
  python train.py --mode learn+reflex
  python train.py --compare            # run all four, plot together
  python train.py --compare --task forage   # foes (disks) vs food (rings)
"""
import argparse
import csv
import os
import time

# Small matrices: one BLAS thread is much faster, and parallel runs don't fight
# over cores (4 runs x many threads made steps ~15x slower).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import importlib.util

import numpy as np

from brain import Agent, RandomAgent
from matrix_brain import MatrixAgent, save_motor_maps
from opacity_brain import OpacityAgent, save_opacity_maps
from grow_brain import GrowingAgent
from patch_brain import PatchAgent, save_patch_types
from imagine_brain import ImagineAgent, ObjectAgent, WholeObjectAgent, HabitAgent, save_outcome_maps
from backprop_brain import BackpropAgent
from world import BallWorld

HAVE_MPL = importlib.util.find_spec("matplotlib") is not None  # images are optional

MODES = ["random", "reflex", "learn", "learn+reflex"]


def make_agent(mode, seed, reflex_strength, brain="old", pretrain=20000,
               patch_mode="direct", shift="builtin", shared_error=False, chain=0.0, chain_mode="global", delay=1, horizon=4, motion=False, body=False, **kw):
    if mode == "random":
        return RandomAgent(seed=seed)
    if brain in ("imagine", "object", "whole", "habit"):
        cls = {"imagine": ImagineAgent, "object": ObjectAgent, "whole": WholeObjectAgent,
               "habit": HabitAgent}[brain]
        return cls(reflex=1.0 if "reflex" in mode else 0.0, shift_mode=shift,
                   shared_error=shared_error, chain=chain, chain_mode=chain_mode, delay=delay, horizon=horizon, motion=motion, body=body, learn="learn" in mode, **kw,
                   pretrain=pretrain, seed=seed)
    if brain == "backprop":
        return BackpropAgent(learn="learn" in mode, pretrain=pretrain, body=body, seed=seed, **kw)
    if brain == "patch":
        return PatchAgent(reflex=1.0 if "reflex" in mode else 0.0, mode=patch_mode,
                          learn="learn" in mode, pretrain=pretrain, seed=seed)
    if brain == "grow":
        return GrowingAgent(reflex=1.0 if "reflex" in mode else 0.0,
                            learn="learn" in mode, pretrain=pretrain, seed=seed)
    if brain == "opacity":
        return OpacityAgent(reflex=1.0 if "reflex" in mode else 0.0,
                            learn="learn" in mode, seed=seed)
    if brain == "matrix":
        return MatrixAgent(reflex=1.0 if "reflex" in mode else 0.0,
                           learn="learn" in mode, seed=seed)
    if mode == "reflex":
        return Agent(reflex=reflex_strength, learn=False, seed=seed, **kw)
    if mode == "learn":
        return Agent(reflex=0.0, learn=True, seed=seed, **kw)
    if mode == "learn+reflex":
        return Agent(reflex=reflex_strength, learn=True, seed=seed, **kw)
    raise ValueError(mode)


TASKS = {"dodge": dict(food_frac=0.0), "forage": dict(food_frac=0.5)}


def run(mode, steps, seed, window, reflex_strength, gif_path=None, gif_last=400,
        task="dodge", agent_kw=None, relief=False):
    world = BallWorld(seed=seed, **TASKS[task])
    forage = TASKS[task]["food_frac"] > 0
    agent = make_agent(mode, seed, reflex_strength, **(agent_kw or {}))
    frame, reward = world.reset(), 0.0
    curve, hits_w, arrived_w, eaten_w, food_w = [], 0, 0, 0, 0
    frames = []
    t0 = time.time()
    for t in range(1, steps + 1):
        a = agent.act(frame, reward, world.body()) if getattr(agent, "body_on", False) \
            else agent.act(frame, reward)
        frame, reward, info = world.step(a)
        if relief:                      # a foe that passes without hitting = reward
            reward += info["arrived"] - info["hits"]
        hits_w += info["hits"]
        arrived_w += info["arrived"]
        eaten_w += info["eaten"]
        food_w += info["food_arrived"]
        if gif_path and t > steps - gif_last:
            frames.append((frame * 255).astype(np.uint8))
        if t % window == 0:
            rate = hits_w / max(arrived_w, 1)
            eat = eaten_w / max(food_w, 1)
            curve.append((t, rate, eat))
            extra = f"  food caught {eat:5.1%}  score {eat - rate:+.2f}" if forage else ""
            print(f"[{mode:>12}] step {t:>7}  hit rate {rate:5.1%}  "
                  f"({hits_w}/{arrived_w}){extra}  {time.time() - t0:5.0f}s", flush=True)
            hits_w = arrived_w = eaten_w = food_w = 0
    if gif_path and frames:
        import imageio
        big = [np.kron(f, np.ones((8, 8), dtype=np.uint8)) for f in frames]
        imageio.mimsave(gif_path, big, duration=0.05)
    return curve, agent


def save_features(agent, path):
    import matplotlib.pyplot as plt
    D = agent.cortex.D
    r = agent.retina.out_res
    n = min(64, D.shape[1])
    fig, axes = plt.subplots(8, 8 * 2, figsize=(16, 8))
    for i in range(n):
        col = D[:, i]
        lum = col[: r * r].reshape(r, r)
        on = col[r * r: 2 * r * r].reshape(r, r) - col[2 * r * r:].reshape(r, r)
        ax1, ax2 = axes[i // 8, (i % 8) * 2], axes[i // 8, (i % 8) * 2 + 1]
        ax1.imshow(lum, cmap="gray")
        ax2.imshow(on, cmap="bwr", vmin=-abs(on).max(), vmax=abs(on).max())
        ax1.axis("off"); ax2.axis("off")
    fig.suptitle("Learned cortex features: brightness (gray) | change ON-OFF (red/blue)")
    fig.savefig(path, dpi=80)
    plt.close(fig)


def plot(curves, path, forage=False):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed: no plot)")
        return
    n = 3 if forage else 1
    fig, axes = plt.subplots(1, n, figsize=(8 * n if n == 1 else 15, 4.5), squeeze=False)
    axes = axes[0]
    for mode, curve in curves.items():
        t, r, e = zip(*curve)
        axes[0].plot(t, r, label=mode, marker=".")
        if forage:
            axes[1].plot(t, e, label=mode, marker=".")
            axes[2].plot(t, np.array(e) - np.array(r), label=mode, marker=".")
    axes[0].set_ylabel("foe hit rate (lower = better)")
    if forage:
        axes[1].set_ylabel("food catch rate (higher = better)")
        axes[2].set_ylabel("score = food caught - foe hit rate")
        axes[2].axhline(0, color="k", lw=0.8)
    for i, ax in enumerate(axes):
        ax.set_xlabel("step"); ax.grid(alpha=0.3); ax.legend()
        if i < 2:
            ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=MODES, default="learn")
    p.add_argument("--compare", action="store_true")
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--window", type=int, default=2000)
    p.add_argument("--reflex", type=float, default=2.0, help="innate reflex strength")
    p.add_argument("--brain", choices=["old", "matrix", "opacity", "grow", "patch", "imagine", "object", "whole", "habit", "backprop"], default="old")
    p.add_argument("--relief", action="store_true",
                   help="reward when a foe passes without hitting (default on for opacity)")
    p.add_argument("--no-relief", action="store_true")
    p.add_argument("--patch-mode", choices=["direct", "scene"], default="direct")
    p.add_argument("--shift", choices=["builtin", "learned", "transitions"], default="builtin",
                   help="imagine brain: how a move shifts the view")
    p.add_argument("--shared-error", action="store_true",
                   help="imagine/object brain: outcome links learn from one shared error")
    p.add_argument("--chain", type=float, default=0.0,
                   help="imagine/object/habit: chained value discount (0 = off)")
    p.add_argument("--chain-mode", choices=["global", "local"], default="global",
                   help="chained value bootstraps from the whole next scene or only nearby")
    p.add_argument("--delay", type=int, default=1,
                   help="imagine/object/habit: link outcomes to the map this many frames earlier")
    p.add_argument("--horizon", type=int, default=4, help="imagine/object/habit: frames imagined ahead")
    p.add_argument("--motion", action="store_true", help="imagine/object/habit: patches also see on/off pixels")
    p.add_argument("--body", action="store_true",
                   help="imagine/object/whole/habit: body senses (wall touch); the learned "
                        "view shift is kept per touch context")
    p.add_argument("--body-value", action="store_true",
                   help="with --body: body nodes also predict reward/pain (hurts, see FINDINGS 14)")
    p.add_argument("--place-bins", type=int, default=0,
                   help="with --body: add a place code with this many bins per axis")
    p.add_argument("--ctx-grow", action="store_true",
                   help="with --body: start with one context and split it on the sense bit "
                        "that keeps predicting the view shift better (PLAN step 1)")
    p.add_argument("--ctx-distract", type=int, default=0,
                   help="with --ctx-grow: add N irrelevant, slowly flipping random bits as candidates")
    p.add_argument("--ctx-split", type=float, default=6.0,
                   help="with --ctx-grow: split when the residual t-statistic exceeds this")
    p.add_argument("--grow-rule", choices=["novelty", "error"], default="novelty",
                   help="patch/object types: grow by novelty up to a cap, or live on the "
                        "reconstruction error they remove and pay --node-cost (PLAN step 2)")
    p.add_argument("--node-cost", type=float, default=0.01,
                   help="with --grow-rule error: cost per type per step (error units)")
    p.add_argument("--obj-cost", type=float, default=None,
                   help="with --grow-rule error: object-type cost (default: --node-cost)")
    p.add_argument("--pretrain", type=int, default=20000,
                   help="grow brain: steps of watching only (random moves, no links)")
    p.add_argument("--modes", nargs="+", choices=MODES, help="subset for --compare")
    p.add_argument("--gamma", type=float, default=0.95, help="reward discount")
    p.add_argument("--trace-decay", type=float, default=0.8,
                   help="eligibility trace decay (lambda); credit horizon ~1/(1-gamma*lambda)")
    p.add_argument("--task", choices=list(TASKS), default="dodge")
    p.add_argument("--out", default=None, help="default: results/ or results/<task>/")
    p.add_argument("--gif", action="store_true", help="save GIF of last 400 frames")
    args = p.parse_args()
    if args.out is None:
        args.out = "results" if args.task == "dodge" else os.path.join("results", args.task)
    os.makedirs(args.out, exist_ok=True)
    forage = TASKS[args.task]["food_frac"] > 0

    modes = (args.modes or MODES) if args.compare else [args.mode]
    agent_kw = dict(gamma=args.gamma, trace_decay=args.trace_decay)
    if args.brain in ("matrix", "opacity", "grow", "patch", "imagine", "object", "whole", "habit",
                      "backprop"):
        agent_kw = dict(brain=args.brain)
    if args.brain == "backprop":
        agent_kw["gamma"] = args.gamma
        agent_kw["body"] = args.body
    if args.brain in ("backprop", "grow", "patch", "imagine", "object", "whole", "habit"):
        agent_kw["pretrain"] = args.pretrain
    if args.brain == "patch":
        agent_kw["patch_mode"] = args.patch_mode
    if args.brain in ("imagine", "object", "whole", "habit"):
        agent_kw["shift"] = args.shift
        agent_kw["shared_error"] = args.shared_error
        agent_kw["chain"] = args.chain
        agent_kw["chain_mode"] = args.chain_mode
        agent_kw["delay"] = args.delay
        agent_kw["horizon"] = args.horizon
        agent_kw["motion"] = args.motion
        agent_kw["body"] = args.body
        if args.grow_rule == "error":
            agent_kw.update(grow_rule="error", node_cost=args.node_cost, max_types=512)
            if args.brain != "imagine":
                agent_kw.update(obj_cost=args.obj_cost, max_obj=512)
        if args.body:
            agent_kw["body_value"] = args.body_value
            agent_kw["place_bins"] = args.place_bins
            if args.ctx_grow:
                agent_kw.update(ctx_grow=True, ctx_distract=args.ctx_distract,
                                ctx_split=args.ctx_split)
    relief = (args.relief or args.brain == "opacity") and not args.no_relief
    curves = {}
    for m in modes:
        tag = m.replace("+", "_")
        gif = os.path.join(args.out, f"view_{tag}.gif") if args.gif else None
        curve, agent = run(m, args.steps, args.seed, args.window, args.reflex, gif,
                           task=args.task, agent_kw=agent_kw, relief=relief)
        curves[m] = curve
        with open(os.path.join(args.out, f"curve_{tag}.csv"), "w", newline="") as fh:
            csv.writer(fh).writerows([("step", "hit_rate", "food_rate"), *curve])
        if isinstance(agent, OpacityAgent) and agent.learn_on and HAVE_MPL:
            save_opacity_maps(agent, os.path.join(args.out, f"motor_{tag}.png"))
            print(f"  babbled {agent.n_babble / agent.n_steps:.0%} of steps, "
                  f"recall firings/step {agent.n_recall / agent.n_steps:.1f}")
        if isinstance(agent, HabitAgent):
            tot = agent.n_habit_moves + agent.n_imagined
            print(f"  habit keys with votes {agent.n_habits}, "
                  f"moves by habit {agent.n_habit_moves / max(tot, 1):.0%} (whole run)")
        if getattr(agent, "ctx_grow", False):
            print(agent.ctx_report())
        if isinstance(agent, ObjectAgent):
            print(f"  object types {agent.n_alive_obj()} (slots used {agent.n_obj})")
            for name, g in (("patch", agent.pgrow), ("object", getattr(agent, "ogrow", None))):
                if g is not None:
                    print(f"  {name} growth: born {g.born} died {g.died} full {g.full}  "
                          f"alive by 10k: {[h[1] for h in g.hist[9::10]]}")
        elif isinstance(agent, ImagineAgent) and agent.learn_on and HAVE_MPL:
            save_outcome_maps(agent, os.path.join(args.out, f"outcomes_{tag}.png"))
        if isinstance(agent, PatchAgent) and agent.learn_on:
            if HAVE_MPL:
                save_patch_types(agent, os.path.join(args.out, f"patch_types_{tag}.png"))
            print(f"  patch types {agent.n_alive_types()}, scene nodes {agent.n_scenes}")
        if isinstance(agent, BackpropAgent):
            print(f"  weights {agent.n_params()}, last TD loss {agent.last_loss:.4f}")
        if isinstance(agent, GrowingAgent):
            print(f"  pattern nodes grown: {agent.n}")
        if isinstance(agent, MatrixAgent) and HAVE_MPL:
            save_motor_maps(agent, os.path.join(args.out, f"motor_{tag}.png"))
        if hasattr(agent, "cortex") and agent.learn_on and HAVE_MPL:
            save_features(agent, os.path.join(args.out, f"features_{tag}.png"))
    plot(curves, os.path.join(args.out, "hit_rate.png"), forage)
    print("\nFinal (mean of last 5 windows):")
    for m, c in curves.items():
        r = np.mean([x[1] for x in c[-5:]])
        e = np.mean([x[2] for x in c[-5:]])
        extra = f"  food {e:.1%}  score {e - r:+.2f}" if forage else ""
        print(f"  {m:>12}: hit {r:.1%}{extra}")


if __name__ == "__main__":
    main()
