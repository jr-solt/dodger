"""Top-down recall: can the object brain imagine from a cue alone?

Trains (or loads) an object brain on forage, then tests its top-down feedback
synapses (object -> patch types -> pixels):
  1. recall      : light one object node alone; does the image match what that
                   object really looks like (its average view), and not others?
  2. value cue   : "imagine something good / bad" lights the most / least valued
                   objects; are they food (rings) / foes (disks)?
  3. completion  : hide the right half of a lone ball; do the objects lit by the
                   visible half fill in the hidden half, ring vs disk included?

With `whole` (WholeObjectAgent), the same tests run on the whole-object nodes:
recall and completion go through their pixel-frame feedback, centred on the object.

    python results/recall/recall_demo.py [seed] [steps] [object|whole] [agent.pkl]
"""
import json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from world import BallWorld

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 100000
brain = sys.argv[3] if len(sys.argv) > 3 else "object"
whole = brain == "whole"
here = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) > 4:
    agent = pickle.load(open(sys.argv[4], "rb"))
else:
    from train import run
    _, agent = run("learn", steps, seed, 10000, 2.0, task="forage",
                   agent_kw=dict(brain=brain, shift="learned", shared_error=True,
                                 chain=0.9, delay=3))
agent.learn_on = False
rng = np.random.default_rng(100 + seed)
w = BallWorld(seed=100 + seed, food_frac=0.5)
g, h, n = agent.n_pos, agent.obj_win // 2, agent.n_obj
S = 4 * h + agent.patch                 # pixel size of an object's window
if whole:                               # whole nodes: pixel frame centred on the object
    n, S = agent.n_whole, agent.pix_win


def ball(x, y, z, food):
    w.balls = [[np.array([x, y, z]), np.zeros(3), food]]
    return w.render()


def crop(img, r, c):
    P = np.pad(img, 2 * h)
    return P[2 * r:2 * r + S, 2 * c:2 * c + S]


def lit_nodes(img):
    """Nodes lit by a view, with the crop each one sees in its own frame."""
    agent.feature_map(img)
    if not whole:
        return [(o, crop(img, p // g, p % g)) for o, p in zip(agent.lit_obj, agent.lit_obj_pos)]
    ys, xs = np.nonzero(img)
    if agent.lit_whole.size != 1 or ys.size == 0:
        return []
    return [(agent.lit_whole[0], agent._pix_crop(img, int(round(ys.mean())), int(round(xs.mean()))))]


def recall(o):
    if whole:
        return agent._pix_crop(agent.recall_pixels(o), 16, 16)
    return crop(agent.recall(o), c0, c0)


# --- 1. what each object really looks like (single balls), food/foe purity ---
sums, cnt, kind = np.zeros((n, S, S)), np.zeros(n), np.zeros((n, 2))
for _ in range(4000):
    z = rng.uniform(1.5, 14)
    x, y = rng.uniform(-0.6, 0.6, 2) * z * 0.6
    food = bool(rng.random() < 0.5)
    img = ball(x, y, z, food)
    for o, cr in lit_nodes(img):
        sums[o] += cr
        cnt[o] += 1
        kind[o, int(food)] += 1
seen_n = agent.whole_seen[:n] if whole else agent.td_seen[:n]
ok = np.flatnonzero((cnt >= (10 if whole else 30)) & (seen_n >= 20))
avg = sums[ok] / cnt[ok, None, None]
c0 = g // 2
rec = np.array([recall(o) for o in ok])


def corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


C = np.array([[corr(rec[i], avg[j]) for j in range(len(ok))] for i in range(len(ok))])
own = float(np.mean(np.diag(C)))
other = float((C.sum() - np.trace(C)) / (C.size - len(ok)))
rank1 = float(np.mean(C.argmax(1) == np.arange(len(ok))))
food_frac = kind[:, 1] / np.maximum(kind.sum(1), 1)

# --- 2. value cue ---------------------------------------------------------
cue = agent.cue_value_whole if whole else agent.cue_value
good, bad = cue(+1, top=5), cue(-1, top=5)
good_food = float(np.mean([food_frac[o] for o, _ in good]))
bad_food = float(np.mean([food_frac[o] for o, _ in bad]))

# --- 3. pattern completion of a half-hidden ball ---------------------------
res_c, cls, rec_px, fp_px, ex = [], {True: [], False: []}, [], [], []
half = 16
mask = np.ones((32, 32), bool); mask[:, half:] = False
while len(res_c) < 300:
    z = rng.uniform(2.0, 6.0)
    px = rng.uniform(13, 19)                       # straddles the cut
    py = rng.uniform(8, 24)
    x, y = (px / 16 - 1) * z * 0.6, (py / 16 - 1) * z * 0.6
    food = bool(rng.random() < 0.5)
    true, other_kind = ball(x, y, z, food), ball(x, y, z, not food)
    if true[:, half:].sum() < 3 or true[:, :half].sum() < 3:
        continue
    seen = true * mask
    done = agent.complete(seen, mask=mask)
    hid, hid_o, got = true[:, half:], other_kind[:, half:], done[:, half:]
    res_c.append(corr(got, hid))
    cls[food].append(corr(got, hid) > corr(got, hid_o))   # closer to its own kind?
    on = got > 0.3
    rec_px.append(on[hid > 0].mean())
    fp_px.append(on[hid == 0].mean())
    if len(ex) < 6:
        ex.append((true, seen, done, food))

out = dict(seed=seed, brain=brain, nodes=int(n), tested=int(len(ok)),
           recall_corr_own=round(own, 3), recall_corr_other=round(other, 3),
           recall_rank1=round(rank1, 3), chance_rank1=round(1 / len(ok), 3),
           good_cue=[(o, round(v, 3), round(float(food_frac[o]), 2)) for o, v in good],
           bad_cue=[(o, round(v, 3), round(float(food_frac[o]), 2)) for o, v in bad],
           good_cue_food=round(good_food, 2), bad_cue_food=round(bad_food, 2),
           completion_corr=round(float(np.mean(res_c)), 3),
           completion_kind_acc_food=round(float(np.mean(cls[True])), 3),
           completion_kind_acc_foe=round(float(np.mean(cls[False])), 3),
           completion_hidden_px_recovered=round(float(np.mean(rec_px)), 3),
           completion_false_px=round(float(np.mean(fp_px)), 3))
print(json.dumps(out, indent=1))
tag = "" if brain == "object" else f"_{brain}"
json.dump(out, open(os.path.join(here, f"recall{tag}_s{seed}.json"), "w"), indent=1)

# --- figure ---------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(4, 6, figsize=(12, 8.4))
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])
show = dict(cmap="gray", vmin=0, vmax=1)
for i, (o, v) in enumerate(good[:3]):
    ax[0, i].imshow(recall(o), **show)
    ax[0, i].set_title(f"cue good: obj {o}\nvalue {v:+.2f}, food {food_frac[o]:.0%}", fontsize=8)
for i, (o, v) in enumerate(bad[:3]):
    ax[0, 3 + i].imshow(recall(o), **show)
    ax[0, 3 + i].set_title(f"cue bad: obj {o}\nvalue {v:+.2f}, food {food_frac[o]:.0%}", fontsize=8)
mass = avg.reshape(len(ok), -1).sum(1)               # a spread of sizes
pick = ok[np.argsort(-mass)][(np.array([0.1, 0.3, 0.5]) * len(ok)).astype(int)]
for i, o in enumerate(pick):
    j = int(np.flatnonzero(ok == o)[0])
    ax[1, 2 * i].imshow(avg[j], **show); ax[1, 2 * i].set_title(f"obj {o}: seen (avg)", fontsize=8)
    ax[1, 2 * i + 1].imshow(rec[j], **show); ax[1, 2 * i + 1].set_title(f"obj {o}: recalled", fontsize=8)
for i, (true, seen, done, food) in enumerate(ex):
    r, c = 2 + i // 3, (i % 3) * 2
    ax[r, c].imshow(seen, **show); ax[r, c].axvline(15.5, color="r", lw=0.8)
    ax[r, c].set_title(f"{'food' if food else 'foe'}: right half hidden", fontsize=8)
    ax[r, c + 1].imshow(done, **show); ax[r, c + 1].axvline(15.5, color="r", lw=0.8)
    ax[r, c + 1].set_title("completed top-down", fontsize=8)
fig.suptitle("Top-down recall, " + ("whole-object nodes (whole -> pixels, centred on the object)"
              if whole else "part nodes (object -> patch types -> pixels)") + ", forage")
fig.tight_layout()
fig.savefig(os.path.join(here, f"recall{tag}_s{seed}.png"), dpi=110)
