"""Render a trained agent playing forage to MP4.

Left: the agent's own 32x32 B/W view. Right: top-down map of the arena
(camera = blue square with its catch radius; food = green ring, foe = red disk,
true size, fainter when far). A ball that just arrived stays on the map for a
few frames where it landed: filled X = it touched the camera (caught / hit),
thin outline = it passed by. The step that ends a ball removes it from the
view, so without this the flash would point at nothing. Bottom: action, running score.

  python results/video/forage_video.py agent.pkl out.mp4 [steps] [seed]
"""
import sys, os, pickle, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from world import BallWorld
from train import TASKS

ACT = ["stay", "left", "right", "up", "down"]
S, M = 384, 384          # view panel, map panel size (px)
H = S + 70


def load(p):
    ag = pickle.load(open(p, "rb"))
    for k, v in dict(motion=False, prev_frame=None, freeze_shift=False, topdown=False).items():
        if not hasattr(ag, k):
            setattr(ag, k, v)
    return ag


def font(sz):
    for f in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(f):
            return ImageFont.truetype(f, sz)
    return ImageFont.load_default()


def draw(world, frame, a, totals, flash, landed):
    img = Image.new("RGB", (S + M + 30, H), (24, 24, 28))
    d = ImageDraw.Draw(img)
    view = Image.fromarray((frame * 255).astype(np.uint8)).resize((S, S), Image.NEAREST)
    img.paste(view.convert("RGB"), (10, 10))
    if flash:
        col = (60, 220, 90) if flash[0] > 0 else (230, 60, 60)
        d.rectangle([10, 10, 10 + S - 1, 10 + S - 1], outline=col, width=6)
    # top-down map
    ox, oy, A = S + 20, 10, world.arena + 1.0
    d.rectangle([ox, oy, ox + M, oy + M], fill=(40, 40, 46))
    to = lambda x, y: (ox + (x + A) / (2 * A) * M, oy + (y + A) / (2 * A) * M)
    a0, a1 = to(-world.arena, -world.arena), to(world.arena, world.arena)
    d.rectangle([*a0, *a1], outline=(90, 90, 100))
    cx, cy = to(*world.cam)
    hr = world.hit_radius / (2 * A) * M
    d.ellipse([cx - hr, cy - hr, cx + hr, cy + hr], outline=(90, 140, 230), width=2)
    d.rectangle([cx - 5, cy - 5, cx + 5, cy + 5], fill=(90, 140, 230))
    R = world.ball_radius / (2 * A) * M               # true ball size on the map
    for pos, _, food in sorted(world.balls, key=lambda b: -b[0][2]):
        x, y = to(pos[0], pos[1])
        near = 1 - pos[2] / world.far
        r = R * (0.25 + 0.75 * near)
        c = (60, 220, 90) if food else (230, 60, 60)
        c = tuple(int(v * (0.25 + 0.75 * near ** 2)) for v in c)
        if food:
            d.ellipse([x - r, y - r, x + r, y + r], outline=c, width=max(2, int(r / 3)))
        else:
            d.ellipse([x - r, y - r, x + r, y + r], fill=c)
    for (px, py), food, touch, left in landed:
        x, y = to(px, py)
        c = (60, 220, 90) if food else (230, 60, 60)
        d.ellipse([x - R, y - R, x + R, y + R], outline=c, width=3 if touch else 1)
        if touch:
            d.line([x - R * .7, y - R * .7, x + R * .7, y + R * .7], fill=c, width=3)
            d.line([x - R * .7, y + R * .7, x + R * .7, y - R * .7], fill=c, width=3)
    f, fs = font(18), font(14)
    d.text((10, S + 18), "agent's view (32x32)", fill=(160, 160, 170), font=fs)
    d.text((ox, S + 18), "top-down map (not seen by agent)", fill=(160, 160, 170), font=fs)
    eat, food, hit, foes = totals
    d.text((10, S + 40), f"action: {ACT[a]:<5}   food caught {eat}/{food}   "
           f"hit by foes {hit}/{foes}   score {eat - hit:+d}", fill=(230, 230, 235), font=f)
    if flash:
        d.text((ox + M - 110, oy + 8), "+1 food" if flash[0] > 0 else "-1 foe",
               fill=(60, 220, 90) if flash[0] > 0 else (230, 60, 60), font=font(22))
    return img


def main():
    pkl, out = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 1200
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 123
    agent = load(pkl)
    world = BallWorld(seed=seed, **TASKS["forage"])
    frame, reward = world.reset(), 0.0
    totals, flash, landed = [0, 0, 0, 0], None, []
    body = getattr(agent, "body_on", False)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                           "-pix_fmt", "rgb24", "-s", f"{S + M + 30}x{H}", "-r", "15",
                           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                           "-crf", "20", out], stdin=subprocess.PIPE)
    for t in range(steps):
        a = agent.act(frame, reward, world.body()) if body else agent.act(frame, reward)
        before = list(world.balls)
        frame, reward, info = world.step(a)
        landed = [[p, f, tch, n - 1] for p, f, tch, n in landed if n > 1]
        for pos, _, food in before:
            if id(pos) not in {id(b[0]) for b in world.balls} and pos[2] <= 0:
                tch = np.linalg.norm(pos[:2] - world.cam) < world.hit_radius
                landed.append([pos[:2].copy(), food, tch, 10])
        totals[0] += info["eaten"]; totals[1] += info["food_arrived"]
        totals[2] += info["hits"]; totals[3] += info["arrived"]
        if info["eaten"] or info["hits"]:
            flash = [info["eaten"] - info["hits"] or 1, 6]
        ff.stdin.write(np.asarray(draw(world, frame, a, totals, flash, landed)).tobytes())
        if flash:
            flash[1] -= 1
            flash = flash if flash[1] > 0 else None
    ff.stdin.close(); ff.wait()
    eat, food, hit, foes = totals
    print(f"food {eat}/{food}  hits {hit}/{foes}  score/ball "
          f"{eat / max(food, 1) - hit / max(foes, 1):+.2f}")


if __name__ == "__main__":
    main()
