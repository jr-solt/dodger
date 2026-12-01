"""Score (mean of 2k-step windows, 60-100k) and node counts for every log here."""
import glob, os, re

here = os.path.dirname(os.path.abspath(__file__))
for f in sorted(glob.glob(os.path.join(here, "train_*.log"))):
    txt = open(f).read()
    rows = [(int(a), float(b), float(c)) for a, b, c in re.findall(
        r"step\s+(\d+)\s+hit rate\s+([\d.]+)%.*?food caught\s+([\d.]+)%", txt)]
    last = [r for r in rows if r[0] > 60000]
    if not last:
        continue
    h = sum(r[1] for r in last) / len(last)
    e = sum(r[2] for r in last) / len(last)
    alive = re.findall(r"(patch|object): alive (\d+) slots \d+ born (\d+) died (\d+)", txt)
    nodes = "  ".join(f"{k} {a} (born {b}, died {d})" for k, a, b, d in alive) or \
        " ".join(re.findall(r"(?:object|patch) types \d+", txt))
    print(f"{os.path.basename(f):24s} hit {h:4.1f}%  food {e:4.1f}%  score {(e - h) / 100:+.2f}  {nodes}")
