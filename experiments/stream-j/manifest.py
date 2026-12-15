"""Stream J: the checkpoint table of MANIFEST.md, from what the training logs recorded as each file was kept: every
milestone's weights and each run's resumable latest.npz, with size on disk now and the hash logged when written.
From the repository root:    uv run python experiments/stream-j/manifest.py"""
import glob, os, re

PATH, BEGIN, END = "experiments/stream-j/MANIFEST.md", "<!-- checkpoints -->", "<!-- end checkpoints -->"

if __name__ == "__main__":
    rows = []
    for log in sorted(glob.glob("experiments/stream-j/logs/train-*.log")):
        arm = re.search(r"train-(.+)\.log", log).group(1)
        parked = None
        for line in open(log):
            if m := re.match(r"kept (\S+): ([\d,]+) games, ([\d,]+) moves, ([\d,]+) of ([\d,]+) weights not zero, sha256 (\w+)", line):
                rows.append((arm, m.group(2), m.group(3), m.group(1), "weights", m.group(4), m.group(6)))
            if m := re.match(r"parked (\S+): .* sha256 (\w+)", line):
                parked = (m.group(1), m.group(2))
            if m := re.match(r"== .* (\S+) at (\d+) games", line):
                at = f"{int(m.group(2)):,}"
        if parked:
            rows.append((arm, at, "", parked[0], "weights and coherence sums, resumable", "", parked[1]))
    table = ["| Arm | Games | Transitions | File | Holds | Weights not zero | Size | sha256 when written |", "|---|---:|---:|---|---|---:|---:|---|"]
    for arm, games, moves, path, holds, nonzero, sha in rows:
        size = f"{os.path.getsize(path) / 1e9:.2f} GB" if os.path.exists(path) else "missing"
        table.append(f"| {arm.upper()} | {games} | {moves} | `{path}` | {holds} | {nonzero} | {size} | `{sha}` |")
    text = open(PATH).read()
    block = BEGIN + "\n" + "\n".join(table) + "\n" + END
    text = text.replace("CHECKPOINT_TABLE", block) if "CHECKPOINT_TABLE" in text else text[: text.index(BEGIN)] + block + text[text.index(END) + len(END):]
    open(PATH, "w").write(text)
    print("\n".join(table))
