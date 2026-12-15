"""Stream J: save a resumable checkpoint again compressed, the same arrays in less room (a resumed session reads
either). Checked array for array before the compressed file takes the other's place.
From the repository root:    uv run python experiments/stream-j/park.py CHECKPOINT"""
import hashlib, os, sys, zipfile
import numpy as np

if __name__ == "__main__":
    path = sys.argv[1]
    with zipfile.ZipFile(path) as z:
        if all(i.compress_type != zipfile.ZIP_STORED for i in z.infolist()):
            print(f"{path} is already compressed")
            sys.exit(0)
    before = os.path.getsize(path)
    tmp = path + ".parking.npz"
    with np.load(path) as data:
        np.savez_compressed(tmp, **{k: data[k] for k in data.files})
        with np.load(tmp) as again:
            assert set(again.files) == set(data.files) and all(np.array_equal(data[k], again[k]) for k in data.files)
    os.replace(tmp, path)
    print(f"parked {path}: {before / 1e9:.2f} GB to {os.path.getsize(path) / 1e9:.2f} GB, every array equal, sha256 {hashlib.sha256(open(path, 'rb').read()).hexdigest()}")
