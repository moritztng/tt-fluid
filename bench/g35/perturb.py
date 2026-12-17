"""Write start_d0.npz (the state as read) and start_d{1,2,3}.npz (U x (1 +- U(1e-7, 2e-7)), seed d) for --state-in."""
import sys
import numpy as np
src, out = sys.argv[1], sys.argv[2]
z = np.load(src, allow_pickle=True)
keys = [k for k in z.files if k != "hist"]
ukeys = [k for k in keys if k == "U" or k.startswith(("U_", "U.", "U/"))]
print("state keys:", " ".join(f"{k}{z[k].shape}:{z[k].dtype}" for k in keys))
print("perturbed:", ukeys)
assert ukeys, "no U field in the state"
base = {k: z[k] for k in keys}
np.savez(out + "_d0.npz", **base)
for d in (1, 2, 3):
    rng = np.random.default_rng(d)
    s = dict(base)
    for k in ukeys:
        a = base[k]
        f = 1 + rng.choice([-1.0, 1.0], a.shape) * rng.uniform(1e-7, 2e-7, a.shape)
        s[k] = (a.astype(np.float64) * f).astype(a.dtype)
        print(f"d{d} {k}: changed {np.count_nonzero(s[k] != a)} of {a.size}")
    np.savez(out + f"_d{d}.npz", **s)
