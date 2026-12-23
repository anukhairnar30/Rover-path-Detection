import numpy as np, pandas as pd

def generate_terrain(seed=0, size=256):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size]
    h = np.zeros((size, size))              # flat ground

    for _ in range(6):                      # hills
        cx, cy = rng.uniform(0, size, 2)
        s = rng.uniform(20, 50)
        h += rng.uniform(-2, 3) * np.exp(-((x-cx)**2 + (y-cy)**2) / (2*s*s))

    for _ in range(14):                     # craters
        cx, cy = rng.uniform(0, size, 2)
        r = rng.uniform(5, 18)
        d = np.hypot(x-cx, y-cy) / r
        depth = r * 0.25 * rng.uniform(0.15, 0.4)
        h += np.where(d < 1, -depth*(1-d*d), 0)

    for _ in range(220):                    # rocks
        cx, cy = rng.integers(0, size, 2)
        r = rng.uniform(1, 3)
        h += rng.uniform(0.05, 0.4) * np.exp(-((x-cx)**2 + (y-cy)**2) / (r*r))
    return h
def extract_features(h):
    yy, xx = np.mgrid[0:8, 0:8]
    A = np.c_[xx.ravel()*0.25, yy.ravel()*0.25, np.ones(64)]
    rows = []
    for i in range(0, h.shape[0], 8):
        for j in range(0, h.shape[1], 8):
            p = h[i:i+8, j:j+8]
            c = np.linalg.lstsq(A, p.ravel(), rcond=None)[0]   # fit a flat plane
            rows.append({
                "slope": np.degrees(np.arctan(np.hypot(c[0], c[1]))),
                "roughness": np.std(p.ravel() - A @ c),
                "max_step": max(np.abs(np.diff(p, axis=0)).max(),
                                np.abs(np.diff(p, axis=1)).max()),
                "relief": np.ptp(p)
            })
    return pd.DataFrame(rows)