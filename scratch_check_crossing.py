import glob
import pandas as pd
import numpy as np

# Load several flights and check crossings
files = sorted(glob.glob("Synthetic-UAV-Flight-Trajectories/*.csv"))[:20]

for f in files[:5]:
    df = pd.read_csv(f)
    print("="*60)
    print(f, "length:", len(df))
    # find points where distance between flight[i] and flight[j] is minimal with |i-j| > 20
    xy = df[['tx', 'ty']].to_numpy()
    min_d = 999.0
    best_pair = None
    for i in range(len(xy)):
        for j in range(i + 25, len(xy)):
            d = np.linalg.norm(xy[i] - xy[j])
            if d < min_d:
                min_d = d
                best_pair = (i, j)
    if best_pair:
        i, j = best_pair
        print(f"Closest self-crossing at indices i={i}, j={j}, dist={min_d:.3f}m")
        h_i = (xy[i+1]-xy[i])/np.linalg.norm(xy[i+1]-xy[i])
        h_j = (xy[j+1]-xy[j])/np.linalg.norm(xy[j+1]-xy[j])
        print(f"Point i={i}: pos={xy[i]}, heading={h_i}")
        print(f"Point j={j}: pos={xy[j]}, heading={h_j}")
