import pandas as pd

df = pd.read_csv('tracks_multi.csv')
print(f"Total detections: {len(df)}, Total unique tracks: {df['track_id'].nunique()}")

summary = []
for tid, group in df.groupby('track_id'):
    f_min = group['frame'].min()
    f_max = group['frame'].max()
    count = len(group)
    mean_w = group['w'].mean()
    mean_h = group['h'].mean()
    cx_min = group['cx'].min()
    cx_max = group['cx'].max()
    cy_min = group['cy'].min()
    cy_max = group['cy'].max()
    conf_mean = group['conf'].mean()
    summary.append({
        'tid': int(tid),
        'count': count,
        'f_min': f_min,
        'f_max': f_max,
        'w': mean_w,
        'h': mean_h,
        'dx': cx_max - cx_min,
        'dy': cy_max - cy_min,
        'cx': (cx_min + cx_max) / 2,
        'cy': (cy_min + cy_max) / 2,
        'conf': conf_mean
    })

sum_df = pd.DataFrame(summary).sort_values(by='count', ascending=False)
print(sum_df.to_string(index=False))
