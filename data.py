import numpy as np, pandas as pd
from terrain import generate_terrain, extract_features

df = pd.concat([extract_features(generate_terrain(s)) for s in range(30)],
               ignore_index=True)

bad  = (df.slope>20)|(df.roughness>0.12)|(df.max_step>0.25)
risk = (df.slope>10)|(df.roughness>0.05)|(df.max_step>0.10)
df["label"] = np.select([bad, risk], [2, 1], default=0)
df.to_csv("terrain.csv", index=False)
print(df.label.value_counts())