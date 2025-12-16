import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent

FILES = [
    "shock_windows_mitbih.csv",
    "shock_windows_incart.csv",
    "shock_windows_fantasia.csv",
    "shock_windows_nsrdb.csv",
    "shock_windows_vfdb.csv",
    "shock_windows_cudb.csv",
]

df_list = []
for f in FILES:
    p = ROOT/f
    if p.exists():
        df = pd.read_csv(p)
        df_list.append(df)

df = pd.concat(df_list, ignore_index=True)

features = ["energy","vf_ratio","vt_ratio","low_ratio","hf_ratio"]

for feat in features:
    plt.figure(figsize=(10,5))
    sns.kdeplot(data=df, x=feat, hue="shock", fill=True)
    plt.title(f"Distribución {feat}")
    plt.show()