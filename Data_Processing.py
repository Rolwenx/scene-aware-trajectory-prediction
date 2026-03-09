import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms



DATA_ROOT = Path("data_trajpred")


# scenes used in dataset
SCENES   = ["eth", "hotel", "university", "zara_01", "zara_02"]
T_OBS  = 8
T_PRED = 12

# to define the total length of the sequence (observed + predicted)
# so 8 steps observed and 12 steps to predict
T_SEQ_LEN  = T_OBS + T_PRED

# we need to invert the homography for these scenes to get world → image instead of image → world
INVERT_H = {"eth", "hotel", "university", "zara_01", "zara_02"}

print(f"DATA_ROOT : {DATA_ROOT.resolve()}")
print(f"Protocole : {T_OBS} obs → {T_PRED} pred (total {T_SEQ_LEN})")

''' this function has been made in order to us to understand the structure of the database : 
the columns, the number of rows, the number of pedestrians, etc '''
def explore_db(db_path: Path):
    conn   = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [r[0] for r in cursor.fetchall()]
    print(f"\n{'═'*55}")
    print(f"Fichier : {db_path.name}")
    print(f"Tables  : {tables}")
    print(f"{'═'*55}")


    # for each table in the database,
    # we get the name of the columns and the number of rows, and we print them
    for table in tables:
        cursor.execute(f"PRAGMA table_info({table})")
        cols = cursor.fetchall()
        print(f"\n  Table '{table}'")
        print(f"  Colonnes : {[c[1] for c in cols]}")

        cursor.execute(f"SELECT COUNT(*) FROM {table}")
        n = cursor.fetchone()[0]
        print(f"  Lignes   : {n:,}")

        df = pd.read_sql_query(f"SELECT * FROM {table} LIMIT 8", conn)

    conn.close()

''' this function is used to load the trajectories from the database and 
to put them in a pandas dataframe with the columns : frame_num, ped_id, x, y'''

def load_trajectories_from_db(db_path: Path) -> pd.DataFrame:

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")

    # we use the row[0] because the name of the table is in the first column of the result,
    # and we take the first table because there should be only one table in the database
    tables = [row[0] for row in cursor.fetchall()]
    table  = tables[0]

    df = pd.read_sql_query(f"SELECT * FROM {table}", conn)
    conn.close()

    df.columns = [c.lower().strip() for c in df.columns]


    # We try to rename the columns to a standard format : frame_num, ped_id, x, y
    rename_map = {}
    for col in df.columns:
        if col in ("frameid", "frame", "time", "timestamp", "t"):
            rename_map[col] = "frame_num"
        elif col in ("pedid", "agent_id", "agentid", "id", "ped"):
            rename_map[col] = "ped_id"
        elif col in ("pos_x", "posx", "world_x", "worldx", "cx"):
            rename_map[col] = "x"
        elif col in ("pos_y", "posy", "world_y", "worldy", "cy"):
            rename_map[col] = "y"
    df.rename(columns=rename_map, inplace=True)

    required = {"frame_num", "ped_id", "x", "y"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns {missing} in {db_path}. Actual: {list(df.columns)}")

    df = df[["frame_num", "ped_id", "x", "y"]].copy()
    df["frame_num"] = df["frame_num"].astype(int)
    df["ped_id"]   = df["ped_id"].astype(int)
    df["x"]        = df["x"].astype(float)
    df["y"]        = df["y"].astype(float)

    return df.sort_values(["ped_id", "frame_num"]).reset_index(drop=True)

''' this class is used to normalize the coordinates fo the trajectories 
by centering them on the mean'''
class CoordNormalizer:

    def __init__(self):
        self.mean = None
        self.std  = None

    def fit(self, df: pd.DataFrame):
        self.mean = np.array([df["x"].mean(), df["y"].mean()], dtype=np.float32)
        self.std  = np.array([df["x"].std(),  df["y"].std()],  dtype=np.float32)
        self.std  = np.where(self.std < 1e-6, 1.0, self.std)
        print(f"  Normalizer fitted  mean={self.mean}  std={self.std}")
        return self

    def normalize(self, coords: np.ndarray) -> np.ndarray:
        return (coords - self.mean) / self.std

    def denormalize(self, coords: np.ndarray) -> np.ndarray:
        return coords * self.std + self.mean

''' this function is used to extract all the sequences of trajectories for each 
pedestrian who has been observed for at least obs_len frames 
and has a future of at least pred_len frames'''

def extract_sequences(df: pd.DataFrame, obs_len=T_OBS, pred_len=T_PRED, step=1):
    seq_len = obs_len + pred_len
    sequences = []

    for ped_id, grp in df.groupby("ped_id"):
        grp = grp.sort_values("frame_num")
        frames = grp["frame_num"].values
        coords = grp[["x", "y"]].values.astype(np.float32)

        if len(frames) < seq_len:
            continue

        diffs  = np.diff(frames)
        stride = int(np.median(diffs[diffs > 0])) if len(diffs) > 0 else 1
        stride = max(stride, 1)

        gap_pos  = np.where(diffs > stride * 1.5)[0] + 1
        segments = np.split(np.arange(len(frames)), gap_pos)

        for seg in segments:
            if len(seg) < seq_len:
                continue
            for start in range(0, len(seg) - seq_len + 1, step):
                idx = seg[start : start + seq_len]
                sequences.append({
                    "ped_id" : int(ped_id),
                    "obs"    : coords[idx[:obs_len]],
                    "fut"    : coords[idx[obs_len:]],
                    "frames" : frames[idx],
                })

    return sequences

''' this function is used to visualize the trajectories on the scene 
by projecting the world coordinates to image coordinates using the homography matrix, 
and then plotting them on the corresponding frame of the scene'''

def visualize_on_scene(scene: str, sequences: list, n: int = 6, seed: int = 42):

    # we choose randomly the sequences to plot
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(sequences), size=min(n, len(sequences)), replace=False)

    # here we load the homography matrix for the scene
    H = load_homography(scene)
    visual_dir  = DATA_ROOT / scene / "visual_data"
    frames_paths = sorted(visual_dir.glob("*.jpg")) + sorted(visual_dir.glob("*.png"))

    for idx in indices:
        seq = sequences[idx]
        obs = seq["obs"]
        fut = seq["fut"]
        frame_num = seq["frames"][0]

        frame_idx   = min(int(frame_num / 10), len(frames_paths) - 1)
        scene_image = np.array(Image.open(frames_paths[frame_idx]).convert("RGB"))
        img_h, img_w = scene_image.shape[:2]

        if H is None:
            continue

        obs_px = world_to_image(obs, H)
        fut_px = world_to_image(fut, H)

        def in_bounds(pts):
            mask = (
                (pts[:, 0] >= 0) & (pts[:, 0] <= img_w) &
                (pts[:, 1] >= 0) & (pts[:, 1] <= img_h)
            )
            return mask.sum() >= len(pts) // 2

        if not in_bounds(obs_px) or not in_bounds(fut_px):
            continue

        fig, ax = plt.subplots(figsize=(10, 8), facecolor="#111")
        ax.imshow(scene_image)
        ax.set_title(f"{scene.upper()} — Frame {frame_num}",
                     color="white", fontsize=11)
        ax.axis("off")

        # observed
        ax.plot(obs_px[:, 0], obs_px[:, 1], "o-", color="#4FC3F7", lw=2, ms=5, alpha=0.9)
        ax.scatter(obs_px[0, 0], obs_px[0, 1], s=60, color="#4FC3F7", zorder=5, edgecolors="white", linewidths=0.8)

        # future
        ax.plot(fut_px[:, 0], fut_px[:, 1], "s-", color="#66BB6A", lw=2, ms=5, alpha=0.9, zorder=5)
        ax.scatter(fut_px[-1, 0], fut_px[-1, 1], s=80, color="#66BB6A", marker="*", zorder=5, edgecolors="white", linewidths=0.8)

        ax.annotate("", xy=(fut_px[0, 0],      fut_px[0, 1]), xytext=(obs_px[-1, 0], obs_px[-1, 1]), arrowprops=dict(arrowstyle="->", color="white", lw=1.5))

        # for the sequences that have a prediction, we plot it as well
        if "pred" in seq:
            pred_px = world_to_image(seq["pred"], H)
            ax.plot(pred_px[:, 0], pred_px[:, 1], "^--", color="#FF6B6B", lw=2, ms=5, alpha=0.85)
            ax.scatter(pred_px[-1, 0], pred_px[-1, 1], s=80, color="#FF6B6B", marker="*", zorder=5,  edgecolors="white", linewidths=0.8)

        legend_items = [
            mpatches.Patch(color="#4FC3F7", label=f"Observé  ({T_OBS} pas)"),
            mpatches.Patch(color="#66BB6A", label=f"Vrai futur ({T_PRED} pas)"),
        ]
        if "pred" in seq:
            legend_items.append(mpatches.Patch(color="#FF6B6B", label="Prédiction LSTM"))

        ax.legend(handles=legend_items, fontsize=9, facecolor="#1a1a2e", edgecolor="#555")

        fig.patch.set_facecolor("#111")
        plt.tight_layout()
        plt.savefig(f"viz_{scene}_frame{frame_num}.png", dpi=130,bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.show()

# just to open the homography matrix
def load_homography(scene: str) -> np.ndarray | None:

    # we search for the homography matrix in each folder.
    # We rename the file "H.txt" in order to be easier to find them
    file_homography = [
        DATA_ROOT / scene / "H.txt",
        DATA_ROOT / scene / f"{scene}.txt",
        Path(f"{scene}.txt"),
        Path("homographies") / f"{scene}.txt",
    ]

    for path in file_homography:
        if path.exists():
            H = np.loadtxt(path)
            # since the homography provided is image → world,
            # we need to invert it to get world → image for the visualization
            H = np.linalg.inv(H)
            return H
    return None

''' this function is used to project the world coordinated to image 
coordinates using the homography'''

def world_to_image(xy: np.ndarray, H: np.ndarray) -> np.ndarray:
    xy   = np.asarray(xy, dtype=np.float64)
    ones = np.ones((xy.shape[0], 1))
    xy_h = np.hstack([xy, ones])
    proj = (H @ xy_h.T).T
    uv   = proj[:, :2] / proj[:, 2:3]
    return uv


# to have a look at the structure of the databse
first_scene = SCENES[0]
print("\nFichier affiché : ", first_scene)
db_path = DATA_ROOT / first_scene / "pos_data.db"
explore_db(db_path)

df_test = load_trajectories_from_db(DATA_ROOT / "eth" / "pos_data.db")
print(f"Loaded {len(df_test):,} rows  |  {df_test['ped_id'].nunique()} pedestrians")
print(f"Frame range: {df_test['frame_num'].min()} → {df_test['frame_num'].max()}")


# Fit normalizer sur chaque scène
normalizers = {}
for scene in SCENES:
    df_sc = load_trajectories_from_db(DATA_ROOT / scene / "pos_data_train.db")
    normalizers[scene] = CoordNormalizer().fit(df_sc)


# just to check if the sequences are well extracted,
# we extract the sequences from the training set of the first scene
# and we visualize them on the scene
df_train = load_trajectories_from_db(DATA_ROOT / "eth" / "pos_data_train.db")
sequences = extract_sequences(df_train)



