import numpy as np
import torch
from PIL import Image


from Data_Processing import (
    DATA_ROOT,
    SCENES,
    T_OBS,
    T_PRED,
    load_trajectories_from_db,
    extract_sequences,
    normalizers,
visualize_on_scene
)

# choose gpu if available, otherwise fallback to cpu
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

''' this function prepares the full dataset by loading
trajectories from all scenes and concatenating them'''
def prepare_dataset(split="train"):

    obs_all = []
    fut_all = []

    for scene in SCENES:

        print(f"Loading {scene} ({split})")

        # load data for a single scene
        obs, fut = prepare_dataset_scene(scene, split)

        obs_all.append(obs)
        fut_all.append(fut)
    # concatenate trajectories from all scenes
    obs_all = torch.cat(obs_all, dim=0)
    fut_all = torch.cat(fut_all, dim=0)

    print("Total sequences:", obs_all.shape[0])

    return obs_all, fut_all

'''this function loads trajectories for a specific scene
and converts them into observed and future sequences'''
def prepare_dataset_scene(scene, split="train"):

    df = load_trajectories_from_db(DATA_ROOT / scene / f"pos_data_{split}.db")

    seqs = extract_sequences(df, obs_len=T_OBS, pred_len=T_PRED)

    norm = normalizers[scene]

    obs = []
    fut = []

    for s in seqs:
        obs.append(norm.normalize(s["obs"]))
        fut.append(norm.normalize(s["fut"]))

    obs = torch.tensor(np.array(obs), dtype=torch.float32)
    fut = torch.tensor(np.array(fut), dtype=torch.float32)

    return obs, fut

'''load a scene image used for visualization
usually we just take the first frame in visual_data'''
def load_scene_image(scene_dir):
    visual_dir = scene_dir / "visual_data"
    frames = sorted(list(visual_dir.glob("*.jpg")) + list(visual_dir.glob("*.png")))
    if not frames:
        raise RuntimeError("No scene image found")
    return Image.open(frames[0]).convert("RGB")
