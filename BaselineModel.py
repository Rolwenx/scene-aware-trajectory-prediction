import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image


from Data_Processing import (
    load_trajectories_from_db,
    extract_sequences,
    CoordNormalizer,
    DATA_ROOT,
    SCENES,
    T_OBS,
    T_PRED,
    T_SEQ_LEN,
    load_homography,
    world_to_image,

)

''' we calculate the average velocity over the observed part and extrapolate 
linearly in order to predict the future trajerctory'''
def baseline_constant_velocity(obs: np.ndarray, pred_len: int = T_PRED) -> np.ndarray:

    # we take the average velocity over the observed part
    velocities = np.diff(obs, axis=0)
    velocity = velocities.mean(axis=0)

    # we extrapolate linearly from the last observed position
    last_pos = obs[-1]
    pred = np.zeros((pred_len, 2))

    for t in range(pred_len):
        pred[t] = last_pos + velocity * (t + 1)

    return pred

def compute_ade(pred: np.ndarray, gt: np.ndarray) -> float:
    # calculate the distance at each time step between the predicted and ground truth points
    errors = np.linalg.norm(pred - gt, axis=1)

    return float(errors.mean())

def compute_fde(pred: np.ndarray, gt: np.ndarray) -> float:
    # calculate the distance at the final time step between the predicted and ground truth points
    return float(np.linalg.norm(pred[-1] - gt[-1]))

''' function : we generate the predictions for 
all sequences and compute the average ADE and FDE across the dataset'''
def evaluate_baseline(sequences: list) -> dict:

    ades = []
    fdes = []
    predictions = []

    for seq in sequences:
        obs = seq["obs"]
        gt  = seq["fut"]

        pred = baseline_constant_velocity(obs)

        ades.append(compute_ade(pred, gt))
        fdes.append(compute_fde(pred, gt))
        predictions.append({
            "obs": obs,
            "gt": gt,
            "pred": pred,
        })

    return {
        "ADE": float(np.mean(ades)),
        "FDE": float(np.mean(fdes)),
        "predictions" : predictions,
    }

def visualize_predictions(results: dict, scene: str, seed: int = 42):
    # we choose randomly one of the predictions to visualize
    rng = np.random.default_rng(seed)
    preds = results["predictions"]
    idx = rng.integers(len(preds))
    p = preds[idx]

    obs = p["obs"]
    gt = p["gt"]
    pred = p["pred"]

    fig, ax = plt.subplots(figsize=(8, 6), facecolor="#111")
    ax.set_facecolor("#0d1b2a")
    ax.grid(True, color="#1e2a3a", linewidth=0.5)
    for sp in ax.spines.values():
        sp.set_edgecolor("#333")
    ax.tick_params(colors="#888")
    ax.set_xlabel("x (m)", color="white")
    ax.set_ylabel("y (m)", color="white")

    ax.plot(obs[:, 0],  obs[:, 1],  "o-",  color="#4FC3F7", lw=2, ms=5, label="Observé")
    ax.plot(pred[:, 0], pred[:, 1], "^--", color="#FF6B6B", lw=2, ms=5, alpha=0.7, label="Baseline (CV)")
    ax.plot(gt[:, 0],   gt[:, 1],   "o-",  color="#66BB6A", lw=2.5, ms=6, zorder=5, label="Vrai futur")
    ax.scatter(obs[-1, 0], obs[-1, 1], s=80, color="white", zorder=6)

    leg = ax.legend(fontsize=10, facecolor="#1a1a2e", edgecolor="#555")
    for t in leg.get_texts():
        t.set_color("white")

    ade = compute_ade(pred, gt)
    fde = compute_fde(pred, gt)

    fig.patch.set_facecolor("#111")
    plt.title(f"Baseline Constant Velocity — {scene.upper()}\n"
              f"ADE = {ade:.3f} m  |  FDE = {fde:.3f} m",
              color="white", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"baseline_{scene}.png", dpi=120,  bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()

def evaluate_all_scenes():
    rows = []
    for scene in SCENES:
        print(f"\n[{scene}]")
        df_tr   = load_trajectories_from_db(DATA_ROOT / scene / "pos_data_train.db")
        df_vl   = load_trajectories_from_db(DATA_ROOT / scene / "pos_data_val.db")
        seqs_tr = extract_sequences(df_tr)
        seqs_vl = extract_sequences(df_vl)
        res_tr  = evaluate_baseline(seqs_tr)
        res_vl  = evaluate_baseline(seqs_vl)
        print(f"  Val   → ADE={res_vl['ADE']:.3f}  FDE={res_vl['FDE']:.3f}")
        rows.append({
            "Scene": scene,
            "Val ADE": round(res_vl["ADE"], 3),
            "Val FDE" : round(res_vl["FDE"], 3),
        })


    df = pd.DataFrame(rows).set_index("Scene")
    df.loc["MEAN"] = df.mean()
    print("\n" + "═"*50)
    print(" Baseline — Constant Velocity — Résultats")
    print("═"*50)
    print(df.to_string())
    print("═"*50)
    return df

def visualize_baseline_on_scene(scene: str, sequences: list, n: int = 6, seed: int = 42):

    H = load_homography(scene)
    visual_dir  = DATA_ROOT / scene / "visual_data"
    frames_paths = sorted(visual_dir.glob("*.jpg")) + sorted(visual_dir.glob("*.png"))

    if H is None or not frames_paths:
        print(f"No Homography existing for : {scene}")
        return

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(sequences), size=min(200, len(sequences)), replace=False)

    plotted = 0
    for idx in indices:
        if plotted >= n:
            break

        seq = sequences[idx]
        obs = seq["obs"]
        fut = seq["fut"]
        frame_num = seq["frames"][0]

        pred = baseline_constant_velocity(obs, pred_len=T_PRED) # prediction for the baseline model (constant velocity)

        # in order to visualize the trajectories on the scene image,
        # we retrieve the corresponding frame and apply the homography
        frame_idx = min(int(frame_num / 10), len(frames_paths) - 1)
        scene_image = np.array(Image.open(frames_paths[frame_idx]).convert("RGB"))
        img_h, img_w = scene_image.shape[:2]

        # transform the trajectories from world to coordinates in the images
        obs_px  = world_to_image(obs,  H)
        fut_px  = world_to_image(fut,  H)
        pred_px = world_to_image(pred, H)

        # we keep only the trajectories that are in the bounds of the image
        def in_bounds(pts):
            mask = (
                (pts[:, 0] >= 0) & (pts[:, 0] <= img_w) &
                (pts[:, 1] >= 0) & (pts[:, 1] <= img_h)
            )
            return mask.sum() >= len(pts) // 2

        if not in_bounds(obs_px) or not in_bounds(fut_px):
            continue

        ade = compute_ade(pred, fut)
        fde = compute_fde(pred, fut)

        fig, ax = plt.subplots(figsize=(10, 8), facecolor="#111")
        ax.imshow(scene_image)
        ax.set_title(f"{scene.upper()} — Baseline CV  |  ADE={ade:.2f}m  FDE={fde:.2f}m, Frame {frame_num}", color="white", fontsize=11)
        ax.axis("off")

        # for the observed part
        ax.plot(obs_px[:, 0],  obs_px[:, 1], "o-", color="#4FC3F7", lw=2, ms=5, alpha=0.9, label="Observé")

        # for the real trajectory in the future
        ax.plot(fut_px[:, 0],  fut_px[:, 1], "o-", color="#66BB6A", lw=2, ms=5, alpha=0.9, zorder=5, label="Vrai futur")

        # the prediction
        ax.plot(pred_px[:, 0], pred_px[:, 1], "^--", color="#FF6B6B", lw=2, ms=5, alpha=0.85, label="Baseline (CV)")

        ax.annotate("", xy=(pred_px[0, 0],     pred_px[0, 1]),xytext=(obs_px[-1, 0], obs_px[-1, 1]), arrowprops=dict(arrowstyle="->", color="white", lw=1.5))

        legend_items = [
            mpatches.Patch(color="#4FC3F7", label=f"Observé ({T_OBS} pas)"),
            mpatches.Patch(color="#66BB6A", label=f"Vrai futur ({T_PRED} pas)"),
            mpatches.Patch(color="#FF6B6B", label="Baseline (CV)"),
        ]
        ax.legend(handles=legend_items, fontsize=9, facecolor="#1a1a2e", edgecolor="#555")

        fig.patch.set_facecolor("#111")
        plt.tight_layout()
        plt.savefig(f"baseline_{scene}_frame{frame_num}.png", dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.show()
        plotted += 1

df_results = evaluate_all_scenes()

df_eth_val = load_trajectories_from_db(DATA_ROOT / "eth" / "pos_data_val.db")
seqs_val = extract_sequences(df_eth_val)
res_eth = evaluate_baseline(seqs_val)
visualize_predictions(res_eth, scene="eth")


df_val = load_trajectories_from_db(DATA_ROOT / "eth" / "pos_data_val.db")
seqs_vl = extract_sequences(df_val)
visualize_baseline_on_scene("eth", seqs_vl, n=3, seed=42)