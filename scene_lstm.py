import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader

from Data_Processing import (
    DATA_ROOT,
    SCENES,
    T_OBS,
    T_PRED,
    load_trajectories_from_db,
    extract_sequences,
    normalizers,
    load_homography,
    world_to_image
)

from Utilities import load_scene_image

device = "cuda" if torch.cuda.is_available() else "cpu"

''' function used for the homography '''
def to_pixels(world_coords, H):
    return world_to_image(np.asarray(world_coords, dtype=np.float64), H)


''' function : scene Feature Extraction
 we load a pretrained resnet50
 we remove the final classification layer and keep it as a feature extractor
 scene images will be encoded into a 2048 dimensional vector'''

def build_scene_encoder():
    resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    resnet.fc = nn.Identity()
    resnet.eval()
    for p in resnet.parameters():
        p.requires_grad = False
    resnet = resnet.to(device)

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    return resnet, preprocess



'''
this function extracts the scene feature vector for one scene image t'''
@torch.no_grad()
def extract_scene_feature(scene, cnn, preprocess):
    img = load_scene_image(DATA_ROOT / scene)
    x = preprocess(img).unsqueeze(0).to(device)
    feat = cnn(x)
    return feat.squeeze(0)


''' ----- Our MultiScene Dataset -----

-> dataset containing trajectories from multiple scenes
-> each sample contains: observed trajectory, future trajectory, scene feature, scene name '''

class MultiSceneDataset(Dataset):
    def __init__(self, split, scene_features):
        self.samples = []
        for scene in SCENES:
            df = load_trajectories_from_db(DATA_ROOT / scene / f"pos_data_{split}.db")
            seqs = extract_sequences(df, obs_len=T_OBS, pred_len=T_PRED)
            norm = normalizers[scene]
            scene_feat = scene_features[scene]
            for s in seqs:
                obs = norm.normalize(s["obs"])
                fut = norm.normalize(s["fut"])
                self.samples.append((obs, fut, scene_feat, scene))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        obs, fut, feat, scene = self.samples[idx]
        return (
            torch.tensor(obs, dtype=torch.float32),
            torch.tensor(fut, dtype=torch.float32),
            feat.clone(),
            scene
        )



''' -------- Our Models ---------- '''

''' this class is a simple LSTM without any scene features.
We'll only use it as baseline for comparison '''
class BaselineLSTM(nn.Module):

    def __init__(self, hidden_size=64):
        super().__init__()
        self.encoder = nn.LSTM(input_size=2, hidden_size=hidden_size, batch_first=True)
        self.decoder = nn.LSTM(input_size=2, hidden_size=hidden_size, batch_first=True)
        self.output  = nn.Linear(hidden_size, 2)

    def forward(self, obs, scene_feat=None):
        _, (h, c) = self.encoder(obs)
        decoder_input = torch.zeros(obs.size(0), T_PRED, 2, device=obs.device)
        out, _ = self.decoder(decoder_input, (h, c))
        return self.output(out)


class SceneLSTM(nn.Module):
    def __init__(self, hidden_size=64, scene_dim=2048):
        super().__init__()
        self.scene_projector = nn.Linear(scene_dim, hidden_size)   # 2048 → 64

        self.encoder = nn.LSTM(input_size=2, hidden_size=hidden_size, batch_first=True)
        self.decoder = nn.LSTM(input_size=2, hidden_size=hidden_size, batch_first=True)

        self.fuse   = nn.Linear(hidden_size + hidden_size, hidden_size)
        self.output = nn.Linear(hidden_size, 2)

    def forward(self, obs, scene_feat):
        _, (h, c) = self.encoder(obs)
        h0 = h.squeeze(0)

        scene_proj = torch.relu(self.scene_projector(scene_feat))

        fused = torch.cat([h0, scene_proj], dim=1)
        h_new = torch.tanh(self.fuse(fused)).unsqueeze(0)

        decoder_input = torch.zeros(obs.size(0), T_PRED, 2, device=obs.device)
        out, _ = self.decoder(decoder_input, (h_new, c))
        return self.output(out)


''' -------- training & evaluation ---------- '''

def train_one_epoch(model, loader, optimizer, loss_fn, use_scene=True):
    model.train()
    total_loss, n = 0, 0
    for obs, fut, feat, _ in loader:
        obs  = obs.to(device)
        fut  = fut.to(device)
        feat = feat.to(device)
        optimizer.zero_grad()
        pred = model(obs, feat) if use_scene else model(obs)
        loss = loss_fn(pred, fut)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * obs.size(0)
        n += obs.size(0)
    return total_loss / n


@torch.no_grad()
def evaluate(model, loader, use_scene=True):
    model.eval()
    ades, fdes = [], []
    for obs, fut, feat, _ in loader:
        obs  = obs.to(device)
        fut  = fut.to(device)
        feat = feat.to(device)
        pred = model(obs, feat) if use_scene else model(obs)
        pred = pred.cpu().numpy()
        fut  = fut.cpu().numpy()
        dists = np.linalg.norm(pred - fut, axis=2)
        ades.append(dists.mean())
        fdes.append(dists[:, -1].mean())
    return float(np.mean(ades)), float(np.mean(fdes))


''' -------- visualization ---------- '''

def visualize_predictions(model, dataset, n=5, use_scene=True):
    model.eval()
    for i in range(n):
        obs, fut, feat, scene = dataset[i]
        obs_t  = obs.unsqueeze(0).to(device)
        feat_t = feat.unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(obs_t, feat_t).cpu().numpy()[0] if use_scene else model(obs_t).cpu().numpy()[0]
        plt.figure()
        plt.plot(obs[:, 0], obs[:, 1], "bo-", label="Observed")
        plt.plot(fut[:, 0], fut[:, 1], "go-", label="Ground truth")
        plt.plot(pred[:, 0], pred[:, 1], "ro--", label="Prediction")
        plt.title(scene)
        plt.legend()
        plt.savefig(f"prediction_{scene}_{i}.png", dpi=130, bbox_inches="tight")
        plt.close()


def visualize_worst_predictions(model, dataset, k=5, use_scene=True):
    model.eval()
    errors = []
    for i in range(len(dataset)):
        obs, fut, feat, scene = dataset[i]
        obs_t  = obs.unsqueeze(0).to(device)
        feat_t = feat.unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(obs_t, feat_t).cpu().numpy()[0] if use_scene else model(obs_t).cpu().numpy()[0]
        ade = np.linalg.norm(pred - fut.numpy(), axis=1).mean()
        errors.append((ade, i, pred))
    errors.sort(reverse=True)
    print("\nWorst predictions:")
    for j in range(k):
        ade, idx, pred = errors[j]
        obs, fut, feat, scene = dataset[idx]
        plt.figure()
        plt.plot(obs[:, 0], obs[:, 1], "bo-", label="Observed")
        plt.plot(fut[:, 0], fut[:, 1], "go-", label="Ground truth")
        plt.plot(pred[:, 0], pred[:, 1], "ro--", label="Prediction")
        plt.title(f"{scene} | ADE={ade:.3f}")
        plt.legend()
        plt.savefig(f"worst_prediction_{scene}_{j}.png", dpi=130, bbox_inches="tight")
        plt.close()


def compute_out_of_bounds_rate(model, dataset, use_scene=True):
    model.eval()
    violations, total = 0, 0
    xs, ys = [], []
    for obs, fut, feat, scene in dataset:
        xs.extend(obs[:, 0].tolist())
        ys.extend(obs[:, 1].tolist())
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    for obs, fut, feat, scene in dataset:
        obs_t  = obs.unsqueeze(0).to(device)
        feat_t = feat.unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(obs_t, feat_t).cpu().numpy()[0] if use_scene else model(obs_t).cpu().numpy()[0]
        for p in pred:
            total += 1
            if not (xmin <= p[0] <= xmax and ymin <= p[1] <= ymax):
                violations += 1
    rate = violations / total
    print(f"\nOut-of-bounds points: {violations}/{total}  →  rate: {rate:.4f}")
    return rate


def visualize_on_scene_with_homography(model, dataset, n=3, use_scene=True, seed=42):
    model.eval()
    rng     = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), size=min(n * 5, len(dataset)), replace=False)

    plotted = 0
    for idx in indices:
        if plotted >= n:
            break

        obs, fut, feat, scene = dataset[idx]

        obs_t  = obs.unsqueeze(0).to(device)
        feat_t = feat.unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(obs_t, feat_t).cpu().numpy()[0] if use_scene else model(obs_t).cpu().numpy()[0]

        # Dénormalise
        norm       = normalizers[scene]
        obs_world  = norm.denormalize(obs.numpy())
        fut_world  = norm.denormalize(fut.numpy())
        pred_world = norm.denormalize(pred)

        # Homographie
        H   = load_homography(scene)
        img = load_scene_image(DATA_ROOT / scene)

        if H is None or img is None:
            continue

        obs_px  = to_pixels(obs_world,  H)
        fut_px  = to_pixels(fut_world,  H)
        pred_px = to_pixels(pred_world, H)

        img_np       = np.array(img)
        img_h, img_w = img_np.shape[:2]

        def in_bounds(pts):
            mask = (
                (pts[:, 0] >= 0) & (pts[:, 0] <= img_w) &
                (pts[:, 1] >= 0) & (pts[:, 1] <= img_h)
            )
            return mask.sum() >= len(pts) // 2

        if not in_bounds(obs_px) or not in_bounds(fut_px):
            continue

        ade = np.linalg.norm(pred - fut.numpy(), axis=1).mean()
        fde = np.linalg.norm(pred[-1] - fut.numpy()[-1])

        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(img_np)
        ax.set_title(f"{scene.upper()} | ADE={ade:.3f}  FDE={fde:.3f}", color="white")
        ax.axis("off")

        ax.plot(obs_px[:, 0],  obs_px[:, 1],  "o-",  color="#4FC3F7", lw=2, ms=5, label="Observed")
        ax.plot(fut_px[:, 0],  fut_px[:, 1],  "o-",  color="#66BB6A", lw=2, ms=5, label="Ground truth")
        ax.plot(pred_px[:, 0], pred_px[:, 1], "^--", color="#FF6B6B", lw=2, ms=5, label="Prediction")

        ax.legend(fontsize=9, facecolor="#1a1a2e", edgecolor="#555", labelcolor="white")
        fig.patch.set_facecolor("#111")
        ax.set_facecolor("#111")

        plt.tight_layout()
        plt.savefig(f"scene_lstm_{scene}_{idx}.png", dpi=130,
                    bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()
        plotted += 1



''' -------- pipeline (main) ---------- '''


# --- Scene features ---
cnn, preprocess = build_scene_encoder()
scene_features  = {}
print("Extracting scene features...")
for scene in SCENES:
    scene_features[scene] = extract_scene_feature(scene, cnn, preprocess)

# --- Datasets ---
train_dataset = MultiSceneDataset("train", scene_features)
val_dataset   = MultiSceneDataset("val",   scene_features)
train_loader  = DataLoader(train_dataset, batch_size=256, shuffle=True)
val_loader    = DataLoader(val_dataset,   batch_size=256)

# --- Train Baseline LSTM ---
print("\n── Training Baseline LSTM ──")
baseline = BaselineLSTM().to(device)
opt_base  = torch.optim.Adam(baseline.parameters(), lr=1e-3)
loss_fn   = nn.MSELoss()

for epoch in range(20):
    train_loss = train_one_epoch(baseline, train_loader, opt_base, loss_fn, use_scene=False)
    ade, fde   = evaluate(baseline, val_loader, use_scene=False)
    print(f"Epoch {epoch+1:02d} | Loss: {train_loss:.4f} | ADE: {ade:.4f} | FDE: {fde:.4f}")

ade_base, fde_base = evaluate(baseline, val_loader, use_scene=False)

# --- Train Scene-LSTM ---
print("\n── Training Scene-LSTM ──")
model     = SceneLSTM().to(device)
opt_scene = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(20):
    train_loss = train_one_epoch(model, train_loader, opt_scene, loss_fn, use_scene=True)
    ade, fde   = evaluate(model, val_loader, use_scene=True)
    print(f"Epoch {epoch+1:02d} | Loss: {train_loss:.4f} | ADE: {ade:.4f} | FDE: {fde:.4f}")

ade_scene, fde_scene = evaluate(model, val_loader, use_scene=True)

# --- Comparative table ---
print("\n── Comparative Results ──")
print(f"{'Model':<20} {'ADE':>8} {'FDE':>8}")
print(f"{'─'*36}")
print(f"{'Baseline LSTM':<20} {ade_base:>8.4f} {fde_base:>8.4f}")
print(f"{'Scene-LSTM':<20} {ade_scene:>8.4f} {fde_scene:>8.4f}")

# --- Visualisation sur scène avec homographie ---
print("\n── Visualisation sur scène (Scene-LSTM) ──")
visualize_on_scene_with_homography(model, val_dataset, n=3, use_scene=True)

print("\n── Visualisation sur scène (Baseline LSTM) ──")
visualize_on_scene_with_homography(baseline, val_dataset, n=3, use_scene=False)

# --- Worst predictions ---
print("\n── Worst predictions (Scene-LSTM) ──")
visualize_worst_predictions(model, val_dataset, k=5, use_scene=True)

# --- Obstacle violations ---
print("\n── Obstacle violations ──")
print("Baseline LSTM :")
compute_out_of_bounds_rate(baseline, val_dataset, use_scene=False)
print("Scene-LSTM :")
compute_out_of_bounds_rate(model, val_dataset, use_scene=True)