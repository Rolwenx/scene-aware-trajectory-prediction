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

from Utilities import prepare_dataset, prepare_dataset_scene, DEVICE

import torch
import torch.nn as nn
import numpy as np
import matplotlib

import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader




''' this model implements a simple encoder-decoder lstm
-> the encoder reads the observed trajectory
-> the decoder predicts the future trajectory step by step '''
class LSTMEncoderDecoder(nn.Module):

    def __init__(self, hidden_size=64):

        super().__init__()

        self.encoder = nn.LSTM(
            input_size=2,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.decoder = nn.LSTM(
            input_size=2,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.output = nn.Linear(hidden_size, 2)

    def forward(self, obs):

        # encoder processes the observed trajectory
        _, (h, c) = self.encoder(obs)

        # decoder input is just zeros
        decoder_input = torch.zeros(
            obs.size(0),
            T_PRED,
            2,
            device=obs.device
        )

        # decoder predicts future hidden states
        out, _ = self.decoder(decoder_input, (h, c))

        # project hidden states to x,y coordinates
        pred = self.output(out)

        return pred

'''t his function trains the lstm model
computes training loss and validation loss at each epoch '''
def train_model(model, obs_train, fut_train, epochs,lr, batch_size, device, clip_grad=None, num_workers=0):
    model = model.to(device)

    train_ds = TensorDataset(obs_train, fut_train)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    train_losses = []
    val_losses = []
    # we store validation loss per scene
    scene_val_losses = {scene: [] for scene in SCENES}

    for epoch in range(epochs):

        model.train()
        running_train = 0.0
        n_train = 0

        # ----- training loop -----

        for obs_b, fut_b in train_loader:
            obs_b = obs_b.to(device, non_blocking=True)
            fut_b = fut_b.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            pred_b = model(obs_b)
            loss = loss_fn(pred_b, fut_b)

            loss.backward()
            # we do an optional gradient clipping bc it helps stabilize lstm training
            if clip_grad is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

            optimizer.step()

            bs = obs_b.size(0)
            running_train += loss.item() * bs
            n_train += bs

        train_loss = running_train / n_train
        train_losses.append(train_loss)

        # ----- validation -----
        model.eval()
        running_val = 0.0
        n_val = 0

        with torch.no_grad():
            for scene in SCENES:
                obs_v, fut_v = prepare_dataset_scene(scene, "val")
                obs_v = obs_v.to(device)
                fut_v = fut_v.to(device)

                pred_v = model(obs_v)
                scene_loss = loss_fn(pred_v, fut_v).item()
                scene_val_losses[scene].append(scene_loss)

                bs = obs_v.size(0)
                running_val += scene_loss * bs
                n_val += bs

        val_loss = running_val / n_val
        val_losses.append(val_loss)

        print(
            f"Epoch {epoch+1}/{epochs}  "
            f"Train: {train_loss:.4f}  Val loss: {val_loss:.4f}"
        )

    return train_losses, val_losses, scene_val_losses

def compute_loss_per_scene(model, loss_fn, split="val", device=DEVICE):
    losses = {}
    model.eval()
    with torch.no_grad():
        for scene in SCENES:
            obs, fut = prepare_dataset_scene(scene, split)
            obs = obs.to(device)
            fut = fut.to(device)
            pred = model(obs)
            losses[scene] = loss_fn(pred, fut).item()
    return losses

''' the visualiszation helps to see if the predicted motion looks realistic '''

def visualize_lstm_predictions(model, scene, n=6, seed=42):

    df_val = load_trajectories_from_db(DATA_ROOT / scene / "pos_data_val.db")
    seqs   = extract_sequences(df_val, obs_len=T_OBS, pred_len=T_PRED)
    norm   = normalizers[scene]

    model.eval()
    seqs_with_pred = []

    for seq in seqs:
        obs_norm = torch.tensor(
            norm.normalize(seq["obs"]), dtype=torch.float32
        ).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            pred_norm = model(obs_norm).squeeze(0).cpu().numpy()

        seq_copy         = dict(seq)
        seq_copy["pred"] = norm.denormalize(pred_norm)  # retour en mètres
        seqs_with_pred.append(seq_copy)

    visualize_on_scene(scene, seqs_with_pred, n=n, seed=seed)

def plot_learning_curves(train_losses, val_losses, scene_val_losses, save_path="learning_curves.png"):
    plt.figure(figsize=(9, 5))

    plt.plot(val_losses,   label="Val loss global",   linewidth=3, color="black")

    # val par scène
    for scene, losses in scene_val_losses.items():
        plt.plot(losses, label=f"Val {scene}", linestyle="--")

    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Train / Validation Loss (global + per scene)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved → {save_path}")

def prepare_dataset_all_scenes(split="val"):
    obs_all, fut_all = [], []
    for scene in SCENES:
        obs_s, fut_s = prepare_dataset_scene(scene, split)
        obs_all.append(obs_s)
        fut_all.append(fut_s)
    return torch.cat(obs_all, dim=0), torch.cat(fut_all, dim=0)

'''compute ADE and FDE metrics
# ade = average displacement error
# fde = final displacement error '''

def evaluate(model, obs, fut, device=DEVICE):
    model.eval()
    with torch.no_grad():
        obs = obs.to(device)
        fut = fut.to(device)
        pred = model(obs)

        pred = pred.detach().cpu().numpy()
        fut  = fut.detach().cpu().numpy()

    dists = np.linalg.norm(pred - fut, axis=2)
    ade = dists.mean()
    fde = dists[:, -1].mean()
    return ade, fde

def evaluate_per_scene(model):

    results = []

    for scene in SCENES:

        obs, fut = prepare_dataset_scene(scene, "val")

        ade, fde = evaluate(model, obs, fut)

        print(f"{scene.upper()} → ADE: {ade:.4f}  FDE: {fde:.4f}")

        results.append((scene, ade, fde))

    return results

''' training pipeline (main) '''

obs_train, fut_train = prepare_dataset("train")
# obs_val, fut_val = prepare_dataset("val")

model = LSTMEncoderDecoder().to(device=DEVICE)

train_losses, val_losses, scene_val_losses = train_model(
    model, obs_train, fut_train,
    epochs=30, lr=1e-3, batch_size=128,
    device=DEVICE, clip_grad=1.0
)

plot_learning_curves(train_losses, val_losses, scene_val_losses)

print("\nLSTM results per scene")
evaluate_per_scene(model)

print("\nVisualisation prédictions LSTM")



visualize_lstm_predictions(model, "eth", n=3)