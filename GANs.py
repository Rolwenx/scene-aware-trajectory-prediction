import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

from Data_Processing import (
    DATA_ROOT,
    SCENES,
    T_OBS,
    T_PRED,
    load_trajectories_from_db,
    extract_sequences,
    normalizers,
    visualize_on_scene,
    load_homography,
    world_to_image
)

from Utilities import prepare_dataset, prepare_dataset_scene, DEVICE, load_scene_image


''' this function converts world coordinates (meters) into pixel coordinates
using the homography matrix of the scene 
world_coords: (T, 2)  →  pixel coords (T, 2)'''

def to_pixels(world_coords, H):
    return world_to_image(np.asarray(world_coords, dtype=np.float64), H)


''' generator network, 
this model generates future trajectories given the observed trajectory + random noise'''
class TrajectoryGenerator(nn.Module):
    def __init__(self, noise_dim=16, hidden_size=64, scene_dim=5):
        super().__init__()
        self.noise_dim = noise_dim
        self.scene_dim = scene_dim

        # encode observed trajectory
        self.encoder = nn.LSTM(input_size=2, hidden_size=hidden_size, batch_first=True)
        # combine encoded trajectory + noise + optional scene features
        self.fusion  = nn.Linear(hidden_size + noise_dim + scene_dim, hidden_size)
        # decoder predicts the future trajectory
        self.decoder = nn.LSTM(input_size=2, hidden_size=hidden_size, batch_first=True)
        # convert hidden states into x,y displacements
        self.output_layer = nn.Linear(hidden_size, 2)

    def forward(self, obs, z=None, scene_features=None):
        B = obs.size(0)
        _, (h, _) = self.encoder(obs)

        if z is None:
            z = torch.randn(B, self.noise_dim, device=obs.device)

        if scene_features is None:
            scene_features = torch.zeros(B, self.scene_dim, device=obs.device)

        h_fused = torch.tanh(self.fusion(torch.cat([h.squeeze(0), z, scene_features], dim=1)))
        h_fused = h_fused.unsqueeze(0)
        c_init = torch.zeros_like(h_fused)

        decoder_input = torch.zeros(B, T_PRED, 2, device=obs.device)
        out, _ = self.decoder(decoder_input, (h_fused, c_init))

        # FIX 2 : deltas relatifs → positions absolues ancrées sur obs[-1]
        deltas = self.output_layer(out)              # (B, T_PRED, 2) — déplacements
        last_obs = obs[:, -1:, :]                      # (B, 1, 2)
        pred = torch.cumsum(deltas, dim=1) + last_obs  # positions absolues
        return pred


''' discriminator network, tries to distinguish real trajectories from fake ones '''
class TrajectoryDiscriminator(nn.Module):
    def __init__(self, hidden_size=64):
        super().__init__()

        # we encode full trajectory (observed + future)
        self.encoder = nn.LSTM(
            input_size=2,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.3
        )

        # classification network
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, obs, fut):
        full_traj = torch.cat([obs, fut], dim=1)
        _, (h, _) = self.encoder(full_traj)
        logits = self.classifier(h[-1])
        return logits


''' training loop for GAN
-> generator tries to fool the discriminator
-> discriminator tries to detect fake trajectories'''

def train_gan(G, D, obs_train, fut_train, epochs=20, batch_size=128, lambda_l1=1.0):
    G.train()
    D.train()

    dataset = torch.utils.data.TensorDataset(obs_train, fut_train)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    G_losses, D_losses = [], []

    for epoch in range(epochs):
        g_adv_running, g_l1_running, d_running = 0.0, 0.0, 0.0

        for obs_b, fut_b in loader:
            obs_b = obs_b.to(DEVICE)
            fut_b = fut_b.to(DEVICE)
            B = obs_b.size(0)

            real_labels = torch.full((B, 1), 0.9, device=DEVICE)
            fake_labels = torch.zeros(B, 1, device=DEVICE)



            # train discriminator
            opt_D.zero_grad(set_to_none=True)
            pred_real = D(obs_b, fut_b)
            loss_real = criterion(pred_real, real_labels)
            fake_fut  = G(obs_b).detach()
            pred_fake = D(obs_b, fake_fut)
            loss_fake = criterion(pred_fake, fake_labels)
            loss_D = 0.5 * (loss_real + loss_fake)
            loss_D.backward()
            torch.nn.utils.clip_grad_norm_(D.parameters(), max_norm=1.0)
            opt_D.step()

            # train generator
            opt_G.zero_grad(set_to_none=True)
            fake_fut = G(obs_b)
            pred_fake = D(obs_b, fake_fut)
            loss_adv = criterion(pred_fake, torch.ones(B, 1, device=DEVICE))
            loss_l1 = nn.L1Loss()(fake_fut, fut_b)
            loss_G = loss_adv + lambda_l1 * loss_l1
            loss_G.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=1.0)
            opt_G.step()

            g_adv_running += loss_adv.item()
            g_l1_running += loss_l1.item()
            d_running += loss_D.item()

        n = len(loader)
        G_losses.append((g_adv_running + lambda_l1 * g_l1_running) / n)
        D_losses.append(d_running / n)

        print(f"Epoch {epoch+1:02d}/{epochs} | "
              f"D: {D_losses[-1]:.4f} | "
              f"G_adv: {g_adv_running/n:.4f} | "
              f"G_l1: {g_l1_running/n:.5f}")

    return G_losses, D_losses



# evaluate GAN prediction quality using ADE and FDE

def evaluate_gan(G, device):
    G.eval()
    print("\nGAN results per scene")
    results = []

    with torch.no_grad():
        for scene in SCENES:
            obs, fut = prepare_dataset_scene(scene, "val")
            obs = obs.to(device)
            fut = fut.to(device)

            pred = G(obs)
            pred_np = pred.cpu().numpy()
            fut_np  = fut.cpu().numpy()

            dists = np.linalg.norm(pred_np - fut_np, axis=2)
            ade = dists.mean()
            fde = dists[:, -1].mean()

            print(f"{scene.upper()} → ADE: {ade:.4f}  FDE: {fde:.4f}")
            results.append((scene, ade, fde))

    return results


def evaluate_gan_k(G, K=20, device=DEVICE):
    G.eval()
    print(f"\nGAN results @K={K} per scene")

    with torch.no_grad():
        for scene in SCENES:
            obs, fut = prepare_dataset_scene(scene, "val")
            obs = obs.to(device)
            fut = fut.to(device)
            fut_np = fut.cpu().numpy()
            N = obs.size(0)

            all_preds = []
            for _ in range(K):
                all_preds.append(G(obs).cpu().numpy())
            all_preds = np.stack(all_preds, axis=1)  # (N, K, T_PRED, 2)

            ades, fdes = [], []
            for i in range(N):
                best_ade, best_fde = float("inf"), float("inf")
                for k in range(K):
                    dists = np.linalg.norm(all_preds[i, k] - fut_np[i], axis=1)
                    ade, fde = dists.mean(), dists[-1]
                    if ade < best_ade:
                        best_ade, best_fde = ade, fde
                ades.append(best_ade)
                fdes.append(best_fde)

            diversity = np.sqrt(all_preds.var(axis=1)).mean()

            print(f"{scene.upper()} → "
                  f"ADE@{K}: {np.mean(ades):.4f}  "
                  f"FDE@{K}: {np.mean(fdes):.4f}  "
                  f"Diversity: {diversity:.4f}")


def visualize_gan_predictions(G, scene, n=3, seed=42):
    df_val = load_trajectories_from_db(DATA_ROOT / scene / "pos_data_val.db")
    seqs   = extract_sequences(df_val, obs_len=T_OBS, pred_len=T_PRED)
    norm   = normalizers[scene]

    G.eval()
    seqs_with_pred = []

    for seq in seqs:
        obs_norm = torch.tensor(
            norm.normalize(seq["obs"]), dtype=torch.float32
        ).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            pred_norm = G(obs_norm).squeeze(0).cpu().numpy()

        seq_copy         = dict(seq)
        seq_copy["pred"] = norm.denormalize(pred_norm)
        seqs_with_pred.append(seq_copy)

    visualize_on_scene(scene, seqs_with_pred, n=n, seed=seed)


def visualize_k_futures(G, scene, K=6, seed=42, device=DEVICE):
    df_val = load_trajectories_from_db(DATA_ROOT / scene / "pos_data_val.db")
    seqs   = extract_sequences(df_val, obs_len=T_OBS, pred_len=T_PRED)
    norm   = normalizers[scene]

    rng = np.random.default_rng(seed)
    seq = seqs[rng.integers(len(seqs))]

    obs_norm_np = norm.normalize(seq["obs"])
    fut_norm_np = norm.normalize(seq["fut"])
    obs_tensor  = torch.tensor(obs_norm_np, dtype=torch.float32).unsqueeze(0).to(device)

    H   = load_homography(scene)
    img = load_scene_image(DATA_ROOT / scene)

    if H is None:
        print(f"[ERROR] Homography not found for scene '{scene}'")
        return

    obs_px = to_pixels(norm.denormalize(obs_norm_np), H)
    fut_px = to_pixels(norm.denormalize(fut_norm_np), H)

    G.eval()
    colors = plt.cm.plasma(np.linspace(0, 1, K))

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(img)

    with torch.no_grad():
        for k in range(K):
            pred_norm  = G(obs_tensor).squeeze(0).cpu().numpy()
            pred_world = norm.denormalize(pred_norm)

            # FIX 1 (sécurité) : ancrage visuel sur obs[-1] en coordonnées monde
            # (redondant avec Fix 2 dans le modèle, mais garantit la cohérence)
            obs_world = norm.denormalize(obs_norm_np)
            offset    = obs_world[-1] - pred_world[0]
            pred_world_anchored = pred_world + offset

            pred_px = to_pixels(pred_world_anchored, H)

            # Tracé depuis le dernier point observé
            full_px = np.concatenate([obs_px[-1:], pred_px], axis=0)
            ax.plot(full_px[:, 0], full_px[:, 1],
                    "^--", color=colors[k], alpha=0.8, lw=1.5,
                    label=f"Pred {k+1}")

    ax.plot(obs_px[:, 0], obs_px[:, 1], "o-", color="blue", lw=2.5, label="Observed")
    ax.plot(fut_px[:, 0], fut_px[:, 1], "o-", color="lime", lw=2.5, label="Ground truth")

    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title(f"GAN — {K} futures générés — {scene.upper()}")
    ax.grid(False)

    plt.tight_layout()
    plt.savefig(f"gan_k_futures_{scene}.png", dpi=130, bbox_inches="tight")
    plt.show()

def visualize_k_futures_normalized(G, scene, K=6, seed=42, device=DEVICE):
    df_val = load_trajectories_from_db(DATA_ROOT / scene / "pos_data_val.db")
    seqs   = extract_sequences(df_val, obs_len=T_OBS, pred_len=T_PRED)
    norm   = normalizers[scene]

    rng = np.random.default_rng(seed)
    seq = seqs[rng.integers(len(seqs))]

    obs_norm_np = norm.normalize(seq["obs"])
    obs_tensor  = torch.tensor(obs_norm_np, dtype=torch.float32).unsqueeze(0).to(device)

    G.eval()
    colors = plt.cm.plasma(np.linspace(0, 1, K))

    fig, ax = plt.subplots(figsize=(8, 6))

    with torch.no_grad():
        for k in range(K):
            pred_norm = G(obs_tensor).squeeze(0).cpu().numpy()
            full = np.concatenate([obs_norm_np[-1:], pred_norm], axis=0)
            ax.plot(full[:, 0], full[:, 1],
                    "^--", color=colors[k], alpha=0.8, lw=1.5,
                    label=f"Pred {k+1}")

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"GAN — {K} futures générés — {scene.upper()}")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"gan_k_futures_norm_{scene}.png", dpi=130, bbox_inches="tight")
    plt.show()


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
G = TrajectoryGenerator().to(DEVICE)
D = TrajectoryDiscriminator().to(DEVICE)

opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.5, 0.999))

criterion = nn.BCEWithLogitsLoss()

obs_train, fut_train = prepare_dataset("train")
G_losses, D_losses   = train_gan(G, D, obs_train, fut_train, lambda_l1=1)

evaluate_gan(G, DEVICE)

visualize_gan_predictions(G, "eth", n=3)

evaluate_gan_k(G, K=20)

visualize_k_futures(G, "eth", K=6)
visualize_k_futures_normalized(G, "eth", K=6)