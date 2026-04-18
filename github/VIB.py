import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import os
import torch.nn.functional as F
import pickle  # <-- 1. 新增导入

# --- 1. 配置参数 ---
FILES_TO_PROCESS = ['Surface_20_0.csv', 'Surface_30_2.csv']
IN_CHANNELS = 6
COND_CHANNELS = 2
LATENT_DIM = 8
WINDOW_SIZE = 5120
EPOCHS = 30
BATCH_SIZE = 64
LR = 1e-4
BETA = 1  # (您可以在这里调整 BETA)


# --- 2. 数据加载 (与之前相同) ---
def load_and_segment(files, window_size):
    all_X_segments = []
    all_C_segments = []
    print("开始加载和分割数据...")
    for file_name in files:
        if not os.path.exists(file_name):
            print(f"!! 警告: 未找到文件 '{file_name}'。已跳过。")
            continue
        try:
            df = pd.read_csv(file_name, header=None, dtype=np.float32)
            x_data = df.iloc[:, 0:IN_CHANNELS].values
            c_data = df.iloc[:, IN_CHANNELS:IN_CHANNELS + COND_CHANNELS].values
            num_samples = len(x_data)
            for i in range(0, num_samples - window_size + 1, window_size // 2):
                all_X_segments.append(x_data[i: i + window_size, :])
                all_C_segments.append(c_data[i, :])
        except Exception as e:
            print(f"  !! 处理 '{file_name}' 时出错: {e}")
    X_all = np.array(all_X_segments, dtype=np.float32)
    C_all = np.array(all_C_segments, dtype=np.float32)
    X_all_transposed = np.transpose(X_all, (0, 2, 1))
    print(f"数据加载完成。 X 形状: {X_all_transposed.shape}, C 形状: {C_all.shape}")
    return X_all_transposed, C_all


# --- 3. 模型定义 (VIB) (与之前相同) ---
class Encoder_VIB(nn.Module):
    def __init__(self, in_channels, latent_dim, win_size):
        super().__init__()
        self.conv_stack = nn.Sequential(
            nn.Conv1d(in_channels, 16, 7, 2, 3), nn.BatchNorm1d(16), nn.LeakyReLU(0.2),
            nn.Conv1d(16, 32, 5, 2, 2), nn.BatchNorm1d(32), nn.LeakyReLU(0.2),
            nn.Conv1d(32, 64, 3, 2, 1), nn.BatchNorm1d(64), nn.LeakyReLU(0.2),
            nn.Conv1d(64, 128, 3, 2, 1), nn.BatchNorm1d(128), nn.LeakyReLU(0.2),
        )
        dummy_input = torch.randn(1, in_channels, win_size)
        conv_out_size = self.conv_stack(dummy_input).flatten(1).shape[1]
        self.fc_mu = nn.Linear(conv_out_size, latent_dim)
        self.fc_logvar = nn.Linear(conv_out_size, latent_dim)

    def forward(self, x):
        x = self.conv_stack(x)
        x = x.flatten(1)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar


class Decoder(nn.Module):
    def __init__(self, latent_dim, out_channels, win_size):
        super().__init__()
        self.win_size_16 = win_size // 16
        self.fc = nn.Linear(latent_dim, 128 * self.win_size_16)
        self.deconv_stack = nn.Sequential(
            nn.ConvTranspose1d(128, 64, 4, 2, 1), nn.BatchNorm1d(64), nn.LeakyReLU(0.2),
            nn.ConvTranspose1d(64, 32, 4, 2, 1), nn.BatchNorm1d(32), nn.LeakyReLU(0.2),
            nn.ConvTranspose1d(32, 16, 4, 2, 1), nn.BatchNorm1d(16), nn.LeakyReLU(0.2),
            nn.ConvTranspose1d(16, out_channels, 4, 2, 1), nn.Tanh()
        )

    def forward(self, z):
        h = self.fc(z)
        h = h.view(-1, 128, self.win_size_16)
        x_hat = self.deconv_stack(h)
        x_hat = F.interpolate(x_hat, size=WINDOW_SIZE, mode='linear', align_corners=False)
        return x_hat


def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


# --- 4. 训练流程 (!! 已修改保存部分 !!) ---
def train_model():
    X_all, C_all = load_and_segment(FILES_TO_PROCESS, WINDOW_SIZE)
    X_tr, X_va, C_tr, C_va = train_test_split(X_all, C_all, test_size=0.15, random_state=42)

    X_scaler = StandardScaler()
    X_tr_flat = np.transpose(X_tr, (0, 2, 1)).reshape(-1, IN_CHANNELS)
    X_scaler.fit(X_tr_flat)

    def scale_x(x_data, scaler):
        x_flat = np.transpose(x_data, (0, 2, 1)).reshape(-1, IN_CHANNELS)
        x_scaled = scaler.transform(x_flat).reshape(x_data.shape[0], x_data.shape[2], IN_CHANNELS)
        return np.transpose(x_scaled, (0, 2, 1))

    X_tr_norm = torch.from_numpy(scale_x(X_tr, X_scaler)).float()
    X_va_norm = torch.from_numpy(scale_x(X_va, X_scaler)).float()

    ds_tr = TensorDataset(X_tr_norm)
    ds_va = TensorDataset(X_va_norm)
    dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=BATCH_SIZE)

    print(f"准备训练... 训练集 {len(ds_tr)} 样本, 验证集 {len(ds_va)} 样本。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = Encoder_VIB(IN_CHANNELS, LATENT_DIM, WINDOW_SIZE).to(device)
    decoder = Decoder(LATENT_DIM, IN_CHANNELS, WINDOW_SIZE).to(device)

    params = list(encoder.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.Adam(params, lr=LR)
    criterion_rec = nn.MSELoss()

    best_val_loss = float('inf')
    for epoch in range(1, EPOCHS + 1):
        encoder.train()
        decoder.train()
        train_loss_rec_total, train_loss_kl_total = 0.0, 0.0

        for (xb,) in dl_tr:
            xb = xb.to(device)
            optimizer.zero_grad()
            mu, logvar = encoder(xb)
            z = reparameterize(mu, logvar)
            x_hat = decoder(z)

            loss_rec = criterion_rec(x_hat, xb)
            loss_kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            loss_kl = loss_kl / xb.size(0)
            loss_total = loss_rec + BETA * loss_kl

            loss_total.backward()
            optimizer.step()
            train_loss_rec_total += loss_rec.item()
            train_loss_kl_total += loss_kl.item()

        train_loss_rec = train_loss_rec_total / len(dl_tr)
        train_loss_kl = train_loss_kl_total / len(dl_tr)

        val_loss_rec_total, val_loss_kl_total = 0.0, 0.0
        with torch.no_grad():
            for (xb_val,) in dl_va:
                xb_val = xb_val.to(device)
                mu_val, logvar_val = encoder(xb_val)
                z_val = reparameterize(mu_val, logvar_val)
                x_hat_val = decoder(z_val)
                val_loss_rec = criterion_rec(x_hat_val, xb_val)
                val_loss_kl = -0.5 * torch.sum(1 + logvar_val - mu_val.pow(2) - logvar_val.exp())
                val_loss_kl = val_loss_kl / xb_val.size(0)
                val_loss_rec_total += val_loss_rec.item()
                val_loss_kl_total += val_loss_kl.item()

        val_loss_rec = val_loss_rec_total / len(dl_va)
        val_loss_kl = val_loss_kl_total / len(dl_va)
        val_loss_total = val_loss_rec + BETA * val_loss_kl

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | Rec_Loss: {train_loss_rec:.6f} | KL_Loss: {train_loss_kl:.3f} | Val_Total: {val_loss_total:.6f}")

        if val_loss_total < best_val_loss:
            best_val_loss = val_loss_total

            # --- 2. !! 这是被修改的部分 !! ---
            torch.save(encoder.state_dict(), 'best_encoder_vib.pth')
            torch.save(decoder.state_dict(), 'best_decoder_vib.pth')  # <-- 新增

            with open('x_scaler.pkl', 'wb') as f:
                pickle.dump(X_scaler, f)  # <-- 新增

            print(f"  -> 已保存 Encoder, Decoder, Scaler (Val_Total: {val_loss_total:.6f})")
            # --- 修改结束 ---


# --- 5. 运行 ---
if __name__ == "__main__":
    try:
        train_model()
        print("\n✅ 训练完成，模型已保存。请运行 'reconstruct_and_plot.py'。")
    except Exception as e:
        print(f"\n--- 发生错误 ---")
        print(e)
        import traceback

        traceback.print_exc()