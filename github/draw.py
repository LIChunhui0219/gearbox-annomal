import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
import matplotlib.pyplot as plt
import os

# --- 1. 配置参数 ---
FILES_TO_PROCESS = ['Surface_20_0.csv', 'Surface_30_2.csv']
IN_CHANNELS = 6
LATENT_DIM = 8
WINDOW_SIZE = 5120
HOP_SIZE = WINDOW_SIZE // 2  # 50% 重叠, 必须与训练时一致
PLOT_CHANNEL = 0  # 绘制 6 个通道中的哪一个 (0 = 第一个)
PLOT_SNIPPET = 20000  # 在工况切换点附近绘制多长的数据点


# --- 2. 复制模型定义 ---
# (必须与训练脚本中的定义完全一致)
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


# --- 3. OLA 和辅助函数 ---
def frame_indices(n, win, hop):
    idx = [np.arange(i, i + win) for i in range(0, n - win + 1, hop)]
    if not idx:
        return np.array([], dtype=int)
    return np.stack(idx, 0)


def ola_reconstruct(win_array, idx, win, hop):
    n_total = idx[-1, -1] + 1
    y = np.zeros((n_total, win_array.shape[2]), dtype=np.float32)
    wsum = np.zeros(n_total, dtype=np.float32)
    w = np.hanning(win).astype(np.float32)

    win_array_torch = np.transpose(win_array, (0, 2, 1))

    for k in range(len(idx)):
        segment = np.transpose(win_array_torch[k], (1, 0))
        y[idx[k]] += segment * w[:, None]
        wsum[idx[k]] += w

    wsum[wsum < 1e-6] = 1.0
    y /= wsum[:, None]
    return y


def scale_x(x_data, scaler):
    x_flat = np.transpose(x_data, (0, 2, 1)).reshape(-1, IN_CHANNELS)
    x_scaled = scaler.transform(x_flat).reshape(x_data.shape[0], x_data.shape[2], IN_CHANNELS)
    return np.transpose(x_scaled, (0, 2, 1))


def unscale_x(x_data_norm, scaler):
    x_flat = np.transpose(x_data_norm, (0, 2, 1)).reshape(-1, IN_CHANNELS)
    x_unscaled = scaler.inverse_transform(x_flat).reshape(x_data_norm.shape[0], x_data_norm.shape[2], IN_CHANNELS)
    return np.transpose(x_unscaled, (0, 2, 1))


# --- 4. 主重建流程 ---

def load_models_and_scaler():
    print("加载模型和 Scaler...")
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        encoder = Encoder_VIB(IN_CHANNELS, LATENT_DIM, WINDOW_SIZE).to(device)
        decoder = Decoder(LATENT_DIM, IN_CHANNELS, WINDOW_SIZE).to(device)

        encoder.load_state_dict(torch.load('best_encoder_vib.pth', map_location=device))
        decoder.load_state_dict(torch.load('best_decoder_vib.pth', map_location=device))

        with open('x_scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)

        encoder.eval()
        decoder.eval()

        print("✅ 加载成功。")
        return encoder, decoder, scaler, device

    except FileNotFoundError as e:
        print(f"!! 错误: 找不到文件 {e.filename}。")
        print("!! 请确保您已成功运行 'train_vib_and_save_all.py'。")
        return None, None, None, None


def load_raw_signal_and_reconstruct(encoder, decoder, scaler, device):
    print("加载原始信号并重建...")
    x_raw_list = []
    change_point = 0
    for i, file_name in enumerate(FILES_TO_PROCESS):
        try:
            df = pd.read_csv(file_name, header=None, dtype=np.float32)
            x_data = df.iloc[:, 0:IN_CHANNELS].values
            x_raw_list.append(x_data)
            if i == 0:
                change_point = len(x_data)
        except Exception as e:
            print(f"  !! 处理 '{file_name}' 时出错: {e}")
            return None, None, 0

    x_raw_full = np.concatenate(x_raw_list, axis=0)

    idx = frame_indices(len(x_raw_full), WINDOW_SIZE, HOP_SIZE)
    if idx.size == 0:
        print("!! 错误: 信号太短，无法分帧。")
        return None, None, 0

    x_segments_raw = x_raw_full[idx]
    x_segments_raw_torch = np.transpose(x_segments_raw, (0, 2, 1))

    x_segments_norm = scale_x(x_segments_raw_torch, scaler)
    x_segments_norm_tensor = torch.from_numpy(x_segments_norm).float().to(device)

    with torch.no_grad():
        mu, _ = encoder(x_segments_norm_tensor)
        x_hat_segments_norm_tensor = decoder(mu)

    x_hat_segments_norm = x_hat_segments_norm_tensor.cpu().numpy()

    x_hat_segments = np.transpose(unscale_x(x_hat_segments_norm, scaler), (0, 2, 1))

    x_recon_full = ola_reconstruct(x_hat_segments, idx, WINDOW_SIZE, HOP_SIZE)

    print("✅ 重建完成。")
    return x_raw_full, x_recon_full, change_point


# --- 5. 绘图和保存 (!! 已修改 !!) ---
def plot_and_save(x_raw, x_recon, change_point):
    # 1. 保存到 CSV
    min_len = min(len(x_raw), len(x_recon))
    x_raw = x_raw[:min_len]
    x_recon = x_recon[:min_len]

    df_out = pd.DataFrame({
        f'raw_ch_{i}': x_raw[:, i] for i in range(IN_CHANNELS)
    })
    for i in range(IN_CHANNELS):
        df_out[f'recon_ch_{i}'] = x_recon[:, i]

    # !! 这是您要求的修改
    output_filename = 'Surface_reconstructed.csv'
    df_out.to_csv(output_filename, index=False)
    print(f"✅ 已保存原始/重建数据到 '{output_filename}'")

    # 2. 绘图 (在工况切换点附近)
    start_idx = max(0, change_point - PLOT_SNIPPET // 2)
    end_idx = min(len(x_raw), change_point + PLOT_SNIPPET // 2)

    t = np.arange(start_idx, end_idx)
    raw_snippet = x_raw[start_idx:end_idx, PLOT_CHANNEL]
    recon_snippet = x_recon[start_idx:end_idx, PLOT_CHANNEL]

    plt.figure(figsize=(15, 6))
    plt.plot(t, raw_snippet, label=f'真实信号 (Ch {PLOT_CHANNEL})', color='blue', alpha=0.7)
    plt.plot(t, recon_snippet, label=f'重建信号 (来自Z) (Ch {PLOT_CHANNEL})', color='red', alpha=0.9, linestyle='--')
    plt.axvline(change_point, color='black', linestyle=':', lw=2, label='工况切换点')
    plt.legend()
    plt.title('真实信号 vs. VIB 重建信号 (跨工况对比)')
    plt.xlabel('Sample Index (时间点)')
    plt.ylabel('Amplitude')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig('Surface_recon_comparison.png')  # 绘图文件名保持不变
    print(f"✅ 绘图已保存到 'Surface_recon_comparison.png'")


# --- 6. 运行 ---
if __name__ == "__main__":

    models = load_models_and_scaler()
    if models[0] is not None:
        raw, recon, cp = load_raw_signal_and_reconstruct(*models)
        if raw is not None:
            plot_and_save(raw, recon, cp)