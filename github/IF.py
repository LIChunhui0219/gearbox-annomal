import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis
import pywt  # 需要 pip install PyWavelets
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
import os

# --- 1. 配置参数 ---
HEALTH_FILE = 'health_reconstructed.csv'
FAULT_FILE = 'Root_reconstructed.csv'  # Chipped Surface Miss Root

OUTPUT_HEALTH_SCORE_FILE = 'health_score.csv'
OUTPUT_FAULT_SCORE_FILE = 'Root_score.csv'

# 重建信号通道
RECON_CHANNELS = [f'recon_ch_{i}' for i in range(6)]

WINDOW_SIZE = 5120
HOP_SIZE = WINDOW_SIZE  # 无重叠
FS = 12800  # 采样率 (根据README为12.8kHz)


# --- 2. 特征提取核心函数 ---

def calculate_time_features(x, epsilon=1e-10):
    """提取 10 个时域特征"""
    abs_x = np.abs(x)

    # 基础统计
    mean = np.mean(x)
    std = np.std(x)
    rms = np.sqrt(np.mean(x ** 2))
    p2p = np.max(x) - np.min(x)

    # 高阶统计
    skewness = skew(x)
    kurt = kurtosis(x)

    # 无量纲指标
    # 1. 波形因子 (Shape Factor)
    shape_factor = rms / (np.mean(abs_x) + epsilon)
    # 2. 峰值因子 (Crest Factor)
    crest_factor = np.max(abs_x) / (rms + epsilon)
    # 3. 脉冲因子 (Impulse Factor)
    impulse_factor = np.max(abs_x) / (np.mean(abs_x) + epsilon)
    # 4. 裕度因子 (Margin Factor)
    margin_factor = np.max(abs_x) / ((np.mean(np.sqrt(abs_x))) ** 2 + epsilon)

    return [mean, std, rms, p2p, skewness, kurt, shape_factor, crest_factor, impulse_factor, margin_factor]


def calculate_freq_features(x, fs, epsilon=1e-10):
    """提取 3 个频域特征"""
    # 1. 计算 FFT
    n = len(x)
    fft_val = np.fft.fft(x)
    fft_amp = np.abs(fft_val[:n // 2])  # 取一半
    fft_freq = np.fft.fftfreq(n, 1 / fs)[:n // 2]

    # 归一化频谱能量
    P = fft_amp ** 2
    total_power = np.sum(P) + epsilon
    prob = P / total_power

    # 2. 重心频率 (Mean Frequency)
    fc = np.sum(fft_freq * prob)

    # 3. 均方根频率 (RMS Frequency)
    rmsf = np.sqrt(np.sum((fft_freq ** 2) * prob))

    # 4. 频率标准差 (Root Variance Frequency)
    rvf = np.sqrt(np.sum(((fft_freq - fc) ** 2) * prob))

    return [fc, rmsf, rvf]


def calculate_time_freq_features(x):
    """提取 8 个小波包能量特征 (3层分解)"""
    # 使用 db4 小波进行 3 层分解
    wp = pywt.WaveletPacket(data=x, wavelet='db4', mode='symmetric', maxlevel=3)

    # 获取第 3 层的所有节点 (共 2^3 = 8 个)
    # 节点命名顺序: 'aaa', 'aad', ... (a=approx, d=detail)
    # 我们按自然顺序获取它们的能量
    energy_features = []
    total_energy = 0

    # 获取第3层所有节点的路径名
    nodes = [node.path for node in wp.get_level(3, 'natural')]

    for node_path in nodes:
        node_data = wp[node_path].data
        energy = np.sum(node_data ** 2)
        energy_features.append(energy)
        total_energy += energy

    # 归一化能量 (能量占比)
    if total_energy > 1e-10:
        energy_features = [e / total_energy for e in energy_features]
    else:
        energy_features = [0.0] * 8

    return energy_features


def extract_all_features(x, fs):
    """汇总所有特征"""
    f_time = calculate_time_features(x)
    f_freq = calculate_freq_features(x, fs)
    f_tf = calculate_time_freq_features(x)
    return f_time + f_freq + f_tf


# --- 3. 数据处理流程 ---

def process_file_to_features(file_name):
    all_window_features = []

    if not os.path.exists(file_name):
        print(f"!! 错误: 未找到文件 {file_name}")
        return None

    print(f"  正在处理: {file_name} ...")
    try:
        df = pd.read_csv(file_name, usecols=RECON_CHANNELS)
        data = df.values

        n_samples = len(data)
        # 滑窗
        for i in range(0, n_samples - WINDOW_SIZE + 1, HOP_SIZE):
            window = data[i: i + WINDOW_SIZE, :]

            # 一个窗口内的所有特征向量
            window_feature_vec = []

            # 遍历 6 个通道
            for ch in range(6):
                sig = window[:, ch]
                # 提取单通道特征 (21个)
                feats = extract_all_features(sig, FS)
                window_feature_vec.extend(feats)

            # window_feature_vec 长度 = 6 * 21 = 126
            all_window_features.append(window_feature_vec)

    except Exception as e:
        print(f"  !! 出错: {e}")
        return None

    return np.array(all_window_features)


# --- 4. 主程序 ---

def main():
    print("=== 开始多域特征提取与异常检测 ===")

    # 1. 构建健康特征集
    print("\n[步骤 1] 提取 Health 特征 (时域 + 频域 + 小波包)...")
    X_health = process_file_to_features(HEALTH_FILE)
    if X_health is None: return
    print(f"  -> Health 特征矩阵形状: {X_health.shape} (窗口数 x 特征数)")

    # 2. 训练孤立森林
    print("\n[步骤 2] 训练孤立森林基线模型...")
    scaler = StandardScaler()
    X_health_scaled = scaler.fit_transform(X_health)

    # n_estimators=200 增加树的数量以适应高维特征
    model = IsolationForest(n_estimators=200, contamination='auto', random_state=42, n_jobs=-1)
    model.fit(X_health_scaled)
    print("  -> 模型训练完成")

    # 3. 计算并保存分数
    print("\n[步骤 3] 生成异常分数...")

    # Health 分数
    scores_health = model.score_samples(X_health_scaled)
    pd.DataFrame(scores_health, columns=['score']).to_csv(OUTPUT_HEALTH_SCORE_FILE, index=False)
    print(f"  -> Health 分数已保存: {OUTPUT_HEALTH_SCORE_FILE}")

    # Fault 分数
    print(f"  正在处理故障文件: {FAULT_FILE} ...")
    X_fault = process_file_to_features(FAULT_FILE)
    if X_fault is not None:
        X_fault_scaled = scaler.transform(X_fault)
        scores_fault = model.score_samples(X_fault_scaled)
        pd.DataFrame(scores_fault, columns=['score']).to_csv(OUTPUT_FAULT_SCORE_FILE, index=False)
        print(f"  -> Fault 分数已保存: {OUTPUT_FAULT_SCORE_FILE}")

    print("\n✅ 所有处理完成。请运行之前的 MATLAB 脚本或 Python 绘图脚本查看 0-1 健康度曲线。")


if __name__ == "__main__":
    main()