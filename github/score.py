import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# --- 1. 配置参数 ---
HEALTH_SCORE_FILE = 'health_score.csv'
FAULT_SCORE_FILE = 'Root_score.csv'  # Chipped Surface Miss Root

OUTPUT_HI_HEALTH = 'HI_health.csv'
OUTPUT_HI_FAULT = 'HI_Root.csv'


# --- 2. 核心映射逻辑 ---
def get_sigmoid_params(scores):
    """
    根据您的逻辑计算 Sigmoid 参数:
    1. 中心点 c (HI=0.5) = Mean - 3*Std
    2. 饱和点 (HI≈1.0) = Mean
    """
    mu = np.mean(scores)
    sigma = np.std(scores)

    # 锚点 2: 阈值点 -> 映射为 0.5
    threshold_lower = mu - 3 * sigma
    center = threshold_lower

    # 锚点 1: 均值点 -> 映射为 0.99 (工程上的 1.0)
    # 推导: 1 / (1 + exp(-k * (mu - center))) = 0.99
    # dist = mu - center = 3 * sigma
    # exp(-k * 3sigma) = 1/0.99 - 1 = 0.0101
    # -k * 3sigma = ln(0.0101) ≈ -4.595
    # k = 4.595 / (3 * sigma)

    target_hi_at_mean = 0.99
    dist = mu - center  # 这就是 3*sigma
    k = -np.log(1 / target_hi_at_mean - 1) / dist

    return center, k, mu, threshold_lower


def calculate_hi(score, center, k):
    """
    Sigmoid 映射
    """
    hi = 1 / (1 + np.exp(-k * (score - center)))
    return hi


# --- 3. 主程序 ---
def main():
    # 1. 加载数据
    if not os.path.exists(HEALTH_SCORE_FILE) or not os.path.exists(FAULT_SCORE_FILE):
        print("!! 错误: 找不到分数文件，请先运行上一步的 IF.py")
        return

    df_health = pd.read_csv(HEALTH_SCORE_FILE)
    df_fault = pd.read_csv(FAULT_SCORE_FILE)

    scores_health = df_health['score'].values
    scores_fault = df_fault['score'].values

    print(f"数据加载: Health ({len(scores_health)}), Fault ({len(scores_fault)})")

    # 2. 计算映射参数 (基于健康数据)
    center, k, mu, limit = get_sigmoid_params(scores_health)

    print("\n--- 您的定制映射逻辑 ---")
    print(f"  1. 健康均值 (基准点): {mu:.4f} -> 映射目标 HI ≈ 1.0")
    print(f"  2. 下限阈值 (3-sigma): {limit:.4f} -> 映射目标 HI = 0.5")
    print(f"  -> 计算出的 Sigmoid 中心(c): {center:.4f}")
    print(f"  -> 计算出的 Sigmoid 斜率(k): {k:.4f}")

    # 3. 计算健康度 (Health Index)
    hi_health = calculate_hi(scores_health, center, k)
    hi_fault = calculate_hi(scores_fault, center, k)

    # 4. (可选) 修正: 将超过 1.0 的微小部分截断为 1.0 (让显示更完美)
    # 因为 Sigmoid 是渐进的，如果某些健康样本 > 均值，HI会是 0.99xxxx，这里可以修饰一下
    hi_health = np.clip(hi_health, 0, 1.0)
    hi_fault = np.clip(hi_fault, 0, 1.0)

    # 5. 保存
    pd.DataFrame(hi_health, columns=['HI']).to_csv(OUTPUT_HI_HEALTH, index=False)
    pd.DataFrame(hi_fault, columns=['HI']).to_csv(OUTPUT_HI_FAULT, index=False)

    # 6. 绘图
    plt.figure(figsize=(12, 6))

    # 绘制曲线
    plt.plot(hi_health, label='Health State', color='#2ca02c', linewidth=1.5)
    plt.plot(hi_fault, label='Surface Wear Fault', color='#d62728', linewidth=1.5)

    # 绘制参考线
    plt.axhline(1.0, color='gray', linestyle='--', alpha=0.3)
    plt.axhline(0.5, color='orange', linestyle='--', linewidth=2, label='Warning Limit (3-sigma)')
    plt.axhline(0.0, color='gray', linestyle='--', alpha=0.3)

    # 区域填充
    plt.fill_between(range(len(hi_health)), 0.5, 1.05, color='green', alpha=0.05, label='Healthy Zone')
    plt.fill_between(range(len(hi_health)), -0.05, 0.5, color='red', alpha=0.05, label='Faulty Zone')

    plt.title('Health Index (HI) Evaluation based on Distance from Baseline', fontsize=14)
    plt.xlabel('Window Index', fontsize=12)
    plt.ylabel('Health Index', fontsize=12)
    plt.ylim(-0.05, 1.05)
    plt.legend(loc='lower left')
    plt.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig('HI_distance_based.png')
    print(f"\n✅ 结果图已保存: HI_distance_based.png")


if __name__ == "__main__":
    main()