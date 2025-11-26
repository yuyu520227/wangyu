import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ======== 1) 修改成你的实际路径（到 2agents 这一层文件夹）========
DATA_DIR = Path(r"D:\xwechat_files\wxid_qqwvc01eab9h22_904e\msg\file\2025-09\测试代码\MADDPG\data\2agents")

# ======== 2) 固定的文件名模式（与你的命名一致）========
SEEDS = [0, 7, 42]
FILENAMES = [f"2agent_random{seed}.npy" for seed in SEEDS]

# 读取并转换为“总奖励”序列：shape = (num_seeds, 5000)
series = []
kept_seeds = []
for seed, fname in zip(SEEDS, FILENAMES):
    fpath = DATA_DIR / fname
    arr = np.load(fpath)  # 期望形状 (5000, num_agents)
    if arr.ndim != 2:
        raise ValueError(f"{fname} 形状应为 (5000, num_agents)，实际 {arr.shape}")
    if arr.shape[0] != 5000:
        raise ValueError(f"{fname} 第一维应为 5000，实际 {arr.shape[0]}")
    total_reward = arr.sum(axis=1)  # 对智能体维度求和 -> (5000,)
    series.append(total_reward)
    kept_seeds.append(seed)

mat = np.vstack(series)  # (3, 5000)
mean = mat.mean(axis=0)
std = mat.std(axis=0, ddof=1)
lower, upper = mean - std, mean + std

# 绘图
x = np.arange(len(mean))  # 0..4999（或用 np.arange(1, 5001) 显示 1..5000）
plt.figure(figsize=(9, 5.2), dpi=150)

# 每个种子的曲线（淡色）
for seed, y in zip(kept_seeds, series):
    plt.plot(x, y, linewidth=1, alpha=0.35, label=f"seed {seed}")

# 均值 + 阴影
plt.plot(x, mean, linewidth=2.2, label="mean (3 seeds)")
plt.fill_between(x, lower, upper, alpha=0.2, label="±1 std")

plt.title("2-agent Total Return per Evaluation (mean ± 1 std)")
plt.xlabel("Evaluation step")
plt.ylabel("Total return (sum over 2 agents)")
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.savefig("2agents_total_return_shaded.png")
print("已保存: 2agents_total_return_shaded.png")
plt.show()
