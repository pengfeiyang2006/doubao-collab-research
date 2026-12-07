"""
跨尺度结构跃迁标度律的蒙特卡洛不确定性分析
============================================
对每个时间点从其不确定性分布中采样，重新计算 α 和 δ，
给出置信区间，检验结论是否稳健。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(42)

# ── 1. 事件定义：(名称, 距今时间/年, 不确定性±/年, 阶段) ──
# 基于主流科学共识估计
events = [
    # 宇宙学阶段
    ("原子形成",         3.8e5,   1e4,   "cosmic"),
    ("第一代恒星",       1.5e8,   5e7,   "cosmic"),
    ("第一代星系",       3.0e8,   1e8,   "cosmic"),
    ("太阳系形成",       4.6e9,   1e8,   "cosmic"),
    # 生物阶段
    ("生命起源",         3.7e9,   5e8,   "bio"),     # 32-42亿年前
    ("光合作用",         3.5e9,   5e8,   "bio"),     # 30-40亿年前
    ("大氧化事件",       2.4e9,   1e8,   "bio"),
    ("真核生物",         1.8e9,   4e8,   "bio"),     # 14-22亿年前
    ("多细胞真核",       1.6e9,   3e8,   "bio"),     # 13-19亿年前
    ("寒武纪大爆发",     5.41e8,  1e7,   "bio"),
    ("脊椎动物登陆",     3.7e8,   2e7,   "bio"),
    ("哺乳动物",         2.0e8,   2.5e7, "bio"),
    ("灵长类",           6.0e7,   5e6,   "bio"),
    ("智人",             3.0e5,   5e4,   "bio"),
    # 文明阶段
    ("农业革命",         1.0e4,   500,   "civil"),
    ("文字/文明",        5.0e3,   200,   "civil"),
    ("科学革命",         4.0e2,   20,    "civil"),
    ("工业革命",         2.0e2,   10,    "civil"),
    ("计算机",           7.0e1,   5,     "civil"),
    ("互联网",           3.0e1,   3,     "civil"),
    ("深度学习/AI",      1.0e1,   2,     "civil"),
]

names = [e[0] for e in events]
means = np.array([e[1] for e in events])
stds = np.array([e[2] for e in events])
stages = np.array([e[3] for e in events])
n = len(events)

print(f"共 {n} 个事件")
print(f"不确定性最大的事件:")
for i in np.argsort(stds/means)[::-1][:5]:
    print(f"  {names[i]}: {means[i]:.2e} ± {stds[i]:.2e} 年 ({stds[i]/means[i]*100:.0f}%)")

# ── 2. 蒙特卡洛模拟 ──────────────────────────────────
N_SIM = 10000
print(f"\n运行 {N_SIM} 次蒙特卡洛模拟...")

alpha_all = np.zeros(N_SIM)
alpha_cosmic = np.full(N_SIM, np.nan)
alpha_bio = np.full(N_SIM, np.nan)
alpha_civil = np.full(N_SIM, np.nan)
delta_civil = np.full(N_SIM, np.nan)
r2_all = np.zeros(N_SIM)
r2_civil = np.zeros(N_SIM)
next_interval = np.zeros(N_SIM)  # 预测下一次跃迁间隔

for sim in range(N_SIM):
    # 采样：对数正态分布（确保为正，且相对不确定性恒定）
    # 对于不确定性大的，用对数正态；小的用正态近似
    samples = np.zeros(n)
    for i in range(n):
        # 对数正态：均值=mean, 标准差=std
        if stds[i] < means[i] * 0.5:
            # 正态近似，截断为正
            s = np.random.normal(means[i], stds[i])
            samples[i] = max(s, means[i] * 0.1)
        else:
            # 对数正态
            sigma = np.sqrt(np.log(1 + (stds[i]/means[i])**2))
            mu = np.log(means[i]) - sigma**2 / 2
            samples[i] = np.random.lognormal(mu, sigma)

    # 按时间排序（采样后顺序可能变化）
    order = np.argsort(samples)[::-1]  # 距今越久排前面
    sorted_times = samples[order]
    sorted_stages = stages[order]

    # 计算间隔（距今时间的差）
    dt = sorted_times[:-1] - sorted_times[1:]
    dt = dt[dt > 0]  # 确保为正

    if len(dt) < 3:
        continue

    # 全样本标度律
    x = np.log10(dt[:-1])
    y = np.log10(dt[1:])
    valid = np.isfinite(x) & np.isfinite(y)
    if np.sum(valid) >= 3:
        coeffs = np.polyfit(x[valid], y[valid], 1)
        alpha_all[sim] = coeffs[0]
        r = np.corrcoef(x[valid], y[valid])[0, 1]
        r2_all[sim] = r**2

    # 分段标度律
    for stage, arr in [("cosmic", alpha_cosmic), ("bio", alpha_bio), ("civil", alpha_civil)]:
        # 找到该阶段的间隔
        stage_mask = sorted_stages[1:] == stage  # 间隔属于后一个事件的阶段
        if np.sum(stage_mask) >= 3:
            dt_stage = dt[stage_mask]
            if len(dt_stage) >= 3:
                xs = np.log10(dt_stage[:-1])
                ys = np.log10(dt_stage[1:])
                v = np.isfinite(xs) & np.isfinite(ys)
                if np.sum(v) >= 3:
                    c = np.polyfit(xs[v], ys[v], 1)
                    if stage == "cosmic":
                        alpha_cosmic[sim] = c[0]
                    elif stage == "bio":
                        alpha_bio[sim] = c[0]
                    else:
                        alpha_civil[sim] = c[0]

    # 文明阶段指数加速率 δ
    civil_mask = sorted_stages[1:] == "civil"
    if np.sum(civil_mask) >= 3:
        dt_civil = dt[civil_mask]
        if len(dt_civil) >= 3:
            idx_c = np.arange(1, len(dt_civil)+1)
            valid_c = np.isfinite(np.log10(dt_civil))
            if np.sum(valid_c) >= 3:
                c_c = np.polyfit(idx_c[valid_c], np.log10(dt_civil[valid_c]), 1)
                delta_civil[sim] = -c_c[0]  # 正的=加速
                r_c = np.corrcoef(idx_c[valid_c], np.log10(dt_civil[valid_c]))[0, 1]
                r2_civil[sim] = r_c**2

                # 预测下一次跃迁间隔
                last_dt = dt_civil[-1]
                next_interval[sim] = last_dt * 10**(-delta_civil[sim])

# ── 3. 统计结果 ──────────────────────────────────────
def stats(arr, name):
    valid = arr[np.isfinite(arr)]
    if len(valid) == 0:
        print(f"  {name}: no valid samples")
        return
    mean = np.mean(valid)
    std = np.std(valid)
    ci_low = np.percentile(valid, 2.5)
    ci_high = np.percentile(valid, 97.5)
    median = np.median(valid)
    print(f"  {name}:")
    print(f"    均值={mean:.4f}, 中位数={median:.4f}, 标准差={std:.4f}")
    print(f"    95% CI = [{ci_low:.4f}, {ci_high:.4f}]")
    if "alpha" in name:
        print(f"    α<1 的比例 = {np.mean(valid < 1)*100:.1f}%")
        print(f"    α<0.5 的比例 = {np.mean(valid < 0.5)*100:.1f}%")
    if "delta" in name:
        print(f"    δ>0 (加速) 的比例 = {np.mean(valid > 0)*100:.1f}%")
    return mean, std, ci_low, ci_high

print("\n" + "=" * 70)
print("蒙特卡洛不确定性分析结果")
print("=" * 70)

print("\n全样本标度律 α:")
stats(alpha_all, "α_all")

print("\n分段标度律 α:")
stats(alpha_cosmic, "α_cosmic")
stats(alpha_bio, "α_bio")
stats(alpha_civil, "α_civil")

print("\n文明阶段指数加速率 δ:")
stats(delta_civil, "δ_civil")

print(f"\nR²:")
print(f"  全样本: 均值={np.mean(r2_all):.4f}, 中位数={np.median(r2_all):.4f}")
valid_rc = r2_civil[np.isfinite(r2_civil)]
print(f"  文明阶段: 均值={np.mean(valid_rc):.4f}, 中位数={np.median(valid_rc):.4f}")

print("\n下一次结构跃迁间隔预测:")
valid_ni = next_interval[next_interval > 0]
if len(valid_ni) > 0:
    print(f"  均值={np.mean(valid_ni):.0f} 年")
    print(f"  中位数={np.median(valid_ni):.0f} 年")
    print(f"  95% CI = [{np.percentile(valid_ni, 2.5):.0f}, {np.percentile(valid_ni, 97.5):.0f}] 年")
    print(f"  对应年份（从2026年起）: {2026 + np.median(valid_ni):.0f} 年左右")

# ── 4. 绘图 ──────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Monte Carlo Uncertainty Analysis (10,000 simulations)",
             fontsize=14, fontweight="bold")

# (1) 全样本 α 分布
ax = axes[0, 0]
valid = alpha_all[np.isfinite(alpha_all)]
ax.hist(valid, bins=50, color="steelblue", alpha=0.7, edgecolor="white")
ax.axvline(np.median(valid), color="red", linestyle="--", linewidth=2,
           label=f"median={np.median(valid):.3f}")
ax.axvline(1.0, color="black", linestyle=":", linewidth=1.5, label="α=1 (no acceleration)")
ax.axvspan(np.percentile(valid, 2.5), np.percentile(valid, 97.5),
           color="red", alpha=0.1, label="95% CI")
ax.set_xlabel("α (all data)")
ax.set_ylabel("Count")
ax.set_title("(1) Full-sample Scaling Exponent α")
ax.legend(fontsize=8)

# (2) 分段 α 对比
ax = axes[0, 1]
data = []
labels = []
for name, arr in [("Cosmic", alpha_cosmic), ("Bio", alpha_bio), ("Civil", alpha_civil)]:
    v = arr[np.isfinite(arr)]
    if len(v) > 0:
        data.append(v)
        labels.append(name)
bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)
colors = ["steelblue", "seagreen", "crimson"]
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.axhline(1.0, color="black", linestyle=":", linewidth=1.5, label="α=1")
ax.set_ylabel("α")
ax.set_title("(2) α by Phase")
ax.legend()

# (3) 文明阶段 δ 分布
ax = axes[1, 0]
valid_d = delta_civil[np.isfinite(delta_civil)]
ax.hist(valid_d, bins=50, color="crimson", alpha=0.7, edgecolor="white")
ax.axvline(np.median(valid_d), color="black", linestyle="--", linewidth=2,
           label=f"median={np.median(valid_d):.3f}")
ax.axvline(0, color="black", linestyle=":", linewidth=1.5, label="δ=0 (no acceleration)")
ax.axvspan(np.percentile(valid_d, 2.5), np.percentile(valid_d, 97.5),
           color="red", alpha=0.1, label="95% CI")
ax.set_xlabel("δ (civilization phase, per transition)")
ax.set_ylabel("Count")
ax.set_title("(3) Civilization Exponential Acceleration Rate δ")
ax.legend(fontsize=8)

# (4) 下一次跃迁时间预测
ax = axes[1, 1]
valid_ni = next_interval[next_interval > 0]
years = 2026 + valid_ni
ax.hist(years, bins=50, color="purple", alpha=0.7, edgecolor="white")
ax.axvline(np.median(years), color="black", linestyle="--", linewidth=2,
           label=f"median={np.median(years):.0f}")
ax.axvspan(np.percentile(years, 2.5), np.percentile(years, 97.5),
           color="purple", alpha=0.1, label="95% CI")
ax.set_xlabel("Year of next structural transition")
ax.set_ylabel("Count")
ax.set_title("(4) Predicted Year of Next Major Transition")
ax.legend(fontsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("monte_carlo_uncertainty.png", dpi=150, bbox_inches="tight")
print("\n图表已保存到 monte_carlo_uncertainty.png")

# ── 5. 稳健性结论 ────────────────────────────────────
print("\n" + "=" * 70)
print("稳健性结论")
print("=" * 70)
alpha_median = np.median(alpha_all[np.isfinite(alpha_all)])
alpha_ci = [np.percentile(alpha_all[np.isfinite(alpha_all)], 2.5),
            np.percentile(alpha_all[np.isfinite(alpha_all)], 97.5)]
delta_median = np.median(delta_civil[np.isfinite(delta_civil)])
delta_ci = [np.percentile(delta_civil[np.isfinite(delta_civil)], 2.5),
            np.percentile(delta_civil[np.isfinite(delta_civil)], 97.5)]

print(f"1. 全样本 α = {alpha_median:.3f}, 95% CI [{alpha_ci[0]:.3f}, {alpha_ci[1]:.3f}]")
print(f"   整个95%置信区间 {'<' if alpha_ci[1] < 1 else '>='} 1 → "
      f"{'加速结论稳健' if alpha_ci[1] < 1 else '加速结论不稳健（CI跨越1）'}")

print(f"\n2. 文明阶段 δ = {delta_median:.3f}, 95% CI [{delta_ci[0]:.3f}, {delta_ci[1]:.3f}]")
print(f"   整个95%置信区间 {'>' if delta_ci[0] > 0 else '<='} 0 → "
      f"{'加速结论稳健' if delta_ci[0] > 0 else '加速结论不稳健'}")

p_accel = np.mean(alpha_all[np.isfinite(alpha_all)] < 1) * 100
p_civil_accel = np.mean(delta_civil[np.isfinite(delta_civil)] > 0) * 100
print(f"\n3. 在10000次模拟中:")
print(f"   全样本 α<1 的比例: {p_accel:.1f}%")
print(f"   文明阶段 δ>0 的比例: {p_civil_accel:.1f}%")

print(f"\n4. 下一次跃迁: {np.median(years):.0f} 年 (95% CI "
      f"[{np.percentile(years, 2.5):.0f}, {np.percentile(years, 97.5):.0f}])")

print("\n" + "=" * 70)
np.savez("monte_carlo_results.npz",
         alpha_all=alpha_all, alpha_cosmic=alpha_cosmic,
         alpha_bio=alpha_bio, alpha_civil=alpha_civil,
         delta_civil=delta_civil, next_interval=next_interval)
print("数据已保存")
