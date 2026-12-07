"""
加速的极限：饱和模型与物理约束分析
====================================
核心问题：指数加速 Δt∝r^n 在数学上收敛于有限时间奇点，
但物理上不可能达到。何时偏离？极限在哪里？

模型：
1. 纯指数模型：Δt(n) = A·r^n → 有限时间奇点
2. 饱和指数模型：Δt(n) = Δt_min + (A-Δt_min)·r^n → 最终稳定
3. 逻辑斯蒂速率模型：v(n)=v_max/(1+exp(-k(n-n0)))
"""

import numpy as np
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── 1. 文明阶段精细时间线 ────────────────────────────
# (名称, 年份, 类型)
events = [
    ("印刷术",       1440, "info"),
    ("科学革命",     1660, "method"),
    ("工业革命",     1780, "energy"),
    ("电力",         1880, "energy"),
    ("计算机",       1945, "info"),
    ("互联网",       1990, "info"),
    ("深度学习",     2012, "info"),
    ("生成式AI",     2022, "info"),
]

years = np.array([e[1] for e in events])
names = [e[0] for e in events]
intervals = np.diff(years)
n_int = len(intervals)

print("=== 文明阶段结构跃迁间隔 ===")
for i in range(n_int):
    print(f"  {names[i]:8s} → {names[i+1]:8s}: {intervals[i]:4d} 年")

# ── 2. 纯指数模型拟合 ────────────────────────────────
def pure_exp(n, A, r):
    return A * r**n

n_idx = np.arange(1, n_int+1)
popt_pure, pcov_pure = curve_fit(pure_exp, n_idx, intervals, p0=[300, 0.8], maxfev=10000)
A_pure, r_pure = popt_pure
residuals_pure = intervals - pure_exp(n_idx, *popt_pure)
ss_res = np.sum(residuals_pure**2)
ss_tot = np.sum((intervals - np.mean(intervals))**2)
r2_pure = 1 - ss_res/ss_tot

print(f"\n=== 纯指数模型 ===")
print(f"  Δt(n) = {A_pure:.1f} × {r_pure:.4f}^n")
print(f"  R² = {r2_pure:.4f}")
print(f"  每跃迁间隔缩小为原来的 {r_pure*100:.1f}%")

# 有限时间奇点
T_singularity = A_pure / (1 - r_pure)  # 从n=1开始的累计时间
year_singularity = years[0] + T_singularity
print(f"  有限时间奇点: 累计 {T_singularity:.0f} 年 → 约 {year_singularity:.0f} 年")

# ── 3. 饱和指数模型拟合 ──────────────────────────────
def saturated_exp(n, A, r, dt_min):
    return dt_min + (A - dt_min) * r**n

try:
    popt_sat, pcov_sat = curve_fit(saturated_exp, n_idx, intervals,
                                    p0=[300, 0.8, 5], bounds=([0, 0, 0], [1000, 1, 100]),
                                    maxfev=10000)
    A_sat, r_sat, dt_min_sat = popt_sat
    residuals_sat = intervals - saturated_exp(n_idx, *popt_sat)
    ss_res_sat = np.sum(residuals_sat**2)
    r2_sat = 1 - ss_res_sat/ss_tot
    print(f"\n=== 饱和指数模型 ===")
    print(f"  Δt(n) = {dt_min_sat:.1f} + ({A_sat:.1f}-{dt_min_sat:.1f}) × {r_sat:.4f}^n")
    print(f"  R² = {r2_sat:.4f}")
    print(f"  极限间隔 Δt_min = {dt_min_sat:.1f} 年")
    print(f"  达到 Δt_min×2 的时间: n = {np.log(dt_min_sat/(A_sat-dt_min_sat))/np.log(r_sat):.1f} 次跃迁后")
except Exception as e:
    print(f"\n饱和模型拟合失败: {e}")
    dt_min_sat = None

# ── 4. 分段加速率分析（加速是否在加速）──────────────
print(f"\n=== 分段加速率 ===")
for start in [0, 2, 4]:
    seg = intervals[start:]
    if len(seg) >= 3:
        n_seg = np.arange(1, len(seg)+1)
        popt_seg, _ = curve_fit(pure_exp, n_seg, seg, p0=[200, 0.8], maxfev=10000)
        print(f"  从{names[start]}起({len(seg)}个间隔): r={popt_seg[1]:.4f}, δ={-np.log10(popt_seg[1]):.3f}")

# ── 5. 物理极限分析 ──────────────────────────────────
print(f"\n=== 物理极限分析 ===")

# Landauer极限
k_B = 1.38e-23  # J/K
T = 300  # K
E_landauer = k_B * T * np.log(2)  # 每比特操作最小能量
print(f"Landauer极限 (300K): {E_landauer:.2e} J/bit")

# 地球太阳能输入
P_earth = 1.74e17  # W
max_ops_earth = P_earth / E_landauer
print(f"地球全部太阳能可支持: {max_ops_earth:.2e} bit/s")

# 人类大脑
brain_flops = 1e16  # FLOPS/s (估计)
print(f"人脑计算: ~{brain_flops:.0e} FLOPS/s")

# 当前超算
supercomputer_flops = 1e18  # FLOPS/s (Frontier ~1.7 exaflops)
print(f"当前顶级超算: ~{supercomputer_flops:.0e} FLOPS/s")

# Bremermann极限
bremermann = 1.36e50  # bit/s/kg (近似)
earth_mass = 5.97e24  # kg
max_ops_earth_mass = bremermann * earth_mass
print(f"Bremermann极限 (整个地球): {max_ops_earth_mass:.2e} bit/s")

# 结构跃迁的最小间隔估计
# 假设一次跃迁需要: 1) 产生新想法(计算) 2) 实现(物质/能源) 3) 传播(信息)
# 纯计算极限: 如果一次跃迁需要10^20次操作，在超算上需要 ~100秒
# 但实现和传播需要时间
print(f"\n结构跃迁最小间隔估计:")
print(f"  纯计算极限 (超算): ~{1e20/supercomputer_flops:.0f} 秒 ≈ {1e20/supercomputer_flops/3.15e7:.1e} 年")
print(f"  纯计算极限 (地球全部物质): ~{1e20/max_ops_earth_mass:.1e} 秒")
print(f"  人类世代极限: ~20-30 年 (教育新一代)")
print(f"  AI迭代极限: ~月-年级 (如果AI能自我改进)")

# ── 6. 外推预测 ──────────────────────────────────────
print(f"\n=== 外推预测 ===")
print(f"纯指数模型预测的未来间隔:")
for n in range(n_int+1, n_int+6):
    dt_pred = pure_exp(n, *popt_pure)
    cum_time = years[0] + np.sum([pure_exp(i, *popt_pure) for i in range(1, n+1)])
    print(f"  第{n}次跃迁: Δt={dt_pred:.1f}年, 约{cum_time:.0f}年")

if dt_min_sat is not None:
    print(f"\n饱和模型预测的未来间隔:")
    for n in range(n_int+1, n_int+8):
        dt_pred = saturated_exp(n, *popt_sat)
        print(f"  第{n}次跃迁: Δt={dt_pred:.1f}年 (极限{dt_min_sat:.1f}年)")

# ── 7. 绘图 ──────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Limits of Acceleration: From Exponential to Saturation\n"
             f"Pure exp: r={r_pure:.3f}, singularity≈{year_singularity:.0f} | "
             f"Saturated: Δt_min={dt_min_sat:.1f}yr, r={r_sat:.3f}" if dt_min_sat else
             f"Limits of Acceleration: Pure exp r={r_pure:.3f}",
             fontsize=12, fontweight="bold")

# (1) 间隔数据 + 模型拟合
ax = axes[0, 0]
ax.scatter(n_idx, intervals, c="crimson", s=80, zorder=5, label="Data", edgecolors="white")
n_fit = np.linspace(1, n_int+5, 100)
ax.plot(n_fit, pure_exp(n_fit, *popt_pure), "b-", linewidth=2,
        label=f"Pure exp (R²={r2_pure:.3f})")
if dt_min_sat is not None:
    ax.plot(n_fit, saturated_exp(n_fit, *popt_sat), "g--", linewidth=2,
            label=f"Saturated (R²={r2_sat:.3f})")
    ax.axhline(dt_min_sat, color="green", linestyle=":", alpha=0.5, label=f"Δt_min={dt_min_sat:.1f}yr")
ax.set_yscale("log")
ax.set_xlabel("Transition number n")
ax.set_ylabel("Interval Δt (years)")
ax.set_title("(1) Model Fitting: Pure vs Saturated Exponential")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# (2) 累计时间 → 有限时间奇点
ax = axes[0, 1]
cum_times = np.cumsum(intervals)
ax.scatter(cum_times, n_idx, c="crimson", s=80, zorder=5, label="Data", edgecolors="white")
# 纯指数模型的累计时间
n_fine = np.arange(1, 30)
cum_pure = np.array([np.sum([pure_exp(i, *popt_pure) for i in range(1, n+1)]) for n in n_fine])
ax.plot(cum_pure, n_fine, "b-", linewidth=2, label="Pure exp model")
ax.axvline(T_singularity, color="red", linestyle="--", linewidth=2,
           label=f"Singularity at {year_singularity:.0f}")
if dt_min_sat is not None:
    cum_sat = np.array([np.sum([saturated_exp(i, *popt_sat) for i in range(1, n+1)]) for n in n_fine])
    ax.plot(cum_sat, n_fine, "g--", linewidth=2, label="Saturated model")
ax.set_xlabel("Cumulative time (years since 1440)")
ax.set_ylabel("Transition number n")
ax.set_title("(2) Cumulative Time: Finite-Time Singularity")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# (3) 加速率变化（滚动窗口）
ax = axes[1, 0]
window = 3
rates = []
rate_centers = []
for i in range(len(intervals) - window + 1):
    seg = intervals[i:i+window]
    n_seg = np.arange(1, len(seg)+1)
    try:
        popt, _ = curve_fit(pure_exp, n_seg, seg, p0=[200, 0.8], maxfev=10000)
        rates.append(-np.log10(popt[1]))
        rate_centers.append(i + window/2)
    except:
        pass
ax.plot(rate_centers, rates, "o-", color="purple", linewidth=2, markersize=8)
ax.axhline(0, color="gray", linestyle=":", alpha=0.5)
ax.set_xlabel("Transition window center")
ax.set_ylabel("Acceleration rate δ = -log₁₀(r)")
ax.set_title("(3) Acceleration Rate Over Time (3-point rolling)")
ax.grid(True, alpha=0.3)

# (4) 物理极限对比
ax = axes[1, 1]
limits = {
    "Human\ngeneration": 25,
    "AI iteration\n(monthly)": 1/12,
    "Supercomputer\n(1e20 ops)": 1e20/1e18/3.15e7,
    "Earth solar\n(Landauer)": 1e20/max_ops_earth/3.15e7,
    "Bremermann\n(1kg)": 1e20/1.36e50/3.15e7,
}
colors = ["#e74c3c", "#f39c12", "#3498db", "#2ecc71", "#9b59b6"]
y_pos = np.arange(len(limits))
ax.barh(y_pos, list(limits.values()), color=colors, alpha=0.8, edgecolor="white")
ax.set_yticks(y_pos)
ax.set_yticklabels(list(limits.keys()), fontsize=8)
ax.set_xscale("log")
ax.set_xlabel("Minimum interval (years)")
ax.set_title("(4) Physical Limits on Transition Interval")
ax.axvline(dt_min_sat if dt_min_sat else 5, color="red", linestyle="--",
           label=f"Fitted Δt_min={dt_min_sat:.1f}yr" if dt_min_sat else "")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3, axis="x")

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("acceleration_limits.png", dpi=150, bbox_inches="tight")
print("\n图表已保存到 acceleration_limits.png")

# ── 8. 结论 ──────────────────────────────────────────
print(f"\n{'='*70}")
print("结论")
print(f"{'='*70}")
print(f"1. 纯指数模型: r={r_pure:.4f}, 奇点≈{year_singularity:.0f}年")
print(f"   → 如果加速持续，所有未来跃迁将在{year_singularity-2026:.0f}年内完成")
print(f"   → 这在物理上不可能，说明纯指数模型必然在某点失效")

if dt_min_sat is not None:
    print(f"\n2. 饱和模型: Δt_min={dt_min_sat:.1f}年, r={r_sat:.4f}")
    print(f"   → 极限间隔约{dt_min_sat:.0f}年，接近'AI月级迭代'的尺度")
    print(f"   → 这意味着加速将在AI主导创新后趋于饱和")

print(f"\n3. 物理极限:")
print(f"   - 人类世代: ~25年 (当前已突破，因为AI辅助)")
print(f"   - AI迭代: ~月级 (如果AI能自我改进)")
print(f"   - 计算极限: 远小于1年 (不是瓶颈)")
print(f"   - 真正瓶颈: 能源、物质重组、物理实现速度")

print(f"\n4. 对彭飞扬理论的意义:")
print(f"   - '演变即存在'预测持续加速，但物理定律设定了上限")
print(f"   - 加速不是永动的，它会在信息处理效率接近物理极限时饱和")
print(f"   - 饱和不等于死亡: Δt_min>0 意味着结构仍在生成，只是速度稳定")
print(f"   - 这与热力学第二定律一致: 局部结构生成有极限，不能永远加速")
print(f"{'='*70}")
