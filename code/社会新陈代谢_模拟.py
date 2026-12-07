# -*- coding: utf-8 -*-
"""
社会新陈代谢：多主体计算机模拟（校准版 v2）
====================================================
对应报告《社会新陈代谢：让人类整体选择持续扩张的第三条路》的可运行版本。

模型口径（示意模型，非真实经济预测）：
- 智能体位置：W 劳动者 / E 企业家 / F 失败恢复期 / K 资本持有者
- 六环节循环：竞争(生产率冲击) -> 淘汰(亏损淘汰+主动退出) -> 流动(进入创业)
              -> 新进入者(新企业) -> 再分配(资本税+新进入者基金) -> 再创新(知识增长)
- 五个维度：资本(税率/累进税) 劳动(工资份额/竞争弹性) 技术(知识扩散)
            知识(数据壁垒/数据信托) 权力(审计/反垄断/前1%财富集中度)
- 12 项机制映射为参数：累进资本税(tax_rate/prog_rate)、反垄断(audit/antitrust)、
  个人破产(bankruptcy)、劳动份额(wage_factor/wage_comp)、数据信托(data_trust/data_block)、
  知识扩散(diffusion)、算法审计(audit)、旋转门(audit 一并代理)、失败保险(insurance)、
  企业更替(q_elim_base 监控)、创新券/技能账户(voucher/conv_friction)、失败经验认证(credential)

运行：python 社会新陈代谢_模拟.py
输出：社会新陈代谢_模拟结果.json（供可视化看板使用）
"""
import json
import math
import os

import numpy as np

W, E, K, F = 0, 1, 2, 3
POS_NAME = {W: "劳动者", E: "企业家", K: "资本持有者", F: "失败恢复期"}


def sigmoid(x):
    x = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def gini(w):
    a = np.sort(w.astype(float))
    n = a.size
    if n == 0 or a.sum() <= 0:
        return 0.0
    g = (2.0 * np.sum(np.arange(1, n + 1) * a)) / (n * a.sum()) - (n + 1.0) / n
    return max(0.0, float(g))


def top1_share(w):
    a = np.sort(w.astype(float))[::-1]
    tot = a.sum()
    if tot <= 0:
        return 0.0
    return float(a[: max(1, int(a.size * 0.01))].sum() / tot)


DEFAULTS = dict(
    N=3000, T=60, seed=42,
    entry_cost=3.0, conv_friction=2.0, exit_cost=4.0,     # 进入壁垒/转换摩擦/退出成本
    data_block=0.40, data_trust=1, diffusion=0.15,        # 数据壁垒/数据信托/知识扩散
    audit=0.5, antitrust=0.5,                             # 算法审计/反垄断(权力维度代理)
    tax_rate=0.15, prog_rate=0.02, tax_threshold=10.0,    # 累进资本收益税
    wage_factor=0.45, wage_comp=0.6,                      # 劳动份额(基数+竞争弹性)
    insurance=0.4, voucher=0.4, bankruptcy=0.6, credential=0.5,  # 失败保险/创新券/破产/失败认证
    inherit=0.20, k_threshold=12.0, init_e_share=0.15,           # 代际继承率/资本化门槛/初始企业池
    q_elim_base=0.30, vol_exit=0.015, shock_sd=0.3,       # 淘汰概率/主动退出/生产率冲击
    gen_span=20, grant_budget=0.10, know_growth=0.012,    # 代际周期/基金预算/知识基础增长
    track_income=False,
)


def run(p_in, quiet=True):
    p = dict(DEFAULTS)
    p.update(p_in)
    rng = np.random.default_rng(p["seed"])
    N, T = p["N"], p["T"]

    w = np.exp(rng.normal(1.0, 0.5, N))     # 初始财富(对数正态)
    skill = rng.normal(0.0, 1.0, N)         # 人力资本
    talent = rng.normal(0.0, 0.7, N)        # 企业家禀赋
    pos = np.full(N, W, dtype=int)
    founder = np.zeros(N, dtype=int)        # 创业次数(连续创业判定)
    timer = np.zeros(N)                     # 失败恢复倒计时(浮点)
    income = np.zeros(N)                    # 当期收入(实验三用)
    # 初始企业池：既有在位者(避免"无企业"退化均衡)
    idx_init = rng.choice(N, size=int(N * p["init_e_share"]), replace=False)
    pos[idx_init] = E
    founder[idx_init] = 1
    w[idx_init] = np.exp(rng.normal(1.5, 0.6, size=idx_init.size))
    pool = 0.0                              # 再分配基金(新进入者基金)
    kt = 0.2                                # 知识存量(0-1)
    prev_entry = 0.10

    period_corrs = []                       # 代际弹性(期内相关系数均值)
    conv_events = []                        # (idx, 转换前收入, 转换时刻) 实验三
    fail_log = []                           # (失败时刻, idx) 恢复率窗口
    discharges = 0
    f_entries = 0

    ts = dict(mobility=[], gini=[], entry=[], exit=[], entry_share=[], exit_share=[],
              recovery3y=[], re_entry3y=[], serial=[], top1=[], h_adj=[], labor=[], kt=[],
              metabolic=[], pool_ratio=[], income_ratio=[], e_out_rel=[], e_share=[])

    for t in range(T):
        income_prev = income.copy()
        prev_pos = pos.copy()

        # ============ 竞争：生产率冲击 ============
        out_all = np.exp(talent + rng.normal(0.0, p["shock_sd"], N))
        e_count = int((pos == E).sum())
        if e_count > 0:
            outE = out_all[pos == E]
            comp = max(0.70, min(1.30, 1.0 + p["wage_comp"] * (prev_entry - 0.10)))
            wage = p["wage_factor"] * float(outE.mean()) * comp
        else:
            wage = p["wage_factor"]

        # ============ 淘汰：亏损淘汰 + 主动退出 ============
        exits_this = 0
        idxE = np.where(pos == E)[0]
        for i in idxE:
            out_i = float(out_all[i])
            profit = out_i - wage
            tax = p["tax_rate"] * max(0.0, profit) + p["prog_rate"] * max(0.0, w[i] - p["tax_threshold"])
            pool += tax
            w[i] += profit - tax
            income[i] = profit
            fail = (profit < 0.0 and rng.random() < p["q_elim_base"]) or rng.random() < p["vol_exit"]
            if fail:
                exits_this += 1
                pos[i] = F
                timer[i] = max(1.0, 3.0 * (1.0 - 0.5 * p["insurance"]))
                loss = p["exit_cost"] * (1.0 - 0.8 * p["insurance"]) * (1.0 - 0.7 * p["bankruptcy"])
                if rng.random() < p["bankruptcy"]:
                    loss *= 0.35
                    discharges += 1
                w[i] = max(0.0, w[i] - loss)
                income[i] = p["insurance"] * 0.6
                f_entries += 1
                fail_log.append((t, i))

        # ============ 资本持有者：资本收益(累进税) ============
        idxK = np.where(pos == K)[0]
        for i in idxK:
            inc = 0.06 * w[i]
            tax = p["tax_rate"] * inc + p["prog_rate"] * max(0.0, w[i] - p["tax_threshold"])
            pool += tax
            w[i] += inc - tax
            income[i] = inc - tax
            # 资本持有者再创业(连续创业渠道之一)
            if rng.random() < 0.01 + 0.04 * p["voucher"]:
                cost = (p["entry_cost"] + p["conv_friction"]) * (1.0 - 0.6 * p["voucher"])
                if w[i] >= cost * 0.5:
                    pos[i] = E
                    founder[i] += 1
                    w[i] -= cost * 0.5

        # ============ 劳动者：工资(净储蓄率25%) ============
        idxW = np.where(pos == W)[0]
        for i in idxW:
            w[i] += 0.25 * wage
            income[i] = 0.25 * wage

        # ============ 失败恢复：退出通道 + 再进入 ============
        idxF = np.where(pos == F)[0]
        for i in idxF:
            timer[i] -= 1
            w[i] += p["insurance"] * 0.6
            income[i] = p["insurance"] * 0.6
            if timer[i] <= 0:
                pos[i] = W
                skill[i] += 0.6 * p["credential"]          # 失败经验认证
                cost = (p["entry_cost"] + p["conv_friction"]) * (1.0 - 0.6 * p["voucher"])
                if rng.random() < sigmoid(0.5 * skill[i] + 1.2 * p["credential"] - 1.0 * p["data_block"]):
                    if w[i] >= cost * 0.5:
                        pos[i] = E
                        founder[i] += 1
                        w[i] -= cost * 0.5

        # ============ 流动/新进入者：创业进入 ============
        cost = (p["entry_cost"] + p["conv_friction"]) * (1.0 - 0.6 * p["voucher"])
        idxW = np.where(pos == W)[0]
        grant_pool = min(pool, p["grant_budget"] * N)
        per_grant = min(cost * 0.5, grant_pool / idxW.size) if idxW.size > 0 else 0.0
        exit_cost_eff = p["exit_cost"] * (1.0 - 0.8 * p["insurance"]) * (1.0 - 0.7 * p["bankruptcy"])
        entries_this = 0
        for i in idxW:
            if w[i] >= cost:
                afford, grant = True, 0.0
            elif w[i] + per_grant >= cost:
                afford, grant = True, per_grant
                pool -= grant
            else:
                afford, grant = False, 0.0
            if afford:
                prob = sigmoid(0.3 - 0.35 * exit_cost_eff + 0.2 * p["voucher"]
                               + 0.7 * skill[i] + 1.0 * kt - 1.6 * p["data_block"]
                               + 0.1 * p["credential"])
                if rng.random() < prob:
                    pos[i] = E
                    founder[i] += 1
                    w[i] = max(0.0, w[i] + grant - cost)
                    entries_this += 1

        # ============ 资本化：E -> K(位置上升) ============
        idxE = np.where(pos == E)[0]
        for i in idxE:
            if w[i] >= p["k_threshold"]:
                pos[i] = K

        # ============ 再分配：数据信托降低数据壁垒 ============
        if p["data_trust"]:
            p["data_block"] = max(0.10, p["data_block"] * 0.90)

        # ============ 代际更替(渐变式, 每期 1/gen_span) ============
        rep_n = max(1, int(N / p["gen_span"]))
        idx_rep = rng.choice(N, size=rep_n, replace=False)
        mean_w = float(w.mean())
        inherit_eff = p["inherit"] * (1.0 - 0.5 * p["tax_rate"])
        period_pairs = []
        for i in idx_rep:
            cw = inherit_eff * w[i] + (1.0 - inherit_eff) * mean_w
            period_pairs.append((float(w[i]), float(cw)))
            w[i] = cw
            skill[i] = 0.4 * skill[i] + 0.6 * rng.normal(0.0, 1.0)
            talent[i] = 0.4 * talent[i] + 0.6 * rng.normal(0.0, 0.7)
            pos[i] = W
            founder[i] = 0
            timer[i] = 0.0
        # 代际弹性：期内"子代财富对父代财富"的回归斜率(平均值)
        if len(period_pairs) >= 20:
            pa = np.array([x[0] for x in period_pairs])
            ch = np.array([x[1] for x in period_pairs])
            if pa.std() > 0:
                slope = float(np.cov(pa, ch)[0, 1] / pa.var())
                period_corrs.append(slope)

        # ============ 再创新：知识增长 ============
        H = top1_share(w)
        H_adj = H * (1.0 - 0.2 * p["antitrust"]) * (1.0 - 0.1 * p["audit"])
        entry_rate = entries_this / max(1, e_count)
        exit_rate = exits_this / max(1, e_count)
        entry_share = entries_this / N
        exit_share = exits_this / N
        kt = min(1.0, kt + 0.004 * (p["diffusion"] / 0.15) + 0.05 * p["diffusion"] * entry_rate
                 + 0.006 * (1.0 - H_adj))
        prev_entry = entry_rate

        # ============ 指标采集 ============
        rec3 = 0.0
        re3 = 0.0
        base3 = 0
        for (tf, i) in fail_log:
            if t - 3 < tf <= t:
                base3 += 1
                if pos[i] != F:
                    rec3 += 1
                if pos[i] == E:
                    re3 += 1
        recovery3y = rec3 / base3 if base3 else 0.0   # 恢复率(脱离失败滞留)
        re_entry3y = re3 / base3 if base3 else 0.0    # 失败再起率(3期内重新创业)
        mob = float((pos != prev_pos).mean())
        e_count_now = int((pos == E).sum())
        serial = float((founder[pos == E] >= 2).mean()) if e_count_now > 0 else 0.0
        if e_count_now > 0:
            labor = wage * e_count_now / max(1e-9, float(out_all[pos == E].sum()))
            e_out_rel = float(out_all[pos == E].mean()) / float(out_all.mean())
        else:
            labor, e_out_rel = 0.0, 1.0
        gdp = float(out_all[pos == E].sum())
        pool_ratio = pool / gdp if gdp > 0 else 0.0

        # 代谢指数：流动/更替节律/失败再起(倒U)/知识/权力
        mob_norm = min(1.0, mob / 0.08)
        turn = entry_share + exit_share
        if turn < 0.03:
            turn_norm = max(0.0, 1.0 - (0.03 - turn) / 0.03)     # 更替过慢(僵尸化)
        elif turn <= 0.08:
            turn_norm = 1.0                                        # 健康节律带
        else:
            turn_norm = max(0.0, 1.0 - (turn - 0.08) / 0.02)      # 更替过快(震荡)
        if re_entry3y < 0.15:
            rec_norm = re_entry3y / 0.15                           # 再起不足(失败代价过高)
        elif re_entry3y <= 0.40:
            rec_norm = 1.0                                         # 最优区间(报告15-40%)
        else:
            rec_norm = max(0.0, 1.0 - (re_entry3y - 0.40) / 0.20)  # 再起过滥(质量稀释)
        know_norm = min(1.0, (kt - 0.2) / 0.7)
        pow_norm = 1.0 - min(1.0, H / 0.30)
        metabolic = 0.22 * mob_norm + 0.22 * turn_norm + 0.20 * rec_norm + 0.14 * know_norm + 0.22 * pow_norm

        ts["mobility"].append(mob)
        ts["gini"].append(gini(w))
        ts["entry"].append(entry_rate)
        ts["exit"].append(exit_rate)
        ts["entry_share"].append(entry_share)
        ts["exit_share"].append(exit_share)
        ts["recovery3y"].append(recovery3y)
        ts["re_entry3y"].append(re_entry3y)
        ts["serial"].append(serial)
        ts["top1"].append(H)
        ts["h_adj"].append(H_adj)
        ts["labor"].append(labor)
        ts["kt"].append(kt)
        ts["metabolic"].append(metabolic)
        ts["pool_ratio"].append(pool_ratio)
        ts["e_out_rel"].append(e_out_rel)
        ts["e_share"].append(e_count_now / N)

        # ============ 实验三：转换收入跟踪 ============
        if p["track_income"]:
            for (i, b, tf) in list(conv_events):
                if t - tf == 2:
                    if b > 0:
                        ts["income_ratio"].append(income[i] / b)
                    conv_events.remove((i, b, tf))
            for i in np.where(pos != prev_pos)[0]:
                if (prev_pos[i] == W and pos[i] == E) or (prev_pos[i] == F and pos[i] == W):
                    conv_events.append((int(i), float(income_prev[i]), t))

    # ============ 汇总 ============
    el = float(np.mean(period_corrs)) if period_corrs else 0.0
    L = min(10, T)
    tail = lambda arr: float(np.mean(arr[-L:])) if arr else 0.0
    metab_arr = np.array(ts["metabolic"])
    sum_ = dict(
        mobility=tail(ts["mobility"]), gini=tail(ts["gini"]),
        entry=tail(ts["entry"]), exit=tail(ts["exit"]),
        entry_share=tail(ts["entry_share"]), exit_share=tail(ts["exit_share"]),
        recovery=tail(ts["re_entry3y"]), serial=tail(ts["serial"]),
        top1=tail(ts["top1"]), labor=tail(ts["labor"]),
        metabolic=tail(ts["metabolic"]),
        metabolic_vol=float(metab_arr.std()) if metab_arr.size else 0.0,
        elasticity=el,
        discharge_rate=discharges / max(1, f_entries),
        coverage=p["insurance"], data_block=p["data_block"],
        audit=p["audit"], voucher=p["voucher"],
        income_ratio=float(np.mean(ts["income_ratio"])) if ts["income_ratio"] else 0.0,
        e_share=float((pos == E).mean()),
        e_out_rel=tail(ts["e_out_rel"]),
        kt=float(kt),
    )
    if not quiet:
        print(f"seed={p['seed']} 代谢指数={sum_['metabolic']:.2f}(波动{sum_['metabolic_vol']:.2f}) "
              f"流动率={sum_['mobility']:.3f} 基尼={sum_['gini']:.2f} 前1%={sum_['top1']:.2f} "
              f"进入率(企业口径)={sum_['entry']:.3f} 退出率={sum_['exit']:.3f} "
              f"再起率={sum_['recovery']:.2f} 连续创业={sum_['serial']:.2f} 弹性={el:.2f}")
    return {"series": ts, "sum": sum_}


# ---------------- 场景定义 ----------------
SCENARIOS = {
    "凝固": dict(entry_cost=7.0, conv_friction=5.0, exit_cost=9.0,
                 data_block=0.90, data_trust=0, diffusion=0.04,
                 audit=0.0, antitrust=0.0, tax_rate=0.03, prog_rate=0.002,
                 wage_factor=0.40, wage_comp=0.2,
                 insurance=0.0, voucher=0.0, bankruptcy=0.0, credential=0.0,
                 inherit=0.70, q_elim_base=0.15, vol_exit=0.008,
                 gen_span=30, grant_budget=0.01, seed=11),
    "代谢": dict(seed=12),
    "震荡": dict(entry_cost=2.5, conv_friction=1.2, exit_cost=2.0,
                 data_block=0.15, data_trust=1, diffusion=0.30,
                 audit=0.15, antitrust=0.15, tax_rate=0.22, prog_rate=0.03,
                 wage_factor=0.50, wage_comp=0.8,
                 insurance=0.8, voucher=0.7, bankruptcy=0.9, credential=0.7,
                 inherit=0.50, q_elim_base=0.45, vol_exit=0.025,
                 gen_span=25, grant_budget=0.05, seed=13),
}


def main():
    out = {"meta": {"model": "多主体模拟(示意模型)", "N": 3000, "T": 60,
                    "位置": POS_NAME}}
    print("== 三种社会状态 ==")
    out["scenarios"] = {}
    for name, ov in SCENARIOS.items():
        out["scenarios"][name] = run(ov, quiet=False)

    print("\n== 政策实验(对照 vs 处理) ==")
    base = dict(N=2500, T=50)
    exp1_c = dict(base, insurance=0.0, bankruptcy=0.0, credential=0.0, seed=101)
    exp1_t = dict(base, insurance=0.4, bankruptcy=0.6, credential=0.5, seed=101)
    exp2_c = dict(base, data_block=0.85, data_trust=0, audit=0.0, antitrust=0.0, seed=201)
    exp2_t = dict(base, data_block=0.35, data_trust=1, audit=0.8, antitrust=0.5, seed=201)
    exp3_c = dict(base, conv_friction=4.0, voucher=0.0, seed=301, track_income=True)
    exp3_t = dict(base, conv_friction=1.5, voucher=0.5, seed=301, track_income=True)
    out["experiments"] = {
        "exp1": {"control": run(exp1_c), "treat": run(exp1_t),
                 "criteria": {"serial_ratio": 1.5, "coverage": 0.30, "discharge": 0.50}},
        "exp2": {"control": run(exp2_c), "treat": run(exp2_t),
                 "criteria": {"entry_ratio": 1.2, "data_return": 0.10, "coverage": 0.80}},
        "exp3": {"control": run(exp3_c), "treat": run(exp3_t),
                 "criteria": {"mobility_ratio": 1.3, "income_ratio": 0.90, "voucher": 0.50}},
    }
    for k in ("exp1", "exp2", "exp3"):
        c, t = out["experiments"][k]["control"]["sum"], out["experiments"][k]["treat"]["sum"]
        print(f"{k}: 对照 代谢指数={c['metabolic']:.2f} 处理 代谢指数={t['metabolic']:.2f}")

    print("\n== 命题一：失败再起率与创业活动(倒U, 每点3种子均值) ==")
    xs, vals, recs, entrys = [], [], [], []
    for k in range(11):
        x = round(k / 10.0, 1)
        acc = {"recovery": [], "entry": [], "value": []}
        for sd in (400 + k, 410 + k, 420 + k):
            r = run(dict(N=2000, T=50, seed=sd,
                         insurance=0.9 * x, bankruptcy=0.9 * x, credential=0.6 * x, data_trust=1),
                    quiet=True)
            s = r["sum"]
            acc["recovery"].append(s["recovery"])
            acc["entry"].append(s["entry"])
            acc["value"].append(s["e_share"] * s["e_out_rel"])
        xs.append(x)
        recs.append(float(np.mean(acc["recovery"])))
        entrys.append(float(np.mean(acc["entry"])))
        vals.append(float(np.mean(acc["value"])))
        print(f"x={x:.1f} 恢复率={recs[-1]:.2f} 进入率={entrys[-1]:.3f} 创业价值={vals[-1]:.3f}")
    out["proposition1"] = {"x": xs, "recovery": recs, "entry": entrys, "value": vals}

    print("\n== 命题四：竞争 vs 再分配 对劳动份额的解释力(模型内结构检验) ==")
    r4 = run(dict(seed=12), quiet=True)
    lab = np.array(r4["series"]["labor"])
    ent = np.array(r4["series"]["entry"])
    red = np.array(r4["series"]["pool_ratio"])
    n = len(lab)

    def ols(y, x):
        X = np.column_stack([np.ones(n), x])
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        yhat = X @ beta
        ss_res = float(np.sum((y - yhat) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        return beta, 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    b1, r2c = ols(lab, ent)
    b2, r2r = ols(lab, red)
    out["proposition4"] = {"r2_competition": r2c, "r2_redistribution": r2r,
                           "beta_competition": float(b1[1]), "beta_redistribution": float(b2[1])}
    print(f"竞争项 R²={r2c:.3f} β={b1[1]:.4f} | 再分配项 R²={r2r:.3f} β={b2[1]:.4f}")

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "社会新陈代谢_模拟结果.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print("\n已写入:", path)


if __name__ == "__main__":
    main()
