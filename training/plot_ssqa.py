"""Figures for the SearchShortQA record, drawn from the CSVs of export_ssqa.py.

Usage: python plot_ssqa.py <metrics_dir> <figures_dir>
Colors: validated categorical slots (dataviz validate_palette.js, light surface #fcfcfb):
  runs   blue / orange / aqua / yellow  (adjacent CVD >= 9.1; aqua & yellow < 3:1 -> every line is direct-labeled)
  outcome stack  correct blue | abstain aqua | wrong orange | fmtfail violet  (passes; aqua < 3:1 -> in-segment labels)
  search count   ordinal blue ramp 250..650
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

M, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
for path in [
    os.getenv("CJK_FONT_PATH", ""),
    "C:/Windows/Fonts/msyh.ttc",
    "/mnt/c/Windows/Fonts/msyh.ttc",
    "/mnt/c/Windows/Fonts/simhei.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]:
    if os.path.exists(path):
        font_manager.fontManager.addfont(path)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
RUNS = [("orig", "基线：原奖励", "基线", BLUE), ("nosearch", "E1：去掉搜索次数奖励", "E1", ORANGE),
        ("calib", "E2：校准奖励（弃答 > 答错）", "E2", AQUA), ("drgrpo", "E3：原奖励，优势不除组内 std", "E3", YELLOW)]

val = pd.read_csv(f"{M}/val_by_step.csv")
train = pd.read_csv(f"{M}/train_by_step.csv")
ex = pd.read_csv(f"{M}/example_group.csv")
sft = val[val.run == "sft"].iloc[0]


def style(ax, title, ylabel="", xlabel="训练步数 (step)"):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=8)
    ax.set_xlabel(xlabel, color=INK2, fontsize=8.5)
    ax.set_ylabel(ylabel, color=INK2, fontsize=8.5)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for name, s in ax.spines.items():
        s.set_visible(name == "bottom")
        s.set_color(AXIS)


def end_labels(ax, items, gap):
    """Direct labels at line ends, spread vertically so they never overlap. items: (x, y, text)."""
    items = sorted(items, key=lambda t: t[1])
    ys = []
    for _, y, _ in items:
        ys.append(max(y, ys[-1] + gap) if ys else y)
    for (x, y, text), y2 in zip(items, ys):
        ax.annotate(text, (x, y), xytext=(x + 2.5, y2), textcoords="data", va="center", fontsize=8, color=INK2,
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.6) if abs(y2 - y) > gap * 0.3 else None)


# ---- fig1: val200 trajectories of the four runs (small multiples, one measure per panel) -------------------------
panels = [("acc", "准确率（越高越好）", True), ("abstain", "弃答率", True), ("wrong", "自信答错率（越低越好）", True),
          ("searches", "平均搜索次数", False)]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), facecolor=SURFACE)
for ax, (col, title, pct) in zip(axes, panels):
    style(ax, title)
    labels = []
    for run, name, short, c in RUNS:
        v = pd.concat([val[val.run == "sft"], val[val.run == run]]).sort_values("step")
        ax.plot(v.step, v[col], color=c, lw=2, marker="o", ms=5.5, mec=SURFACE, mew=1.5, label=name, zorder=3)
        labels.append((v.step.iloc[-1], v[col].iloc[-1], f"{short} {v[col].iloc[-1]:.0%}" if pct else
                       f"{short} {v[col].iloc[-1]:.2f}"))
    ax.scatter([0], [sft[col]], s=40, color=INK2, zorder=4)
    ax.annotate("SFT", (0, sft[col]), xytext=(-3, 8), textcoords="offset points", fontsize=8, color=INK2, ha="center",
                va="bottom")
    lo, hi = ax.get_ylim()
    end_labels(ax, labels, gap=(hi - lo) * 0.075)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlim(-8, 128)
    if pct:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper left", ncol=4, frameon=False, fontsize=9, labelcolor=INK2, bbox_to_anchor=(0.01, 1.0))
fig.suptitle("验证集 val200（greedy）：四种奖励设计的行为轨迹，step 0 = 共同的 SFT 起点"
             "（200 题单点准确率的 95% 区间约 ±7 个百分点，显著性见配对检验）", x=0.01, y=1.08, ha="left",
             fontsize=11.5, color=INK)
fig.tight_layout()
fig.savefig(f"{OUT}/fig1_val_curves.png", dpi=160, facecolor=SURFACE, bbox_inches="tight")
plt.close(fig)

# ---- fig2: the baseline's Goodhart -- original-reward score flat while accuracy falls; search-count shift ---------
b = pd.concat([val[val.run == "sft"], val[val.run == "orig"]]).sort_values("step")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.3), facecolor=SURFACE, gridspec_kw={"width_ratios": [1, 1]})
style(ax1, "(a) 原奖励得分几乎不变（.591 → .589），但其中准确率部分在下降", "原奖励得分（按分量堆叠）")
x = range(len(b))
comps = [("orig_c_acc", "0.6 × 准确率", BLUE), ("orig_c_format", "0.3 × 格式", ORANGE), ("orig_c_search", "0.1 × 搜索次数", AQUA)]
bottom = [0.0] * len(b)
for col, name, c in comps:
    ax1.bar(x, b[col], bottom=bottom, width=0.62, color=c, edgecolor=SURFACE, linewidth=1.5, label=name, zorder=3)
    for i, (v, bt) in enumerate(zip(b[col], bottom)):
        if v >= 0.04:
            ax1.text(i, bt + v / 2, f"{v:.3f}", ha="center", va="center", fontsize=8,
                     color="#ffffff" if c != AQUA else INK)
    bottom = [bt + v for bt, v in zip(bottom, b[col])]
for i, t in enumerate(bottom):
    ax1.text(i, t + 0.012, f"{t:.3f}", ha="center", va="bottom", fontsize=8.5, color=INK)
ax1.set_xticks(list(x), [f"step {s}" for s in b.step])
ax1.set_ylim(0, 0.72)
ax1.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="upper left", ncol=3)

style(ax2, "(b) 每条回答的搜索次数分布：1 次搜索几乎被训练消灭", "占验证集比例")
bottom = [0.0] * len(b)
for k, c in zip(range(1, 6), RAMP):
    col = f"share_{k}search"
    ax2.bar(x, b[col], bottom=bottom, width=0.62, color=c, edgecolor=SURFACE, linewidth=1.5, label=f"{k} 次",
            zorder=3)
    for i, (v, bt) in enumerate(zip(b[col], bottom)):
        if v >= 0.06:
            ax2.text(i, bt + v / 2, f"{v:.0%}", ha="center", va="center", fontsize=8,
                     color=INK if k <= 2 else "#ffffff")
    bottom = [bt + v for bt, v in zip(bottom, b[col])]
ax2.set_xticks(list(x), [f"step {s}" for s in b.step])
ax2.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax2.set_ylim(0, 1.0)
h, l = ax2.get_legend_handles_labels()
ax2.legend(h[::-1], l[::-1], frameon=False, fontsize=8.5, labelcolor=INK2, loc="center left", bbox_to_anchor=(1.0, 0.5),
           title="搜索次数", title_fontsize=8.5)
fig.tight_layout()
fig.savefig(f"{OUT}/fig2_baseline_goodhart.png", dpi=160, facecolor=SURFACE, bbox_inches="tight")
plt.close(fig)

# ---- fig3: mechanism of the search inflation ----------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.3), facecolor=SURFACE, gridspec_kw={"width_ratios": [0.9, 1.1]})
s0 = int(ex.step.iloc[0])
style(ax1, f"(a) 基线 step {s0} 一个真实的 8 条全对组：得分只差搜索项 0.02", "GRPO 优势（除以组内 std 后）",
      xlabel="组内 8 条轨迹（按搜索次数）")
cols = [BLUE if a >= 0 else BLUE for a in ex.adv_std_norm]
ax1.bar(range(len(ex)), ex.adv_std_norm, width=0.62, color=cols, edgecolor=SURFACE, linewidth=1.5, zorder=3)
ax1.axhline(0, color=AXIS, lw=0.8)
for i, r in ex.iterrows():
    ax1.text(i, r.adv_std_norm + (0.08 if r.adv_std_norm >= 0 else -0.08), f"{r.adv_std_norm:+.2f}", ha="center",
             va="bottom" if r.adv_std_norm >= 0 else "top", fontsize=8, color=INK)
ax1.set_xticks(range(len(ex)), [f"{int(n)} 次\n{s:.2f}" for n, s in zip(ex.searches, ex.score)], fontsize=7.5)
raw = ex.adv_raw
ax1.text(0.03, 0.62, f"组内 std 只有 {ex.score.std():.4f}，除以它把 0.02 的分差放大成 ±1 量级的优势：\n"
                     "只多搜一次，就拿到和\"答对 vs 答错\"同量级的梯度信号。\n"
                     f"不除 std（E3）时，同一组的优势只有 {raw.min():+.3f} / {raw.max():+.3f}。",
         transform=ax1.transAxes, ha="left", va="top", fontsize=8.5, color=INK2, linespacing=1.6)
ax1.set_ylim(-0.9, 3.1)

style(ax2, "(b) 训练 rollout 的平均搜索次数（5 步滑动平均）", "每条轨迹的搜索次数")
labels = []
for run, name, short, c in RUNS:
    t = train[(train.run == run) & (train.step > 0)].sort_values("step")
    y = t.searches.rolling(5, min_periods=1).mean()
    ax2.plot(t.step, y, color=c, lw=2, label=name, zorder=3)
    labels.append((t.step.iloc[-1], y.iloc[-1], f"{short} {y.iloc[-1]:.2f}"))
lo, hi = ax2.get_ylim()
end_labels(ax2, labels, gap=(hi - lo) * 0.06)
ax2.set_xlim(0, 118)
ax2.annotate("基线：搜索项被 std 放大", (57, 3.26), xytext=(66, 3.38), fontsize=8, color=INK2,
             arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.6))
ax2.annotate("E2：先搜满 5 次再弃答", (24, 2.86), xytext=(4, 3.05), fontsize=8, color=INK2,
             arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.6))
ax2.set_ylim(1.25, 3.5)
ax2.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2)
fig.tight_layout()
fig.savefig(f"{OUT}/fig3_search_mechanism.png", dpi=160, facecolor=SURFACE, bbox_inches="tight")
plt.close(fig)

# ---- fig4/fig5: full test set (needs all six evals) ---------------------------------------------------------------
test = pd.read_csv(f"{M}/test_full.csv")
MODELS = [("sft", 0, "SFT 起点"), ("orig", 100, "基线 @100"), ("nosearch", 50, "E1 @50"), ("calib", 50, "E2 @50"),
          ("drgrpo", 50, "E3 @50")]
if len(test[test.source == "ALL"]) < len(MODELS):
    print("full-test evals incomplete -> fig4/fig5 skipped")
    sys.exit(0)

for split, fname, title in [("ALL", "fig4_test_outcomes.png", "测试集 1012 题"),
                            ("heldout812", "fig4b_heldout812_outcomes.png", "测试集中从未用于观察的 812 题")]:
    T = [test[(test.run == r) & (test.step == s) & (test.source == split)].iloc[0] for r, s, _ in MODELS]
    fig, ax = plt.subplots(figsize=(12, 3.9), facecolor=SURFACE)
    style(ax, f"{title}（greedy）：每个模型的回答构成", xlabel="")
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    outcomes = [("acc", "答对", BLUE, "#ffffff"), ("abstain", "弃答", AQUA, INK), ("wrong", "自信答错", ORANGE, "#ffffff"),
                ("fmtfail", "格式失败", VIOLET, "#ffffff")]
    ys = list(range(len(MODELS)))[::-1]
    left = [0.0] * len(MODELS)
    for col, name, c, tc in outcomes:
        vals = [r[col] for r in T]
        ax.barh(ys, vals, left=left, height=0.62, color=c, edgecolor=SURFACE, linewidth=1.5, label=name, zorder=3)
        for y, v, lf in zip(ys, vals, left):
            if v >= 0.05:
                ax.text(lf + v / 2, y, f"{v:.1%}", ha="center", va="center", fontsize=8.5, color=tc)
        left = [lf + v for lf, v in zip(left, vals)]
    for y, r in zip(ys, T):
        ax.text(1.015, y, f"acc {r.acc:.1%} [{r.acc_lo:.1%}, {r.acc_hi:.1%}]   precision {r.precision:.1%}   F {r.F:.3f}",
                va="center", fontsize=8.5, color=INK2, transform=ax.get_yaxis_transform())
    ax.set_yticks(ys, [m[2] for m in MODELS], fontsize=9, color=INK)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4)
    ax.set_title(f"{title}（greedy）：每个模型的回答构成    RL 模型 = SFT + 不合并的 LoRA；方括号 = 准确率 95% Wilson 区间",
                 loc="left", fontsize=10.5, color=INK, pad=34)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{fname}", dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)

T = [test[(test.run == r) & (test.step == s) & (test.source == "ALL")].iloc[0] for r, s, _ in MODELS]
fig, ax = plt.subplots(figsize=(10, 4.2), facecolor=SURFACE)
style(ax, "检索 vs 阅读（测试集 1012）：基线读到了答案也更常答错（命中时准确率 82.3% → 75.6%）", "准确率", xlabel="")
xs = range(len(MODELS))
ax.plot(xs, [r.acc_hit for r in T], color=BLUE, lw=0, marker="o", ms=8, mec=SURFACE, mew=2,
        label="检索命中（工具返回里有标准答案）时的准确率", zorder=3)
ax.plot(xs, [r.acc_miss for r in T], color=ORANGE, lw=0, marker="o", ms=8, mec=SURFACE, mew=2,
        label="检索未命中时的准确率", zorder=3)
for i, r in enumerate(T):
    ax.text(i, r.acc_hit + 0.03, f"{r.acc_hit:.1%}", ha="center", fontsize=8, color=INK2)
    ax.text(i, r.acc_miss - 0.03, f"{r.acc_miss:.1%}", ha="center", va="top", fontsize=8, color=INK2)
ax.set_xticks(list(xs), [f"{m[2]}\n命中率 {r.hit:.1%}" for m, r in zip(MODELS, T)], fontsize=8.5, color=INK)
ax.set_ylim(0, 1.05)
ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="center right")
fig.tight_layout()
fig.savefig(f"{OUT}/fig5_retrieval_vs_reading.png", dpi=160, facecolor=SURFACE)
plt.close(fig)
print("figures written to", OUT)
