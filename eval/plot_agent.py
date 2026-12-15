"""Figures for the SearchAgent record.

  python -m eval.plot_agent figures/

Colors: blue #2a78d6 = our SFT model, orange #eb6834 = our RL model (calibrated reward), magenta #a8327f = untrained
Qwen3-1.7B (function calling), dark gray = DeepSeek (external reference). The blue/orange pair was checked with the
dataviz validator (CVD dE 24.7), magenta with an OKLab/Machado check (min CVD dE 14.4 vs both).
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import PercentFormatter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "figures")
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
BLUE, ORANGE, MAGENTA, DARK = "#2a78d6", "#eb6834", "#a8327f", "#52514e"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
R = lambda *p: os.path.join(ROOT, *p)


def style(ax, title, ylabel="", xlabel=""):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=8)
    ax.set_xlabel(xlabel, color=INK2, fontsize=8.5)
    ax.set_ylabel(ylabel, color=INK2, fontsize=8.5)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for name, s in ax.spines.items():
        s.set_visible(name == "left")
        s.set_color(AXIS)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def dotplot(ax, labels, vals, los, his, colors, fmt="{:.3f}", pct=True):
    ys = list(range(len(labels)))[::-1]
    for y, v, lo, hi, c in zip(ys, vals, los, his, colors):
        if lo is not None:
            ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round", zorder=3)
        ax.scatter([v], [y], s=55, color=c, zorder=4, edgecolor=SURFACE, linewidth=1.2)
        ax.text(1.01, y, fmt.format(v), transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(ys, labels, fontsize=9, color=INK)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    if pct:
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))


# ---------------------------------------------------------------- fig1: architecture
def fig_architecture():
    fig, ax = plt.subplots(figsize=(13.5, 5.0), facecolor=SURFACE)
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0.2, 5.4)
    ax.axis("off")

    def box(x, y, w, h, title, lines, edge=AXIS, fill="#ffffff"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fill, ec=edge, lw=1.3))
        ax.text(x + 0.15, y + h - 0.28, title, fontsize=10.5, color=INK, weight="bold", va="top")
        for i, l in enumerate(lines):
            ax.text(x + 0.15, y + h - 0.68 - 0.33 * i, l, fontsize=8.6, color=INK2, va="top")

    def arrow(x1, y1, x2, y2, label="", dy=0.14):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=MUTED, lw=1.2))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label, fontsize=7.8, color=MUTED, ha="center", va="bottom",
                    linespacing=1.1)

    box(0.2, 3.6, 2.6, 1.7, "入口", ["Web UI（SSE 实时轨迹）", "命令行  python -m agent.run", "评测  eval/run_eval.py"])
    box(3.4, 1.55, 4.0, 3.75, "Agent 运行时", [
        "TagAgent 解析 <google_search> 标签",
        "  使用与训练一致的 token 序列",
        "FCAgent 处理结构化工具调用",
        "  并行执行、调用限额与参数错误反馈",
        "ClarifyingAgent 根据检索结果判断是否追问",
        "超时重试与 API 费用上限",
        "记录每次调用的耗时、token 数与费用",
        "      → JSONL（评测）/ SSE（Web UI）"], edge=BLUE)
    box(8.7, 3.15, 4.7, 2.15, "模型推理服务", [
        "vLLM :8000  ssqa-sft（Qwen3-1.7B）",
        "ssqa-calib 按需加载强化学习 LoRA 权重",
        "vLLM :8001  Qwen3-1.7B（Hermes 工具解析）",
        "DeepSeek API  deepseek-flash（对照）"])
    box(8.7, 0.3, 4.7, 2.35, "MCP 工具服务器（FastMCP）", [
        "streamable HTTP :8765/mcp，也可 stdio",
        "web_search 检索网页并缓存到 SQLite",
        "fetch_page 抓取网页并提取正文",
        "可模拟检索失败与响应超时",
        "GET /stats 提供缓存命中与调用统计"])
    arrow(2.8, 4.45, 3.4, 4.45)
    arrow(7.4, 4.2, 8.7, 4.2, "completions\n/ chat")
    arrow(7.4, 1.9, 8.7, 1.9, "MCP\ncall_tool")
    fig.suptitle("多轮搜索问答系统架构", x=0.01, ha="left", fontsize=12,
                 color=INK)
    save(fig, "fig1_architecture.png")


# ---------------------------------------------------------------- fig2: backbones
def fig_backbones():
    """Main dots: today's live search (ddgs 9.16, 180 s tool timeout) -- the condition every model can be compared in.
    Hollow dots: our two models with the frozen November cache (their queries mostly hit it)."""
    d = pd.read_csv(R("runs", "fair_300.csv")).set_index("run")
    rows = [("我们的 SFT 1.7B（标签格式）", BLUE, "ssqa-sft_ddgs916long_300", "ssqa-sft_t180_300"),
            ("我们的 RL 1.7B（校准奖励）", ORANGE, "ssqa-calib_live_300", "ssqa-calib_t180_300"),
            ("未训练 Qwen3-1.7B", MAGENTA, "qwen3-fc_t180_300", None),
            ("未训练 Qwen3-1.7B + 运行时先搜一次", MAGENTA, "qwen3-fc-forced_t180_300", None),
            ("DeepSeek-flash", DARK, "deepseek-fc_t180_300", None)]
    rows = [r for r in rows if r[2] in d.index]
    labels, colors = [r[0] for r in rows], [r[1] for r in rows]
    live = d.loc[[r[2] for r in rows]]
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 3.9), facecolor=SURFACE, gridspec_kw={"wspace": 0.55})
    style(axes[0], "准确率（95% 区间）")
    dotplot(axes[0], labels, live.acc, live.acc_lo, live.acc_hi, colors)
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows):
        if r[3] and r[3] in d.index:
            axes[0].scatter([d.loc[r[3], "acc"]], [y], s=45, facecolor=SURFACE, edgecolor=r[1], linewidth=1.6, zorder=5)
    axes[0].text(0.0, -0.2, "空心点 = 用 11 月冻结缓存的检索结果", transform=axes[0].transAxes, fontsize=8, color=MUTED)
    style(axes[1], "答错率（越低越好）")
    dotplot(axes[1], labels, live.wrong, [None] * len(rows), [None] * len(rows), colors)
    style(axes[2], "引用的片段 id 真实存在")
    dotplot(axes[2], labels, live.cite_valid, [None] * len(rows), [None] * len(rows), colors, fmt="{:.0%}")
    style(axes[3], "每 100 题的 API 费用（¥）")
    dotplot(axes[3], labels, live.cost_cny_per_100q, [None] * len(rows), [None] * len(rows), colors, fmt="¥{:.2f}",
            pct=False)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.suptitle("同一套运行时与 MCP 工具、同样 300 题、今天的实时检索：未训练的小模型只要\"先搜一次\"就追上了我们训练的模型，"
                 "但不会引用", x=0.01, y=1.05, ha="left", fontsize=12, color=INK)
    save(fig, "fig2_backbones.png")


# ---------------------------------------------------------------- fig3: search environment
def fig_search_env():
    d = pd.read_csv(R("runs", "ddgs_ab.csv"))
    names = {"ssqa-sft_test": "冻结缓存（11 月初的检索结果）", "ssqa-sft_ddgs911_300": "今天实时检索 · ddgs 9.11.4",
             "ssqa-sft_ddgs916_300": "今天实时检索 · ddgs 9.16.1 · 工具超时 30 s",
             "ssqa-sft_ddgs916long_300": "今天实时检索 · ddgs 9.16.1 · 工具超时 180 s"}
    d = d[d.run.isin(names)].copy()
    d["order"] = d.run.map(list(names).index)
    d = d.sort_values("order")
    labels = [names[r] for r in d.run]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.4), facecolor=SURFACE, gridspec_kw={"wspace": 0.5})
    style(axes[0], "准确率（95% 区间）")
    dotplot(axes[0], labels, d.acc, d.acc_lo, d.acc_hi, [BLUE] * len(d))
    style(axes[1], "弃答率（\"Cannot determine\"）")
    dotplot(axes[1], labels, d.abstain, [None] * len(d), [None] * len(d), [BLUE] * len(d))
    style(axes[2], "延迟 p50（秒）")
    dotplot(axes[2], labels, d.latency_p50, [None] * len(d), [None] * len(d), [BLUE] * len(d), fmt="{:.0f}", pct=False)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.suptitle("同一个模型、同样 300 题，只换检索环境：工具的结果质量和速度比 RL 奖励的改动影响大得多",
                 x=0.01, y=1.06, ha="left", fontsize=12, color=INK)
    save(fig, "fig3_search_environment.png")


# ---------------------------------------------------------------- fig4: robustness
def fig_robustness():
    p = R("runs", "robustness_ssqa-sft.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    names = {"ssqa-sft_test": "无故障", "ssqa-sft_fault30_retry0": "30% 搜索失败，不重试",
             "ssqa-sft_fault30_retry2": "30% 搜索失败，自动重试 2 次"}
    d = d[d.run.isin(names)].copy()
    d["order"] = d.run.map(list(names).index)
    d = d.sort_values("order")
    labels = [names[r] for r in d.run]
    fig, axes = plt.subplots(1, 3, figsize=(14, 2.9), facecolor=SURFACE, gridspec_kw={"wspace": 0.45})
    style(axes[0], "准确率（95% 区间）")
    dotplot(axes[0], labels, d.acc, d.acc_lo, d.acc_hi, [BLUE] * len(d))
    from matplotlib.ticker import MultipleLocator
    axes[0].xaxis.set_major_locator(MultipleLocator(0.05))
    style(axes[1], "弃答率")
    dotplot(axes[1], labels, d.abstain, [None] * len(d), [None] * len(d), [BLUE] * len(d))
    axes[1].xaxis.set_major_locator(MultipleLocator(0.02))
    style(axes[2], "每题搜索次数")
    dotplot(axes[2], labels, d.searches, [None] * len(d), [None] * len(d), [BLUE] * len(d), fmt="{:.2f}", pct=False)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.suptitle("工具故障注入（我们的 SFT 模型，300 题）：模型训练时见过失败提示，会换个查询再搜；运行时重试能补回多少",
                 x=0.01, y=1.08, ha="left", fontsize=12, color=INK)
    save(fig, "fig4_robustness.png")


# ---------------------------------------------------------------- fig5: ambiguity detection ROC
def roc(rows, key):
    pts = sorted({r[key] for r in rows} | {-1, 2}, reverse=True)
    P = sum(r["label"] for r in rows)
    N = len(rows) - P
    return [(sum(r[key] >= t and not r["label"] for r in rows) / N, sum(r[key] >= t and r["label"] for r in rows) / P)
            for t in pts]


def fig_ambiguity():
    rows = {r["id"]: r for r in map(json.loads, open(R("data", "ambig_val200.jsonl")))}
    for mode in ("text", "evidence"):
        for l in open(R("runs", f"ambig_val200_{mode}", "results.jsonl")):
            x = json.loads(l)
            rows[x["id"]][f"p_{mode}"] = x.get("probability")
    rep = {(t["subset"], t["detector"]): t for t in json.load(open(R("runs", "ambig_val200_report.json")))}
    fig, ax = plt.subplots(figsize=(6.2, 5.2), facecolor=SURFACE)
    style(ax, "", "歧义题被判为歧义的比例（recall）", "清晰题被误判为歧义的比例（FPR）")
    ax.grid(axis="both", color=GRID, linewidth=0.8)
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls=":")
    for key, name, c in [("vote_score", "只看题面 · IDA 系统提示，4 票", MUTED), ("p_text", "只看题面 · 本项目提示", BLUE),
                         ("p_evidence", "题面 + 一次检索的结果", ORANGE)]:
        R_ = [r for r in rows.values() if r.get(key) is not None]
        pts = roc(R_, key)
        t = rep[("all", key)]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, lw=2 if key != "vote_score" else 1.3,
                ls="-" if key != "vote_score" else "--",
                label=f"{name}  AUC {t['auc']:.3f} [{t['auc_lo']:.2f}, {t['auc_hi']:.2f}]")
    ax.legend(loc="lower right", fontsize=8.3, frameon=False, labelcolor=INK2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_title("AmbigQA val200（100 歧义 + 100 清晰），DeepSeek 判断", loc="left", fontsize=10.5, color=INK)
    fig.suptitle("看到检索结果后，歧义更容易判断，但仍然很弱", x=0.02, y=1.0, ha="left", fontsize=12, color=INK)
    save(fig, "fig5_ambiguity_roc.png")


if __name__ == "__main__":
    for f in (fig_architecture, fig_backbones, fig_search_env, fig_robustness, fig_ambiguity):
        try:
            f()
        except FileNotFoundError as e:
            print("skip", f.__name__, "-", e)
