"""Generate 300 DPI publication-grade figures directly from verified analysis outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300


def plot_fig1_architecture() -> None:
    """Clean architectural diagram of M0-M3 closed loop and offline evaluation barrier."""
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F4F7FB", ec="#2B4C7E", lw=1.4, title_color="#1B365D"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.6, title, ha="center", va="top", fontsize=9.3, fontweight="bold", color=title_color)
        if body:
            ax.text(x + w / 2, y + (h - 2.6) / 2, body, ha="center", va="center", fontsize=7.8, color="#222222", linespacing=1.25)

    def arrow(x1, y1, x2, y2, label="", rad=0.0, color="#334155", ls="-", lx_off=0, ly_off=1.0):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=color, lw=1.3, linestyle=ls, connectionstyle=f"arc3,rad={rad}"),
        )
        if label:
            mx, my = (x1 + x2) / 2 + lx_off, (y1 + y2) / 2 + ly_off
            ax.text(mx, my, label, ha="center", va="center", fontsize=7.5, color=color,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))

    # Left: Problem + M0
    box(2, 26, 17, 13, "题面与静态示例", "HumanEval 164题\n经标准答案校验:\n141题含有效公开示例\n(394条); 23题为 NA", fc="#EEF4FA", ec="#2563EB")
    box(2, 5, 17, 13, "M0 初始生成 (T=0)", "温度=0.0, seed=42\n双模型各生成1份\n四组方法严格共享\n同一初始代码起点", fc="#FFF7ED", ec="#D97706", title_color="#92400E")
    arrow(10.5, 25.4, 10.5, 18.6, "仅题面")

    # Middle: Isolated Visible Sandbox + M1/M2/M3
    box(24.5, 31, 21, 9.5, "M1 无反馈自改", "仅读题面与上轮代码\n单次调用: 改写或 NO_CHANGE\n(无沙箱执行, 最多2轮)", fc="#F5F3FF", ec="#7C3AED", title_color="#5B21B6")
    box(24.5, 16, 21, 11.5, "隔离容器执行公开示例", "WSL2 Docker (--network=none)\n只读根文件系统 / 非特权UID\n超时3s强杀; 失败则截断\n首个报错摘要 (<=800字符)", fc="#ECFDF5", ec="#059669", title_color="#065F46")
    box(24.5, 2.5, 21, 10.0, "M2 / M3 反馈修复分支", "M2 (1次/轮): 直接依据报错修复\nM3 (2次/轮): 先反思归因再修复\n★ 等预算对照: M2 R2 vs M3 R1", fc="#EFF6FF", ec="#1D4ED8", title_color="#1E3A8A")

    arrow(19.6, 14.5, 23.9, 35.0, "M1", rad=-0.12, lx_off=-0.5, ly_off=1.5)
    arrow(19.6, 11.5, 23.9, 21.5, "M2/M3", lx_off=-0.2, ly_off=1.5)
    arrow(32.0, 15.4, 32.0, 13.1, "失败摘要", lx_off=-4.5, ly_off=0.0)
    arrow(39.0, 13.1, 39.0, 15.4, "T<=2 复测", lx_off=4.5, ly_off=0.0, color="#1D4ED8")

    # Barrier: Frozen candidates
    ax.plot([51.5, 51.5], [2, 41], color="#DC2626", linestyle="--", linewidth=1.8)
    ax.text(51.5, 42.3, "候选冻结隔离线 (绝不回传隐藏测试)", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#B91C1C",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#DC2626", lw=0.8))

    # Right: Frozen Candidates & Offline Evaluation
    box(56, 23, 18.5, 16, "冻结各轮候选代码", "2模型 × 7评测点/模型:\nM0(R0), M1(R1,R2),\nM2(R1,R2), M3(R1,R2)\n早停样本保留于分母\n并沿用末版候选与成本", fc="#F8FAFC", ec="#475569", title_color="#1E293B")
    arrow(46.1, 35.5, 55.4, 33.0, "冻结", ly_off=1.5)
    arrow(46.1, 21.5, 55.4, 28.5, "公开通过早停/NA", rad=-0.05, ly_off=1.5)
    arrow(46.1, 7.5, 55.4, 25.0, "达轮次上限", rad=0.1, lx_off=1.5, ly_off=-1.5)

    box(79, 25, 19, 14, "离线隐藏测试评测", "1. 原始 HumanEval\n   (Docker隔离, check函数)\n2. 官方 EvalPlus\n   (HumanEval+ Base & Plus)", fc="#FEF2F2", ec="#DC2626", title_color="#991B1B")
    box(79, 4, 19, 15, "定量分析与案例审计", "• 全量/可见/共同修复子集\n• 等调用预算(M2 R2 vs M3 R1)\n• 修复率/退化率/表面修复\n• 真实Trace成功与退化归因", fc="#FFFBEB", ec="#B45309", title_color="#78350F")

    arrow(75.1, 32.0, 78.4, 32.0, "")
    arrow(88.5, 24.4, 88.5, 19.6, "逐题配对")

    fig.savefig(FIG_DIR / "fig1_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_pass_by_round(report: dict) -> None:
    """2-panel Official HumanEval pass rate across rounds T=0, 1, 2 for both models."""
    models = [
        ("nvidia/nemotron-3.5-bolt-e4b", "(a) nvidia/nemotron-3.5-bolt-e4b (通用4B)"),
        ("poolside/laguna-xs-2.1", "(b) poolside/laguna-xs-2.1 (代码专用)"),
    ]
    colors = {"M1": "#7C3AED", "M2": "#1D4ED8", "M3": "#059669"}
    markers = {"M1": "s", "M2": "o", "M3": "^"}
    labels_cn = {
        "M1": "M1 无反馈自改",
        "M2": "M2 执行反馈直接修复",
        "M3": "M3 执行反馈+显式反思",
    }

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), sharey=False)
    rounds = [0, 1, 2]

    for ax, (model, title) in zip(axes, models):
        pts = report["models"][model]["points"]
        m0_rate = pts["M0_R0"]["scopes"]["all_164"]["orig_rate"] * 100.0
        m0_cnt = pts["M0_R0"]["scopes"]["all_164"]["orig_pass"]

        ax.axhline(m0_rate, color="#64748B", linestyle="--", linewidth=1.3, label=f"M0 基线 ({m0_cnt}/164 = {m0_rate:.1f}%)")

        for method in ("M1", "M2", "M3"):
            ys = [
                m0_rate,
                pts[f"{method}_R1"]["scopes"]["all_164"]["orig_rate"] * 100.0,
                pts[f"{method}_R2"]["scopes"]["all_164"]["orig_rate"] * 100.0,
            ]
            cnts = [
                m0_cnt,
                pts[f"{method}_R1"]["scopes"]["all_164"]["orig_pass"],
                pts[f"{method}_R2"]["scopes"]["all_164"]["orig_pass"],
            ]
            ax.plot(rounds, ys, marker=markers[method], linewidth=2.0, markersize=6.5, color=colors[method], label=labels_cn[method])

            # Careful label offsets to avoid overlaps
            for r, y, c in zip(rounds, ys, cnts):
                if r == 0:
                    continue
                dy = 0.7
                if model == "nvidia/nemotron-3.5-bolt-e4b":
                    if method == "M3" and r == 1:
                        dy = 0.8
                    elif method == "M2" and r == 1:
                        dy = -1.35
                    elif method == "M2" and r == 2:
                        dy = 0.75
                    elif method == "M3" and r == 2:
                        dy = -1.35
                    elif method == "M1":
                        dy = -1.35
                else:
                    if method == "M1":
                        dy = -1.1
                    elif method == "M2":
                        dy = -1.05
                    elif method == "M3":
                        dy = 0.6
                ax.text(r, y + dy, f"{y:.1f}%\n({c})", ha="center", va="center", fontsize=7.6, color=colors[method], fontweight="bold")

        ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
        ax.set_xticks(rounds)
        ax.set_xticklabels(["T=0 (M0)", "T=1 (第1轮)", "T=2 (第2轮)"], fontsize=8.5)
        ax.set_ylabel("官方 HumanEval 通过率 (%)" if ax is axes[0] else "", fontsize=9)
        ax.set_xlim(-0.15, 2.25)
        if model == "nvidia/nemotron-3.5-bolt-e4b":
            ax.set_ylim(77.0, 92.2)
        else:
            ax.set_ylim(85.5, 95.5)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="lower right" if model == "nvidia/nemotron-3.5-bolt-e4b" else "lower left", fontsize=7.5, frameon=True, framealpha=0.9)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig2_pass_by_round.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_pareto_cost(report: dict) -> None:
    """2-panel Pass Rate vs Average Incremental Tokens per Task, highlighting M2 R2 vs M3 R1."""
    models = [
        ("nvidia/nemotron-3.5-bolt-e4b", "(a) nvidia/nemotron-3.5-bolt-e4b (N=164)"),
        ("poolside/laguna-xs-2.1", "(b) poolside/laguna-xs-2.1 (N=164)"),
    ]
    colors = {"M0": "#64748B", "M1": "#7C3AED", "M2": "#1D4ED8", "M3": "#059669"}
    markers = {"M0": "D", "M1": "s", "M2": "o", "M3": "^"}

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))

    for ax, (model, title) in zip(axes, models):
        pts = report["models"][model]["points"]
        # M0 anchor
        m0_y = pts["M0_R0"]["scopes"]["all_164"]["orig_rate"] * 100.0
        ax.scatter([0], [m0_y], color=colors["M0"], marker=markers["M0"], s=55, zorder=5, label="M0 初始基线")
        ax.annotate("M0", (0, m0_y), xytext=(10, 4 if model == "poolside/laguna-xs-2.1" else -10), textcoords="offset points", fontsize=8, color=colors["M0"], fontweight="bold")

        for method, label_m in (("M1", "M1 无反馈自改"), ("M2", "M2 直接修复"), ("M3", "M3 显式反思")):
            xs = [0.0]
            ys = [m0_y]
            for r in (1, 2):
                p = pts[f"{method}_R{r}"]
                xs.append(p["cost_all_164"]["avg_inc_tokens_per_task"])
                ys.append(p["scopes"]["all_164"]["orig_rate"] * 100.0)
            ax.plot(xs, ys, marker=markers[method], linewidth=1.8, markersize=6.5, color=colors[method], label=label_m)

            for r in (1, 2):
                x, y = xs[r], ys[r]
                txt = f"{method} R{r}"
                ox, oy = 5, 6
                if model == "nvidia/nemotron-3.5-bolt-e4b":
                    if method == "M2" and r == 1:
                        ox, oy = -38, 3
                    elif method == "M2" and r == 2:
                        ox, oy = 8, 3
                        txt = f"M2 R2 ({pts['M2_R2']['cost_all_164']['inc_calls']}次)"
                    elif method == "M3" and r == 1:
                        ox, oy = 8, -11
                        txt = f"M3 R1 ({pts['M3_R1']['cost_all_164']['inc_calls']}次)"
                    elif method == "M3" and r == 2:
                        ox, oy = 8, -4
                    elif method == "M1" and r == 1:
                        ox, oy = -15, 9
                    elif method == "M1" and r == 2:
                        ox, oy = -28, 8
                else:
                    if method == "M2" and r == 1:
                        ox, oy = -42, -4
                    elif method == "M2" and r == 2:
                        ox, oy = 9, -6
                        txt = f"M2 R2 ({pts['M2_R2']['cost_all_164']['inc_calls']}次)"
                    elif method == "M3" and r == 1:
                        ox, oy = -28, 11
                        txt = f"M3 R1 ({pts['M3_R1']['cost_all_164']['inc_calls']}次)"
                    elif method == "M3" and r == 2:
                        ox, oy = 10, -3
                    elif method == "M1" and r == 1:
                        ox, oy = -15, -14
                    elif method == "M1" and r == 2:
                        ox, oy = -28, 8
                ax.annotate(txt, (x, y), xytext=(ox, oy), textcoords="offset points", fontsize=7.6, color=colors[method], fontweight="bold")

        # Highlight equal-budget pair M2 R2 vs M3 R1 with a dashed connector
        x_m2 = pts["M2_R2"]["cost_all_164"]["avg_inc_tokens_per_task"]
        y_m2 = pts["M2_R2"]["scopes"]["all_164"]["orig_rate"] * 100.0
        x_m3 = pts["M3_R1"]["cost_all_164"]["avg_inc_tokens_per_task"]
        y_m3 = pts["M3_R1"]["scopes"]["all_164"]["orig_rate"] * 100.0
        ax.plot([x_m2, x_m3], [y_m2, y_m3], linestyle=":", color="#DC2626", linewidth=1.4, label="同调用上限对比 (M2 R2 vs M3 R1)")

        ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
        ax.set_xlabel("全量平均每题新增 Token (相对 M0)", fontsize=8.8)
        ax.set_ylabel("官方 HumanEval 通过率 (%)" if ax is axes[0] else "", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="lower right" if model == "nvidia/nemotron-3.5-bolt-e4b" else "center right", fontsize=7.3, frameon=True, framealpha=0.92)
        if model == "nvidia/nemotron-3.5-bolt-e4b":
            ax.set_xlim(-60, 1180)
            ax.set_ylim(78.5, 91.2)
        else:
            ax.set_xlim(-95, 910)
            ax.set_ylim(86.5, 94.5)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig3_pareto_cost.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_transitions_and_plus(report: dict) -> None:
    """2-panel: (a) Outcome transitions vs M0 on R2; (b) EvalPlus Base vs Plus pass rates."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))

    # Panel (a): transitions on all 164 tasks at R2 (showing non-stay_pass counts or full breakdown? Full 164 with broken/zoomed or exact counts on top)
    # Wait: showing only changed+failed (164 - stay_pass) vs full 164: full 164 shows exact proportions, or showing the 3 non-trivial outcomes (Fixed, Regressed, Stay Fail) + Stay Pass on top
    configs = [
        ("nvidia/nemotron-3.5-bolt-e4b", "M1_R2", "Nemotron\nM1 R2"),
        ("nvidia/nemotron-3.5-bolt-e4b", "M2_R2", "Nemotron\nM2 R2"),
        ("nvidia/nemotron-3.5-bolt-e4b", "M3_R2", "Nemotron\nM3 R2"),
        ("poolside/laguna-xs-2.1", "M1_R2", "Laguna\nM1 R2"),
        ("poolside/laguna-xs-2.1", "M2_R2", "Laguna\nM2 R2"),
        ("poolside/laguna-xs-2.1", "M3_R2", "Laguna\nM3 R2"),
    ]
    xs = np.arange(len(configs))
    fixed_v, reg_v, fail_v = [], [], []
    for m, pt_k, _ in configs:
        sc = report["models"][m]["points"][pt_k]["scopes"]["all_164"]
        fixed_v.append(sc["fixed"])
        reg_v.append(sc["regressed"])
        fail_v.append(sc["stay_fail"])

    w = 0.56
    ax1.bar(xs, fixed_v, width=w, color="#10B981", label="成功修复 (M0错→对)")
    ax1.bar(xs, reg_v, width=w, bottom=fixed_v, color="#EF4444", label="改错退化 (M0对→错)")
    bot2 = [f + r for f, r in zip(fixed_v, reg_v)]
    ax1.bar(xs, fail_v, width=w, bottom=bot2, color="#CBD5E1", label="持续失败 (M0错→错)")

    for i, (fx, rg, fl) in enumerate(zip(fixed_v, reg_v, fail_v)):
        if fx > 0:
            ax1.text(i, fx / 2, str(fx), ha="center", va="center", fontsize=8, fontweight="bold", color="white")
        if rg > 0:
            ax1.text(i, fx + rg / 2, str(rg), ha="center", va="center", fontsize=8, fontweight="bold", color="white")
        if fl > 0:
            ax1.text(i, fx + rg + fl / 2, str(fl), ha="center", va="center", fontsize=8, color="#334155")
        net = fx - rg
        ax1.text(i, fx + rg + fl + 1.0, f"净{net:+d}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065F46" if net > 0 else "#B91C1C")

    ax1.axvline(2.5, color="#94A3B8", linestyle="--", linewidth=1.0)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([c[2] for c in configs], fontsize=7.8)
    ax1.set_ylabel("变化与未通过题数 (不含保持正确)", fontsize=8.5)
    ax1.set_title("(a) 相对 M0 状态转移统计 (第2轮末)", fontsize=9.8, fontweight="bold", pad=8)
    ax1.set_ylim(0, 42)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=7.3, frameon=True)

    # Panel (b): EvalPlus Base vs Base+Plus for M0 R0, M1 R2, M2 R2, M3 R2 across both models
    ep_items = [
        ("nvidia/nemotron-3.5-bolt-e4b", "M0_R0", "Nem\nM0"),
        ("nvidia/nemotron-3.5-bolt-e4b", "M1_R2", "Nem\nM1 R2"),
        ("nvidia/nemotron-3.5-bolt-e4b", "M2_R2", "Nem\nM2 R2"),
        ("nvidia/nemotron-3.5-bolt-e4b", "M3_R2", "Nem\nM3 R2"),
        ("poolside/laguna-xs-2.1", "M0_R0", "Lag\nM0"),
        ("poolside/laguna-xs-2.1", "M1_R2", "Lag\nM1 R2"),
        ("poolside/laguna-xs-2.1", "M2_R2", "Lag\nM2 R2"),
        ("poolside/laguna-xs-2.1", "M3_R2", "Lag\nM3 R2"),
    ]
    x2 = np.arange(len(ep_items))
    bw = 0.36
    base_rates = [report["models"][m]["points"][k]["scopes"]["all_164"]["ep_base_rate"] * 100.0 for m, k, _ in ep_items]
    plus_rates = [report["models"][m]["points"][k]["scopes"]["all_164"]["ep_plus_rate"] * 100.0 for m, k, _ in ep_items]

    ax2.bar(x2 - bw / 2, base_rates, width=bw, color="#3B82F6", label="EvalPlus Base")
    ax2.bar(x2 + bw / 2, plus_rates, width=bw, color="#F59E0B", label="EvalPlus Base+Plus")

    for i, (b, p) in enumerate(zip(base_rates, plus_rates)):
        ax2.text(i - bw / 2, b + 0.5, f"{b:.1f}", ha="center", va="bottom", fontsize=6.6, color="#1D4ED8", fontweight="bold")
        ax2.text(i + bw / 2, p + 0.5, f"{p:.1f}", ha="center", va="bottom", fontsize=6.6, color="#B45309", fontweight="bold")

    ax2.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=1.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([it[2] for it in ep_items], fontsize=7.5)
    ax2.set_ylabel("EvalPlus 通过率 (%)", fontsize=8.5)
    ax2.set_title("(b) EvalPlus Base 与 HumanEval+ 扩展对比", fontsize=9.8, fontweight="bold", pad=8)
    ax2.set_ylim(72, 98)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=7.5, frameon=True)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig4_transitions_and_plus.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    report = json.loads((ROOT / "results" / "analysis_report.json").read_text(encoding="utf-8"))
    plot_fig1_architecture()
    plot_fig2_pass_by_round(report)
    plot_fig3_pareto_cost(report)
    plot_fig4_transitions_and_plus(report)
    print("Generated 4 figures in", FIG_DIR)


if __name__ == "__main__":
    main()
