"""第五章（跨时隙持续 EDF 排队、等变双分支蒸馏与 CRN 反事实微调）全新重设计图体系生成脚本（9 幅）。

严格基于冻结盲测确认数据源（只读，不启动任何本地训练或重评测）：
- docs/figures/data/queued_joint_rl_20261106/confirmation_summary.csv
- docs/figures/data/queued_joint_rl_20261106/confirmation_units.csv
- docs/figures/data/queued_joint_rl_20261106/paired_dsr_effects.csv
- docs/figures/data/queued_joint_rl_20261106/validation_curves.csv
- docs/figures/data/queued_joint_rl_20261106/distill_stage1_kl.csv
- docs/figures/data/queued_joint_rl_20261106/two_stage_reward_curves.csv
- docs/figures/data/queued_joint_rl_20261106/cf0_ablation_summary.csv
- docs/figures/data/queued_joint_rl_20261106/arrival_cohorts.csv
- docs/figures/data/queued_joint_rl_20261106/stage_decision_cost.csv
- docs/figures/data/queued_joint_rl_20261106/peak_queue_evolution_955000.json
- results/chapter5_dynamic_service_20261028/queued_joint_rl_v2_20261106/tandem_approximation_audit.json
- results/chapter5_dynamic_service_20261028/queued_joint_rl_v2_20261106/decomposed_independence_audit.json

输出清单（1:1 物理线宽 146.6 mm = 415.56 pt）：
0. fig5_00_system_closed_loop_workflow
1. fig5_01_burst_tandem_edf
2. fig5_02_equivariant_dual_branch
3. fig5_03_distill_crn_mpc_framework
4. fig5_04_main_confirmation_effects
5. fig5_05_training_counterfactual_coupling
6. fig5_06_cohort_peak_queue_dynamics
7. fig5_07_decision_cost_pareto
8. fig5_08_two_stage_reward_convergence
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from paths import REPO_ROOT as CANONICAL_ROOT  # noqa: E402
from svg_schematic_builder import SchematicCanvas  # noqa: E402
from thesis_figure_style import (  # noqa: E402
    REDESIGN_PALETTE as P,
    TEXTWIDTH_IN,
    add_panel_tag,
    export_redesign_figure,
    setup_redesign_style,
    style_redesign_axis,
)

assert REPO_ROOT == CANONICAL_ROOT

DATA_DIR = REPO_ROOT / "docs" / "figures" / "data" / "queued_joint_rl_20261106"
AUDIT_DIR = REPO_ROOT / "results" / "chapter5_dynamic_service_20261028" / "queued_joint_rl_v2_20261106"
OUT_DIRS = [
    REPO_ROOT / "docs" / "figures",
    REPO_ROOT / "output" / "thesis_figure_redesign_20261112" / "deliverables",
]
QA_DIR = REPO_ROOT / "output" / "thesis_figure_redesign_20261112" / "validation"

SHORT_LABELS = {
    "uncoordinated_init": "初始先验选择器",
    "lower_only_rl": "仅下层 RL",
    "upper_only_rl": "仅上层 RL",
    "decomposed_composed_rl": "单层训练后拼接",
    "decomposed_rl": "去耦冷启动 RL",
    "joint_no_expectation_rl": "无期望冷启动 RL",
    "joint_rl": "联合冷启动 RL",
    "decomposed_distilled": "去耦规划蒸馏",
    "joint_no_expectation_distilled": "无期望规划蒸馏",
    "joint_distilled": "联合规划蒸馏",
    "decomposed_rl_finetuned": "去耦反事实微调",
    "joint_no_expectation_rl_finetuned": "无期望反事实微调",
    "joint_rl_finetuned": "联合反事实微调",
    "quality_amortized": "在线规划基线",
    "prior_top6_mpc": "先验 Top-6 MPC",
    "distilled_top6_mpc": "蒸馏 Top-6 MPC",
    "joint_rl_mpc": "微调 Top-6 MPC",
}

ARM_ORDER_17 = list(SHORT_LABELS.keys())


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _draw_uav_icon(ax: plt.Axes, cx: float, cy: float, scale: float = 1.0, color: str = "#1F2328", zorder: float = 4.5) -> None:
    """Draw a clean multirotor UAV silhouette in top-down/oblique pt coordinates."""
    arm_dx, arm_dy = 7.2 * scale, 2.6 * scale
    ax.plot([cx - arm_dx, cx + arm_dx], [cy + arm_dy, cy - arm_dy], color=color, lw=1.05, zorder=zorder)
    ax.plot([cx - arm_dx, cx + arm_dx], [cy - arm_dy, cy + arm_dy], color=color, lw=1.05, zorder=zorder)
    ax.add_patch(
        FancyBboxPatch(
            (cx - 2.8 * scale, cy - 1.6 * scale),
            5.6 * scale,
            3.2 * scale,
            boxstyle="round,pad=0.6",
            facecolor=color,
            edgecolor="none",
            zorder=zorder + 0.2,
        )
    )
    for rx, ry in (
        (cx - arm_dx, cy - arm_dy),
        (cx + arm_dx, cy - arm_dy),
        (cx - arm_dx, cy + arm_dy),
        (cx + arm_dx, cy + arm_dy),
    ):
        ax.add_patch(
            Ellipse(
                (rx, ry - 0.8 * scale),
                width=5.4 * scale,
                height=1.9 * scale,
                facecolor="#DCEAF7",
                edgecolor=color,
                lw=0.70,
                zorder=zorder + 0.3,
            )
        )


def _draw_mlp_icon(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    stroke: str,
    fill: str,
    node_edge: str,
    with_skip: bool = True,
    zorder: float = 2.8,
) -> None:
    """Draw a compact 3-layer residual MLP icon inside a rounded module card."""
    r = 3.4
    ax.add_patch(
        FancyBboxPatch(
            (x + r, y + r),
            w - 2 * r,
            h - 2 * r,
            boxstyle=f"round,pad={r}",
            facecolor=fill,
            edgecolor=stroke,
            linewidth=0.95,
            zorder=zorder,
        )
    )
    lx = [x + 11.0, x + w * 0.50, x + w - 11.0]
    ly_in = [y + h * 0.27, y + h * 0.52, y + h * 0.77]
    ly_hid = [y + h * 0.20, y + h * 0.41, y + h * 0.62, y + h * 0.83]
    ly_out = [y + h * 0.52]
    for y1 in ly_in:
        for y2 in ly_hid:
            ax.plot([lx[0], lx[1]], [y1, y2], color="#B5C2D1", lw=0.55, zorder=zorder + 0.2)
    for y1 in ly_hid:
        for y2 in ly_out:
            ax.plot([lx[1], lx[2]], [y1, y2], color="#B5C2D1", lw=0.55, zorder=zorder + 0.2)
    if with_skip:
        ts = np.linspace(0.0, 1.0, 25)
        sx = (1 - ts) * lx[0] + ts * lx[2]
        sy = (1 - ts) * ly_in[0] + ts * ly_out[0] - 6.0 * np.sin(np.pi * ts)
        ax.plot(sx, sy, color=stroke, lw=0.75, ls="--", zorder=zorder + 0.3)
    for cx_n, ys in ((lx[0], ly_in), (lx[1], ly_hid), (lx[2], ly_out)):
        for cy_n in ys:
            ax.add_patch(
                Circle((cx_n, cy_n), radius=2.3, facecolor="#FFFFFF", edgecolor=node_edge, lw=0.80, zorder=zorder + 0.5)
            )


def build_fig5_00_system_closed_loop_workflow() -> dict[str, object]:
    """图 5-1（新增）：空地协同跨时隙闭环工作流、三维三频段空间架构与时隙内安全间距修复机理。"""
    c = SchematicCanvas(height_mm=154.0)

    # ==================== Panel (a): Cross-slot closed-loop workflow ====================
    c.panel_tag(4.0, 4.0, "(a)")
    c.pill(
        60.0,
        4.0,
        282.0,
        18.0,
        "开始：初始化 $t=0$、集群位置 $\\mathbf{q}_u(0)$ 与空队列",
        fill="#FFFFFF",
        stroke=P["ink"],
        bold=True,
        fontsize=7.4,
        lw=0.90,
    )

    # Left container: 1. Control Plane
    c.container(
        34.0,
        27.0,
        175.0,
        158.0,
        "1. 控制面（时隙起点 $t$）",
        fill="#F6F9FC",
        stroke="#355C7D",
        lw=0.95,
        title_color="#1F4E79",
        title_size=7.6,
        title_align="center",
    )
    c.box(
        42.0,
        46.0,
        159.0,
        27.5,
        "任务到达与终端等待池",
        "新增突发 ($t<T$) + 等待终端",
        fill="#FFFFFF",
        stroke="#355C7D",
        lw=0.85,
        bold_title=True,
        title_size=7.4,
        sub_size=7.2,
    )
    c.box(
        42.0,
        81.0,
        159.0,
        28.5,
        "覆盖门控：$\\|\\mathbf{w}_i-\\mathbf{q}_u\\|_2\\leq R_c$ ?",
        "圈外：本地等待（达 $d_n$ 记 $E+1$）",
        fill="#FFF8E6",
        stroke="#C68628",
        lw=0.85,
        bold_title=True,
        title_size=7.3,
        sub_size=7.2,
    )
    c.box(
        42.0,
        118.5,
        159.0,
        27.5,
        "首次入圈源锁定与上报",
        "永久锁定来源机 $u_n$，上报宏基站",
        fill="#EBF3FB",
        stroke="#2B6CB0",
        lw=0.85,
        bold_title=True,
        title_size=7.4,
        sub_size=7.2,
    )
    c.box(
        42.0,
        153.5,
        159.0,
        27.0,
        "宏基站集中式联合决策",
        "安全位移 $\\delta_u(t)$ 与锁定节点 $j_n$",
        fill=P["hero_light"],
        stroke=P["hero"],
        lw=0.95,
        bold_title=True,
        title_color=P["hero"],
        title_size=7.4,
        sub_size=7.2,
    )

    c.ortho_arrow([(59.5, 13.0), (23.5, 13.0), (23.5, 55.0), (41.5, 55.0)], color=P["ink"], lw=0.95)
    c.arrow((121.5, 74.0), (121.5, 80.5), color="#355C7D", lw=0.95)
    c.arrow((121.5, 110.0), (121.5, 118.0), color=P["hero"], lw=0.95)
    c.text(131.0, 114.0, "圈内", fontsize=7.2, bold=True, color=P["hero"], ha="left")
    c.arrow((121.5, 146.5), (121.5, 153.0), color=P["hero"], lw=0.95)

    # Right container: 2. Data Plane
    c.container(
        223.0,
        27.0,
        186.5,
        158.0,
        "2. 数据面（时隙内 $[t, t+\\tau]$）",
        fill="#F6FBF8",
        stroke="#2B7A66",
        lw=0.95,
        title_color="#1E6B52",
        title_size=7.6,
        title_align="center",
    )
    c.box(
        231.0,
        46.0,
        170.5,
        27.5,
        "阶段 1：正交三频段 TDMA",
        "上行 $r_{\\mathrm{up}}\\to$ 中继 $B^{\\mathrm{inter}}$ 或回传 $B^{\\mathrm{bh}}$",
        fill="#EAF5F0",
        stroke="#2B7A66",
        lw=0.85,
        bold_title=True,
        title_size=7.4,
        sub_size=7.2,
    )
    c.box(
        231.0,
        81.0,
        170.5,
        28.5,
        "阶段 2：节点先占式 EDF 计算",
        "就绪集 $\\mathcal{C}_j(t')$ 按最早 $d_n$ 独占 $F_j$",
        fill="#E3F4EA",
        stroke=P["success"],
        lw=0.85,
        bold_title=True,
        title_size=7.4,
        sub_size=7.2,
    )
    c.box(
        231.0,
        118.5,
        170.5,
        27.5,
        "硬截止期与断链事件结算",
        "$\\leq d_n$ 完成：$S+1$ $\\mid$ 达 $d_n$：$E+1$",
        fill="#FDF2E6",
        stroke="#C56C28",
        lw=0.85,
        bold_title=True,
        title_size=7.4,
        sub_size=7.2,
    )
    c.box(
        231.0,
        153.5,
        170.5,
        27.0,
        "跨时隙残余工作量结转",
        "保留未完结 $(b_{\\mathrm{up}},\\,b_{\\mathrm{tr}},\\,c_{\\mathrm{rem}})$",
        fill="#EDF2F8",
        stroke="#4A6583",
        lw=0.85,
        bold_title=True,
        title_size=7.4,
        sub_size=7.2,
    )

    c.ortho_arrow([(201.5, 167.0), (216.0, 167.0), (216.0, 59.75), (230.5, 59.75)], color=P["hero"], lw=1.05)
    c.arrow((316.25, 74.0), (316.25, 80.5), color="#2B7A66", lw=0.95)
    c.arrow((316.25, 110.0), (316.25, 118.0), color=P["success"], lw=0.95)
    c.arrow((316.25, 146.5), (316.25, 153.0), color="#4A6583", lw=0.95)

    # Decision diamond & Full-Drain termination
    d_cx, d_cy, d_hw, d_hh = 216.0, 211.0, 108.0, 16.0
    c.ortho_arrow([(316.25, 181.0), (316.25, 189.5), (d_cx, 189.5), (d_cx, d_cy - d_hh - 0.5)], color="#4A6583", lw=0.95)
    c.ax.add_patch(
        Polygon(
            [(d_cx, d_cy - d_hh), (d_cx + d_hw, d_cy), (d_cx, d_cy + d_hh), (d_cx - d_hw, d_cy)],
            closed=True,
            facecolor="#FFF8E5",
            edgecolor="#9C6B21",
            linewidth=0.95,
            zorder=2.5,
        )
    )
    c.text(d_cx, d_cy, "$t+\\tau<T$ 或残余队列 $>0$ ?", fontsize=7.3, bold=True, color=P["ink"])

    c.ortho_arrow([(d_cx - d_hw - 0.5, d_cy), (12.5, d_cy), (12.5, 64.5), (41.5, 64.5)], color=P["hero"], lw=1.0)
    c.text(62.0, d_cy - 7.5, "是 ($t\\leftarrow t+\\tau$)", fontsize=7.3, bold=True, color=P["hero"])

    c.arrow((d_cx, d_cy + d_hh + 0.5), (d_cx, 234.5), color=P["ink"], lw=0.95)
    c.text(d_cx + 9.0, 230.8, "否", fontsize=7.3, bold=True, color=P["ink"], ha="left")
    c.pill(
        92.0,
        235.0,
        248.0,
        18.0,
        "结束：完整排空结算 $\\mathrm{DSR}=S/G=\\alpha\\cdot\\eta$",
        fill="#FFFFFF",
        stroke=P["ink"],
        bold=True,
        fontsize=7.4,
        lw=0.90,
    )

    # ==================== Panel (b): 3D spatial architecture & orthogonal 3-band links ====================
    c.panel_tag(4.0, 260.0, "(b)")

    # Compact two-row semantic legend for Panel (b)
    ly1, ly2 = 266.0, 279.0
    c.ax.add_patch(Circle((27.0, ly1), radius=2.2, facecolor=P["success"], edgecolor="none", zorder=4.0))
    c.text(32.0, ly1, "已覆盖终端", fontsize=7.2, ha="left")
    c.ax.add_patch(Circle((86.0, ly1), radius=2.2, facecolor="#FFFFFF", edgecolor=P["comparator"], lw=0.9, zorder=4.0))
    c.text(91.0, ly1, "等待终端", fontsize=7.2, ha="left")
    c.line((136.0, ly1), (150.0, ly1), color=P["hero"], lw=1.35, ls="-")
    c.text(153.0, ly1, "上行 $B^{\\mathrm{edge}}$", fontsize=7.2, ha="left")

    c.line((25.0, ly2), (39.0, ly2), color=P["distilled"], lw=1.30, ls="--")
    c.text(42.0, ly2, "机间 $B^{\\mathrm{inter}}$", fontsize=7.2, ha="left")
    c.line((112.0, ly2), (126.0, ly2), color="#B8621B", lw=1.30, ls="-.")
    c.text(129.0, ly2, "回传 $B^{\\mathrm{bh}}$", fontsize=7.2, ha="left")

    # Oblique 3D ground plane P(u, v) = P00 + u*(136, 0) + v*(-40, 48)
    p00 = np.array([56.0, 368.0])
    vec_u = np.array([136.0, 0.0])
    vec_v = np.array([-40.0, 48.0])

    def gnd_pt(u: float, v: float) -> tuple[float, float]:
        pt = p00 + u * vec_u + v * vec_v
        return float(pt[0]), float(pt[1])

    outer_quad = [gnd_pt(0, 0), gnd_pt(1, 0), gnd_pt(1, 1), gnd_pt(0, 1)]
    c.ax.add_patch(Polygon(outer_quad, closed=True, facecolor="#F8FAFC", edgecolor=P["ink"], lw=0.95, zorder=1.2))

    inner_quad = [gnd_pt(0.10, 0.10), gnd_pt(0.90, 0.10), gnd_pt(0.90, 0.90), gnd_pt(0.10, 0.90)]
    c.ax.add_patch(Polygon(inner_quad, closed=True, facecolor="none", edgecolor=P["prior"], lw=0.80, ls="--", zorder=1.5))
    c.text(154.0, 378.0, "$\\mathcal{Q}$", fontsize=7.4, color=P["prior"], bold=True)

    # 3D X, Y, Z axes
    c.arrow((56.0, 368.0), (56.0, 302.0), color=P["ink"], lw=0.95, head_len=4.6, head_half_w=2.0)
    c.text(56.0, 294.5, "$Z$", fontsize=7.5, bold=True)
    c.arrow((192.0, 368.0), (208.0, 368.0), color=P["ink"], lw=0.95, head_len=4.6, head_half_w=2.0)
    c.text(213.5, 368.0, "$X$", fontsize=7.5, bold=True)
    c.arrow((16.0, 416.0), (8.5, 425.0), color=P["ink"], lw=0.95, head_len=4.6, head_half_w=2.0)
    c.text(4.5, 429.0, "$Y$", fontsize=7.5, bold=True)
    c.text(86.0, 425.5, "$L_{\\mathrm{area}}$", fontsize=7.4)

    # Coverage ellipses on ground plane
    g1x, g1y = gnd_pt(0.28, 0.62)  # (69.3, 397.8)
    g3x, g3y = gnd_pt(0.76, 0.66)  # (133.0, 399.7)
    c.ax.add_patch(Ellipse((g1x, g1y), width=44.0, height=16.5, facecolor=P["hero_light"], edgecolor=P["hero"], lw=0.85, alpha=0.72, zorder=1.8))
    c.ax.add_patch(Ellipse((g3x, g3y), width=42.0, height=16.0, facecolor=P["hero_light"], edgecolor=P["hero"], lw=0.85, alpha=0.72, zorder=1.8))
    c.line((g3x + 20.5, g3y + 1.0), (173.0, 401.0), color=P["hero"], lw=0.65, ls=":")
    c.text(175.5, 401.0, "$R_c$", fontsize=7.3, color=P["hero"], bold=True, ha="left")

    # Light coverage cone under UAV 1
    u1x, u1y = 69.3, 336.0
    u2x, u2y = 123.0, 321.0
    u3x, u3y = 141.0, 338.0
    c.ax.add_patch(
        Polygon([(u1x, u1y + 2.0), (g1x - 21.5, g1y), (g1x + 21.5, g1y)], closed=True, facecolor=P["hero_light"], edgecolor="none", alpha=0.35, zorder=1.6)
    )

    # Altitude dimension H on left of UAV 1 (label placed above y=368 so clear of ground fill bbox)
    c.line((34.0, u1y), (44.0, u1y), color=P["prior"], lw=0.65, ls=":")
    c.line((34.0, g1y), (46.0, g1y), color=P["prior"], lw=0.65, ls=":")
    c.arrow((37.0, g1y - 1.0), (37.0, u1y + 1.0), color=P["prior"], lw=0.80, head_len=4.0, head_half_w=1.7)
    c.arrow((37.0, u1y + 1.0), (37.0, g1y - 1.0), color=P["prior"], lw=0.80, head_len=4.0, head_half_w=1.7)
    c.text(28.0, 354.0, "$H$", fontsize=7.4, color=P["ink"])

    # Central MBS lattice tower
    gmx, gmy = gnd_pt(0.51, 0.54)  # (103.8, 393.9)
    c.ax.add_patch(
        Polygon([(gmx - 5.2, gmy), (gmx + 5.2, gmy), (gmx + 1.6, gmy - 18.0), (gmx - 1.6, gmy - 18.0)], closed=True, facecolor="#E2E8F0", edgecolor=P["ink"], lw=0.85, zorder=3.0)
    )
    c.ax.add_patch(Circle((gmx, gmy - 19.5), radius=2.1, facecolor="#D97706", edgecolor=P["ink"], lw=0.65, zorder=3.4))
    c.text(gmx, gmy + 8.5, "MBS", fontsize=7.3, bold=True)

    # Ground UEs (covered & uncovered)
    for ux_pt, uy_pt in ((g1x - 7.0, g1y - 1.5), (g1x + 5.5, g1y + 2.0), (g1x + 1.0, g1y - 3.2), (g3x - 5.5, g3y + 1.5), (g3x + 6.0, g3y - 2.0), (g3x + 2.0, g3y + 3.0)):
        c.ax.add_patch(Circle((ux_pt, uy_pt), radius=1.9, facecolor=P["success"], edgecolor="none", zorder=2.6))
    for wx_pt, wy_pt in ((35.0, 409.5), (92.0, 378.5), (156.0, 389.0)):
        c.ax.add_patch(Circle((wx_pt, wy_pt), radius=2.1, facecolor="#FFFFFF", edgecolor=P["comparator"], lw=0.85, zorder=2.6))

    # Three-band wireless links
    c.line((g1x + 5.5, g1y + 2.0), (u1x, u1y + 2.5), color=P["hero"], lw=1.25, ls="-", zorder=2.8)
    c.line((g3x + 6.0, g3y - 2.0), (u3x, u3y + 2.5), color=P["hero"], lw=1.15, ls="-", zorder=2.8)
    c.line((u1x + 3.0, u1y + 2.5), (gmx - 1.0, gmy - 19.0), color="#B8621B", lw=1.20, ls="-.", zorder=2.8)
    c.line((u1x + 8.5, u1y - 1.5), (u2x - 8.5, u2y + 1.5), color=P["distilled"], lw=1.25, ls="--", zorder=2.9)
    c.text(101.0, 315.0, "$d_{uv}\\leq R_s$", fontsize=7.3, color=P["distilled"], bold=True)

    # Minimum spacing d_min >= 2 R_c bar above UAV 1 & UAV 2
    c.arrow((u1x, 303.0), (u2x, 303.0), color=P["crimson"], lw=0.90, head_len=4.2, head_half_w=1.8)
    c.arrow((u2x, 303.0), (u1x, 303.0), color=P["crimson"], lw=0.90, head_len=4.2, head_half_w=1.8)
    c.text(0.5 * (u1x + u2x), 294.5, "$d_{\\min}\\geq 2R_c$", fontsize=7.3, color=P["crimson"], bold=True)

    # UAV icons & motion displacement vector delta_w(t)
    _draw_uav_icon(c.ax, u1x, u1y, scale=0.92, color=P["ink"], zorder=4.2)
    _draw_uav_icon(c.ax, u2x, u2y, scale=0.92, color=P["ink"], zorder=4.2)
    _draw_uav_icon(c.ax, u3x, u3y, scale=0.92, color=P["ink"], zorder=4.2)
    c.text(50.0, u1y - 11.5, "$\\mathbf{q}_u(t)$", fontsize=7.3, bold=True, ha="right")
    c.arrow((u3x + 9.5, u3y - 1.0), (174.0, u3y - 6.5), color=P["hero"], lw=1.15, head_len=4.6, head_half_w=2.0)
    c.ax.add_patch(Circle((177.0, u3y - 7.0), radius=2.6, facecolor="none", edgecolor=P["hero"], lw=0.80, ls="--", zorder=4.0))
    c.text(185.0, u3y - 14.0, "$\\delta_w(t)$", fontsize=7.3, color=P["hero"], bold=True)

    # ==================== Panel (c): Intra-slot safety-spacing evolution & repair ====================
    c.panel_tag(222.0, 260.0, "(c)")
    ax_c = c.fig.add_axes([0.625, 0.078, 0.348, 0.258])
    style_redesign_axis(ax_c, grid="none", box=False)

    prog = np.linspace(0.0, 1.0, 201)
    q1_0 = np.array([200.0, 300.0])
    q2_0 = np.array([404.0, 300.0])
    q1_raw = q1_0 + np.array([14.0, 3.0])
    q2_raw = q2_0 + np.array([-14.0, -3.0])
    mid = 0.5 * (q1_raw + q2_raw)
    uvec = (q2_raw - q1_raw) / np.linalg.norm(q2_raw - q1_raw)
    q1_rep = mid - 100.0 * uvec
    q2_rep = mid + 100.0 * uvec

    d_raw = np.linalg.norm(((1 - prog)[:, None] * q1_0 + prog[:, None] * q1_raw) - ((1 - prog)[:, None] * q2_0 + prog[:, None] * q2_raw), axis=1)
    d_rep = np.linalg.norm(((1 - prog)[:, None] * q1_0 + prog[:, None] * q1_rep) - ((1 - prog)[:, None] * q2_0 + prog[:, None] * q2_rep), axis=1)
    d_hov = np.full_like(prog, float(np.linalg.norm(q2_0 - q1_0)))

    ax_c.set_xlim(0.0, 1.05)
    ax_c.set_ylim(172.0, 210.0)
    ax_c.add_patch(Rectangle((0.0, 172.5), 1.05, 27.5, facecolor="#FADBD8", edgecolor="none", alpha=0.42, zorder=0.5))
    ax_c.plot([0.0, 1.05], [200.0, 200.0], color=P["crimson"], lw=0.95, ls="--", zorder=2.0)
    ax_c.plot(prog, d_raw, color=P["comparator"], lw=1.35, ls="-.", label="原始提案", zorder=3.0)
    ax_c.plot(prog, d_hov, color=P["prior"], lw=1.15, ls=":", label="悬停回退", zorder=3.2)
    ax_c.plot(prog, d_rep, color=P["hero"], lw=1.50, ls="-", label="修复 $\\mathcal{E}(\\cdot)$", zorder=4.0)
    ax_c.scatter([1.0], [d_raw[-1]], s=15, color=P["comparator"], zorder=5.0)
    ax_c.scatter([1.0], [d_rep[-1]], s=15, color=P["hero"], zorder=5.0)

    ax_c.text(0.05, 181.0, "碰撞禁区 $d_{uv}(t')<d_{\\min}$", fontsize=7.2, color=P["crimson"], ha="left", va="center")
    ax_c.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_c.set_xticklabels(["0.0", "0.25", "0.50", "0.75", "1.0"], fontsize=7.2)
    ax_c.set_yticks([200.0, float(d_hov[0])])
    ax_c.set_yticklabels(["$d_{\\min}$", "$d_{uv}(t)$"], fontsize=7.3)
    ax_c.set_xlabel("时隙内归一化进度 $(t'-t)/\\tau$", fontsize=7.5)
    ax_c.set_ylabel("机间水平距离 $d_{uv}(t')$", fontsize=7.5)
    ax_c.legend(
        loc="lower center",
        bbox_to_anchor=(0.48, 1.02),
        ncol=2,
        fontsize=7.2,
        frameon=False,
        handlelength=1.35,
        handletextpad=0.25,
        columnspacing=0.65,
        labelspacing=0.22,
    )

    return c.export(
        "fig5_00_system_closed_loop_workflow",
        repo_root=REPO_ROOT,
        output_dirs=OUT_DIRS,
        qa_dir=QA_DIR,
    )


def build_fig5_01_burst_tandem_edf() -> dict[str, object]:
    """图 5-1：非平稳突发到达剖面、两阶段释放时间先占 EDF 调度与 932 对解析近似审计。"""
    audit = json.loads((AUDIT_DIR / "tandem_approximation_audit.json").read_text(encoding="utf-8"))
    assert int(audit["evaluated_pairs"]) == 932

    setup_redesign_style(8.0)
    fig = plt.figure(figsize=(TEXTWIDTH_IN, 2.74))
    gs = fig.add_gridspec(1, 3, left=0.092, right=0.970, bottom=0.198, top=0.815, wspace=0.40)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel (a): Non-stationary arrival profile lambda(t) over [0, 204] s
    style_redesign_axis(ax_a, grid="none")
    add_panel_tag(ax_a, "(a)", y_offset_pt=16.0)
    ax_a.add_patch(Rectangle((50.0, 0.2), 50.0, 71.0, facecolor="#FDECEC", edgecolor="none", zorder=1))
    ax_a.add_patch(Rectangle((198.0, 0.2), 6.0, 71.0, facecolor=P["dist_light"], edgecolor="none", zorder=1))
    t_pts = [0.0, 50.0, 50.0, 100.0, 100.0, 200.0, 200.0, 204.0]
    lam_pts = [15.0, 15.0, 60.0, 60.0, 15.0, 15.0, 0.0, 0.0]
    ax_a.plot(t_pts, lam_pts, color=P["hero"], lw=1.6, zorder=4)
    ax_a.text(75.0, 63.0, "4倍突发\n60/s", fontsize=7.2, fontweight="bold", color=P["crimson"], ha="center", va="bottom")
    ax_a.text(24.0, 19.5, "15/s", fontsize=7.2, color=P["ink"], ha="center", va="bottom")
    ax_a.text(152.0, 19.5, "恢复 15/s", fontsize=7.2, color=P["ink"], ha="center", va="bottom")
    ax_a.text(196.0, 44.0, "尾排空", fontsize=7.2, color=P["success"], ha="right", va="center")
    ax_a.set_xlim(0.0, 204.0)
    ax_a.set_ylim(0.0, 78.0)
    ax_a.set_xticks([0, 50, 100, 200])
    ax_a.set_yticks([0, 20, 40, 60])
    ax_a.set_xlabel("仿真时刻 $t$ ($\\mathrm{s}$)")
    ax_a.set_ylabel("系统期望到达率 $\\lambda(t)$ ($\\mathrm{s}^{-1}$)")

    # Panel (b): Stage-1 release time + Stage-2 preemptive EDF vs static Lindley false-blocking
    style_redesign_axis(ax_b, grid="none")
    add_panel_tag(ax_b, "(b)", y_offset_pt=16.0)
    # Row y=2.45: Stage 1 communication release
    ax_b.add_patch(Rectangle((0.05, 2.25), 0.18, 0.42, facecolor=P["hero_light"], edgecolor=P["hero"], lw=0.75, zorder=3))
    ax_b.add_patch(Rectangle((0.18, 2.72), 0.14, 0.36, facecolor=P["dist_light"], edgecolor=P["success"], lw=0.75, zorder=3))
    ax_b.text(1.18, 2.66, "释放 $\\tilde{\\varsigma}_{\\mathrm{rel}}$", fontsize=7.2, color=P["ink"], ha="center", va="center")
    # Row y=1.40: Static Lindley false-blocking (r_1 blocks urgent r_2 -> miss!)
    ax_b.add_patch(Rectangle((0.23, 1.22), 0.88, 0.44, facecolor=P["comp_light"], edgecolor=P["comparator"], lw=0.75, zorder=3))
    ax_b.add_patch(Rectangle((1.11, 1.22), 0.36, 0.44, facecolor="#FDECEC", edgecolor=P["crimson"], lw=0.85, zorder=3))
    ax_b.text(0.67, 1.44, "$r_1$", fontsize=7.2, color=P["ink"], ha="center", va="center")
    ax_b.text(1.80, 1.44, "$r_2$ 超时", fontsize=7.2, fontweight="bold", color=P["crimson"], ha="center", va="center")
    # Row y=0.45: Preemptive EDF (r_2 preempts & finishes at 0.68 <= 0.95, r_1 finishes at 1.47 <= 1.65)
    ax_b.add_patch(Rectangle((0.23, 0.25), 0.09, 0.44, facecolor=P["hero_light"], edgecolor=P["hero"], lw=0.75, zorder=3))
    ax_b.add_patch(Rectangle((0.32, 0.25), 0.36, 0.44, facecolor=P["dist_light"], edgecolor=P["success"], lw=0.85, zorder=3))
    ax_b.add_patch(Rectangle((0.68, 0.25), 0.79, 0.44, facecolor=P["hero_light"], edgecolor=P["hero"], lw=0.75, zorder=3))
    ax_b.text(0.50, 0.47, "$r_2$", fontsize=7.2, fontweight="bold", color=P["success"], ha="center", va="center")
    ax_b.text(1.08, 0.47, "$r_1$ 续算", fontsize=7.2, color=P["hero"], ha="center", va="center")
    ax_b.text(1.80, 0.47, "全按时", fontsize=7.2, fontweight="bold", color=P["success"], ha="center", va="center")
    ax_b.set_xlim(0.0, 2.16)
    ax_b.set_ylim(0.0, 3.30)
    ax_b.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_b.set_yticks([0.47, 1.44, 2.60])
    ax_b.set_yticklabels(["先占\nEDF", "静态\n阻塞", "通信\n释放"], fontsize=7.2)
    ax_b.set_xlabel("节点局部时间轴 ($\\mathrm{s}$)")

    # Panel (c): Tandem EDF vs Static Lindley approximation audit (932 pairs)
    style_redesign_axis(ax_c, grid="none")
    add_panel_tag(ax_c, "(c)", y_offset_pt=22.0)
    rel_mae = float(audit["release_time_edf"]["mae"])
    rel_rmse = float(audit["release_time_edf"]["rmse"])
    rel_corr = float(audit["release_time_edf"]["correlation"])
    lin_mae = float(audit["static_single_pass_lindley"]["mae"])
    lin_rmse = float(audit["static_single_pass_lindley"]["rmse"])
    xc = np.arange(2)
    ax_c.bar(xc - 0.17, [rel_mae, rel_rmse], width=0.28, color=P["hero"], edgecolor=P["ink"], lw=0.6, label="释放时间 EDF", zorder=3)
    ax_c.bar(xc + 0.17, [lin_mae, lin_rmse], width=0.28, color=P["border"], edgecolor=P["ink"], lw=0.6, label="静态单遍近似", zorder=3)
    ax_c.text(0 - 0.18, rel_mae + 0.03, f"{rel_mae:.2f}", fontsize=7.2, fontweight="bold", color=P["hero"], ha="center", va="bottom")
    ax_c.text(1 - 0.18, rel_rmse + 0.03, f"{rel_rmse:.2f}", fontsize=7.2, fontweight="bold", color=P["hero"], ha="center", va="bottom")
    ax_c.text(0.50, 0.84, f"932对核验 $r={rel_corr:.4f}$", fontsize=7.2, fontweight="bold", color=P["success"], ha="center", va="top")
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.58, 1.01), ncol=1, fontsize=7.2, frameon=False, labelspacing=0.12, handlelength=1.1)
    ax_c.set_xlim(-0.55, 1.55)
    ax_c.set_ylim(0.0, 0.90)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(["MAE", "RMSE"])
    ax_c.set_yticks([0.0, 0.3, 0.6, 0.9])
    ax_c.set_ylabel("按时完成数预测误差")

    return export_redesign_figure(
        fig,
        "fig5_01_burst_tandem_edf",
        repo_root=REPO_ROOT,
        output_dirs=OUT_DIRS,
        qa_dir=QA_DIR,
        axes=[ax_a, ax_b, ax_c],
    )


def build_fig5_02_equivariant_dual_branch() -> dict[str, object]:
    """图 5-3（复刻升级）：槽置换等变双分支联合策略网络、期望运动反馈与独立价值网络张量架构图。"""
    c = SchematicCanvas(height_mm=86.0)

    def draw_tensor_strip(x0: float, y0: float, n_cells: int, cw: float, ch: float, colors: list[str] | str) -> None:
        for idx in range(n_cells):
            col = colors[idx] if isinstance(colors, list) else colors
            c.ax.add_patch(
                Rectangle(
                    (x0 + idx * (cw + 1.1), y0),
                    cw,
                    ch,
                    facecolor=col,
                    edgecolor="#4A5568",
                    lw=0.45,
                    zorder=3.0,
                )
            )

    # ==================== Container (a): Motion branch & expected feedback ====================
    c.container(
        6.0,
        5.0,
        403.5,
        100.0,
        "(a) 上层条件运动分支与期望物理反馈聚合",
        fill="#FAFBFD",
        stroke=P["border"],
        lw=0.90,
        title_color=P["hero"],
        title_size=7.7,
    )

    # 1. Input feature strips: m_km (16D), a_k (14D), c (14D)
    m_cols = [P["hero"]] * 4 + ["#7B96B2"] * 4
    draw_tensor_strip(18.0, 38.0, 8, 6.2, 6.8, m_cols)
    draw_tensor_strip(18.0, 48.5, 7, 6.2, 6.8, "#5DA59B")
    draw_tensor_strip(18.0, 59.0, 7, 6.2, 6.8, "#8E9AAF")
    c.text(48.0, 76.0, "$\\mathbf{m}_{km}\\;\\;\\mathbf{a}_k\\;\\;\\mathbf{c}$", fontsize=7.4, bold=True)
    c.text(48.0, 88.5, "输入特征 ($44$维)", fontsize=7.3, color=P["ink"])

    c.arrow((78.5, 52.5), (90.0, 52.5), color=P["hero"], lw=1.0)

    # 2. Shared motion scorer g_m (44 -> 48 -> 1)
    _draw_mlp_icon(c.ax, 91.0, 31.0, 52.0, 43.0, stroke=P["hero"], fill=P["hero_light"], node_edge=P["hero"])
    c.text(117.0, 88.5, "共享评分器 $g_m$", fontsize=7.3, color=P["hero"], bold=True)

    # 3. Residual prior addition + softmax_m -> conditional distribution bars p_m(m | s, k)
    c.arrow((143.5, 52.5), (154.5, 52.5), color=P["hero"], lw=0.95)
    c.ax.add_patch(Circle((162.0, 52.5), radius=6.8, facecolor="#FFF8E6", edgecolor="#C68628", lw=0.85, zorder=3.2))
    c.text(162.0, 52.5, "$+$", fontsize=7.5, bold=True, color="#9C6B21")
    c.text(162.0, 88.5, "$\\log p_m^0$", fontsize=7.4, color="#9C6B21")
    c.arrow((162.0, 79.5), (162.0, 60.0), color="#C68628", lw=0.85, head_len=4.2, head_half_w=1.8)

    c.arrow((169.2, 52.5), (199.5, 52.5), color="#C68628", lw=0.95)
    c.text(184.5, 42.5, "$\\operatorname{softmax}_m$", fontsize=7.3, color=P["ink"])

    bar_lens_m = [25.0, 14.0, 20.0, 9.5]
    for r_i, bl in enumerate(bar_lens_m):
        by = 36.0 + r_i * 8.6
        c.ax.add_patch(Rectangle((202.0, by), bl, 5.8, facecolor="#E69F00", edgecolor="#8C5800", lw=0.50, zorder=3.2))
    c.text(215.0, 88.5, "$p_m(m\\mid s,k)$", fontsize=7.3, bold=True)

    # 4. Slice phi_km subset m_km & weighted sum -> C_upper(s, k)
    c.ortho_arrow([(32.0, 36.5), (32.0, 24.5), (263.0, 24.5), (263.0, 34.5)], color=P["hero"], lw=0.85, head_len=4.2, head_half_w=1.8)
    c.text(274.0, 27.5, "$\\boldsymbol{\\phi}_{km}\\subset\\mathbf{m}_{km}$", fontsize=7.3, color=P["hero"], bold=True, ha="left")

    for r_i in range(4):
        by = 36.0 + r_i * 8.6
        c.text(237.5, by + 2.9, "$\\times$", fontsize=7.3, color=P["ink"])
        draw_tensor_strip(246.5, by, 4, 6.2, 5.8, P["hero"] if r_i in (0, 2) else "#6BAED6")

    c.arrow((278.5, 52.5), (294.5, 52.5), color=P["success"], lw=0.95)
    c.ax.add_patch(Circle((303.5, 52.5), radius=8.2, facecolor=P["dist_light"], edgecolor=P["success"], lw=0.85, zorder=3.2))
    c.text(303.5, 52.5, "$\\Sigma_m$", fontsize=7.4, bold=True, color=P["success"])
    c.arrow((312.2, 52.5), (326.5, 52.5), color=P["success"], lw=0.95)

    draw_tensor_strip(328.5, 47.5, 4, 9.2, 9.5, P["distilled"])
    c.text(358.0, 38.5, "期望运动反馈 ($4$维)", fontsize=7.3, color=P["success"], bold=True)
    c.text(353.0, 88.5, "$\\mathbf{C}_{\\mathrm{upper}}(s,k)=\\sum_m p_m\\boldsymbol{\\phi}_{km}$", fontsize=7.3, bold=True)

    # ==================== Inter-branch forward coupling & backward gradient ====================
    # Forward coupling routed cleanly along outer left channel into lower C_upper strip (avoids Row b header!)
    c.ortho_arrow([(392.0, 52.5), (402.0, 52.5), (402.0, 111.5), (11.0, 111.5), (11.0, 168.0), (17.0, 168.0)], color=P["success"], lw=1.15)
    # Backward gradient placed at x=224 (strictly right of Row b header x<=207 and left of x=257)
    c.arrow((224.0, 148.0), (224.0, 96.5), color=P["crimson"], lw=1.05, ls="--")
    c.text(122.0, 121.0, "下层损失梯度回传 $\\partial\\mathcal{L}/\\partial\\mathbf{C}_{\\mathrm{upper}}$", fontsize=7.3, bold=True, color=P["crimson"])

    # ==================== Container (b): Allocation branch, Joint policy & Critic ====================
    c.container(
        6.0,
        130.0,
        403.5,
        108.0,
        "(b) 下层候选分配分支、自回归联合分布与独立价值网络",
        fill="#FAFBFD",
        stroke=P["border"],
        lw=0.90,
        title_color=P["ink"],
        title_size=7.7,
    )

    # 1. Lower allocation features: a_k (14D) + C_upper (4D) + c (14D) = 32D
    draw_tensor_strip(18.0, 154.0, 7, 6.2, 6.8, "#5DA59B")
    draw_tensor_strip(18.0, 164.5, 4, 9.2, 6.8, P["distilled"])
    draw_tensor_strip(18.0, 175.0, 7, 6.2, 6.8, "#8E9AAF")
    c.text(48.0, 190.5, "$\\mathbf{a}_k\\;\\;\\mathbf{C}_{\\mathrm{upper}}\\;\\;\\mathbf{c}$ ($32$维)", fontsize=7.3, bold=True)

    c.arrow((73.5, 168.0), (90.0, 168.0), color=P["hero"], lw=1.0)

    # 2. Shared allocation scorer g_a (32 -> 48 -> 1)
    _draw_mlp_icon(c.ax, 91.0, 148.0, 52.0, 42.0, stroke=P["hero"], fill=P["hero_light"], node_edge=P["hero"])
    c.text(117.0, 198.5, "共享评分器 $g_a$", fontsize=7.3, color=P["hero"], bold=True)

    # 3. Residual prior addition + softmax_k -> p_a(k | s)
    c.arrow((143.5, 168.0), (154.5, 168.0), color=P["hero"], lw=0.95)
    c.ax.add_patch(Circle((162.0, 168.0), radius=6.8, facecolor="#FFF8E6", edgecolor="#C68628", lw=0.85, zorder=3.2))
    c.text(162.0, 168.0, "$+$", fontsize=7.5, bold=True, color="#9C6B21")
    c.text(162.0, 198.5, "$\\log p_a^0$", fontsize=7.4, color="#9C6B21")
    c.arrow((162.0, 191.5), (162.0, 175.5), color="#C68628", lw=0.85, head_len=4.2, head_half_w=1.8)

    c.arrow((169.2, 168.0), (199.5, 168.0), color="#C68628", lw=0.95)
    c.text(184.5, 158.0, "$\\operatorname{softmax}_k$", fontsize=7.3, color=P["ink"])

    bar_lens_a = [16.0, 26.0, 12.0, 19.5]
    for r_i, bl in enumerate(bar_lens_a):
        by = 152.5 + r_i * 8.2
        c.ax.add_patch(Rectangle((202.0, by), bl, 5.5, facecolor="#E69F00", edgecolor="#8C5800", lw=0.50, zorder=3.2))
    c.text(216.0, 194.5, "$p_a(k\\mid s)$", fontsize=7.3, bold=True)

    # 4. Product node & 2D Joint Policy Matrix pi_theta(k, m | s)
    c.arrow((230.0, 168.0), (249.5, 168.0), color=P["ink"], lw=0.95)
    c.ortho_arrow([(215.0, 96.5), (257.0, 96.5), (257.0, 160.5)], color="#C68628", lw=0.95)
    c.ax.add_patch(Circle((257.0, 168.0), radius=6.8, facecolor="#FFFFFF", edgecolor=P["ink"], lw=0.85, zorder=3.2))
    c.text(257.0, 168.0, "$\\times$", fontsize=7.5, bold=True)
    c.arrow((264.2, 168.0), (279.5, 168.0), color=P["ink"], lw=0.95)

    # 4x6 Joint probability heatmap grid
    gx0, gy0, gcw, gch = 294.0, 151.0, 13.5, 8.2
    grid_shades = [
        ["#EBF3FB", "#C6DBEF", "#EBF3FB", "#9ECAE1", "#EBF3FB", "#DEEBF7"],
        ["#C6DBEF", "#005A9C", "#6BAED6", "#2B7BBA", "#C6DBEF", "#9ECAE1"],
        ["#F7FBFF", "#DEEBF7", "#EBF3FB", "#DEEBF7", "#F7FBFF", "#EBF3FB"],
        ["#DEEBF7", "#6BAED6", "#C6DBEF", "#9ECAE1", "#DEEBF7", "#C6DBEF"],
    ]
    c.text(334.5, 143.5, "自回归联合分布", fontsize=7.3, bold=True, color=P["hero"])
    for rk in range(4):
        for cm in range(6):
            c.ax.add_patch(
                Rectangle(
                    (gx0 + cm * gcw, gy0 + rk * gch),
                    gcw - 1.0,
                    gch - 1.0,
                    facecolor=grid_shades[rk][cm],
                    edgecolor="#4A5568",
                    lw=0.45,
                    zorder=3.2,
                )
            )
    c.text(286.0, gy0 + 16.0, "$k$", fontsize=7.3, bold=True)
    c.text(gx0 + 40.0, gy0 + 39.5, "$m$", fontsize=7.3, bold=True)
    c.text(334.0, 224.0, "$\\pi_\\theta(k,m\\mid s)=p_a(k\\mid s)\\,p_m(m\\mid s,k)$", fontsize=7.3, bold=True)

    # 5. Bottom-left independent Critic strip
    c.text(31.0, 211.5, "价值分支", fontsize=7.3, bold=True, color=P["ablation"])
    draw_tensor_strip(56.0, 219.0, 6, 6.0, 6.2, "#9E9AC8")
    c.text(78.0, 211.5, "$\\mathbf{x}_V(s)$ ($34$维)", fontsize=7.2, color=P["ink"])
    c.arrow((100.5, 222.0), (114.5, 222.0), color=P["ablation"], lw=0.90, head_len=4.2, head_half_w=1.8)
    _draw_mlp_icon(c.ax, 115.5, 209.5, 42.0, 23.5, stroke=P["ablation"], fill=P["abl_light"], node_edge=P["ablation"], with_skip=False)
    c.arrow((158.0, 222.0), (173.0, 222.0), color=P["ablation"], lw=0.90, head_len=4.2, head_half_w=1.8)
    c.text(215.5, 222.0, "$V_\\psi(s)$（仅真实轨迹）", fontsize=7.3, bold=True, color=P["ablation"])

    return c.export(
        "fig5_02_equivariant_dual_branch",
        repo_root=REPO_ROOT,
        output_dirs=OUT_DIRS,
        qa_dir=QA_DIR,
    )


def build_fig5_03_distill_crn_mpc_framework() -> dict[str, object]:
    """图 5-4（复刻升级）：离线规划知识蒸馏、CRN 反事实辅助 PPO 微调与预算自适应在线控制框架图。"""
    c = SchematicCanvas(height_mm=82.0)

    def draw_rollout_chain(x0: float, y0: float, n_steps: int, step_dx: float, col: str, square: bool = False) -> None:
        xs = [x0 + i * step_dx for i in range(n_steps)]
        c.line((xs[0], y0), (xs[-1], y0), color=col, lw=0.95, zorder=3.1)
        for sx in xs:
            if square:
                c.ax.add_patch(Rectangle((sx - 2.1, y0 - 2.1), 4.2, 4.2, facecolor="#FFFFFF", edgecolor=col, lw=0.80, zorder=3.5))
            else:
                c.ax.add_patch(Circle((sx, y0), radius=2.1, facecolor="#FFFFFF", edgecolor=col, lw=0.80, zorder=3.5))

    # ==================== Stage 1: Planning Knowledge Distillation ====================
    c.step_badge(16.0, 12.0, "1", fill="#1E6B52", r=6.2, fontsize=7.5)
    c.text(26.0, 12.0, "离线规划蒸馏", fontsize=7.8, bold=True, color="#1E6B52", ha="left")
    c.container(6.0, 23.0, 118.0, 198.0, "", fill="#F8FCFA", stroke="#88C4B0", lw=0.90)

    # Teacher H = 3 rollout tree
    c.text(65.0, 32.5, "规划教师 $H=3$", fontsize=7.4, bold=True, color=P["ink"])
    c.ax.add_patch(FancyBboxPatch((15.0, 44.0), 24.0, 26.0, boxstyle="round,pad=2.5", facecolor=P["hero_light"], edgecolor=P["hero"], lw=0.85, zorder=3.0))
    for ux_d, uy_d in ((21.0, 51.0), (31.0, 50.0), (26.0, 62.0)):
        c.ax.add_patch(Circle((ux_d, uy_d), radius=1.9, facecolor=P["hero"], edgecolor="none", zorder=3.4))

    for ty in (45.5, 57.0, 68.5):
        c.line((41.5, 57.0), (52.0, ty), color="#2B7A66", lw=0.85, zorder=3.0)
        draw_rollout_chain(52.0, ty, 3, 11.5, "#2B7A66", square=True)
    c.text(59.0, 82.5, "零未来到达推演", fontsize=7.2, color="#1E6B52")

    # Forward KL supervision arrow -> Dual-branch student
    c.ortho_arrow([(80.0, 57.0), (89.0, 57.0), (89.0, 118.0)], color="#1E6B52", lw=1.05)
    c.text(104.0, 74.0, "$q_T$", fontsize=7.4, bold=True, color="#1E6B52")
    c.text(93.5, 98.0, "前向 KL", fontsize=7.3, color=P["ink"], ha="left")

    # Dual-branch student network icon
    _draw_mlp_icon(c.ax, 62.0, 120.0, 52.0, 40.0, stroke=P["hero"], fill=P["hero_light"], node_edge=P["hero"])
    c.text(88.0, 169.5, "双分支学生 $\\pi_{\\mathrm{ref}}$", fontsize=7.3, bold=True, color=P["hero"])

    # Two-round DAgger state-aggregation loop
    c.ortho_arrow([(61.5, 145.0), (48.5, 145.0)], color=P["distilled"], lw=0.95, head_len=4.2, head_half_w=1.8)
    c.box(13.0, 130.0, 35.0, 30.0, "学生状态", "$\\mathcal{S}_r$", fill=P["dist_light"], stroke=P["distilled"], lw=0.85, title_size=7.4, sub_size=7.5)
    c.ortho_arrow([(27.0, 129.5), (27.0, 73.0)], color=P["distilled"], lw=0.95)
    c.text(50.0, 108.0, "DAgger $\\times 2$", fontsize=7.3, bold=True, color=P["distilled"])
    c.text(65.0, 206.0, "训后教师退出在线环路", fontsize=7.3, color=P["prior"])

    # ==================== Stage 2: CRN Counterfactual-Assisted PPO ====================
    c.step_badge(152.0, 12.0, "2", fill=P["hero"], r=6.2, fontsize=7.5)
    c.text(162.0, 12.0, "反事实辅助 PPO 微调", fontsize=7.8, bold=True, color=P["hero"], ha="left")
    c.container(134.0, 23.0, 144.0, 198.0, "", fill="#F8FAFD", stroke="#94B0CE", lw=0.95)

    # Upper block: Two parallel real streams + LOO/GAE + Critic isolation
    c.box(141.0, 29.0, 130.0, 96.0, "", "", fill="#FFFFFF", stroke="#B8C9DC", lw=0.80)
    c.text(206.0, 37.5, "双动作流真实轨迹 ($N_t=2$)", fontsize=7.3, bold=True, color=P["hero"])
    draw_rollout_chain(149.0, 49.0, 4, 11.5, P["hero"])
    draw_rollout_chain(149.0, 59.0, 4, 11.5, P["comparator"])
    c.arrow((166.2, 61.5), (166.2, 67.5), color="#4A6583", lw=0.85, head_len=3.6, head_half_w=1.6)

    c.pill(147.0, 68.0, 62.0, 16.0, "阻尼留一 / GAE", fill="#EDF2F8", stroke="#4A6583", fontsize=7.3)

    # Critic exclusively updated by real returns
    c.ortho_arrow([(192.0, 54.0), (221.5, 54.0)], color=P["ablation"], lw=0.90, head_len=4.2, head_half_w=1.8)
    c.pill(222.0, 45.0, 43.0, 18.0, "价值 $V_\\psi$", fill=P["abl_light"], stroke=P["ablation"], bold=True, text_color=P["ablation"], fontsize=7.4)
    c.text(243.5, 71.5, "仅真实回报", fontsize=7.3, color=P["ablation"])

    # PPO Actor card
    c.arrow((192.0, 84.5), (192.0, 96.5), color=P["hero"], lw=0.95, head_len=4.2, head_half_w=1.8)
    c.pill(176.0, 97.5, 88.0, 21.0, "PPO 策略网络 $\\pi_\\theta$", fill=P["hero_light"], stroke=P["hero"], bold=True, text_color=P["hero"], fontsize=7.5, lw=1.0)

    # Init + KL anchor arrow from Stage 1 distilled student (label cleanly inside [143..173] box space)
    c.ortho_arrow([(114.5, 140.0), (128.5, 140.0), (128.5, 108.0), (175.5, 108.0)], color=P["hero"], lw=1.05)
    c.text(158.0, 99.5, "初值+KL", fontsize=7.3, bold=True, color=P["hero"])

    # Lower block: CRN counterfactual rollout group
    c.box(141.0, 133.0, 130.0, 81.0, "", "", fill="#FFFDF8", stroke="#D8A05B", lw=0.85)
    c.text(194.0, 142.0, "CRN · 共享预测到达 $\\xi_t$", fontsize=7.3, bold=True, color="#B25900")
    c.ax.add_patch(FancyBboxPatch((148.0, 156.0), 20.0, 24.0, boxstyle="round,pad=2.2", facecolor="#FFF3E0", edgecolor="#C56C28", lw=0.80, zorder=3.0))
    c.text(158.0, 168.0, "$s_t$", fontsize=7.5, bold=True, color="#9C4221")
    c.text(158.0, 193.0, "同状态", fontsize=7.3, color=P["ink"])

    for b_idx, by_cf in enumerate((153.0, 162.0, 171.0, 180.0)):
        c.line((170.5, 168.0), (183.0, by_cf), color="#C56C28", lw=0.75, zorder=3.0)
        draw_rollout_chain(183.0, by_cf, 3, 13.5, P["hero"] if b_idx == 0 else "#C56C28")
    c.text(203.0, 196.5, "$\\leq 4$ 分支 · $H=3$", fontsize=7.3, color="#9C4221")
    c.text(242.5, 176.5, "$\\hat{A}_{\\mathrm{cf}}$", fontsize=7.6, bold=True, color="#B25900")
    c.ortho_arrow([(214.0, 166.5), (255.0, 166.5), (255.0, 119.0)], color="#C56C28", lw=1.0)

    # ==================== Stage 3: Dual-Mode Online Execution ====================
    c.step_badge(306.0, 12.0, "3", fill=P["success"], r=6.2, fontsize=7.5)
    c.text(316.0, 12.0, "双模式在线执行", fontsize=7.8, bold=True, color=P["success"], ha="left")

    # Split from PPO Actor to Mode A or Mode B
    c.ortho_arrow([(264.5, 108.0), (282.0, 108.0), (282.0, 62.0), (293.5, 62.0)], color=P["hero"], lw=1.0)
    c.ortho_arrow([(282.0, 108.0), (282.0, 156.0), (293.5, 156.0)], color=P["success"], lw=1.0)
    c.text(288.0, 104.0, "或", fontsize=7.3, bold=True, color=P["prior"])

    # Mode A: Zero-lookahead direct sampling (H = 0)
    c.container(294.0, 23.0, 115.5, 76.0, "A 零前瞻直接采样", fill="#F6FAFF", stroke=P["hero"], lw=0.95, title_color=P["hero"], title_size=7.4, title_align="center")
    for i_b, bh_a in enumerate((12.0, 20.0, 9.0, 15.0)):
        c.ax.add_patch(Rectangle((304.0 + i_b * 5.6, 72.0 - bh_a), 4.2, bh_a, facecolor=P["hero"], edgecolor="none", zorder=3.2))
    c.arrow((330.0, 62.0), (362.0, 62.0), color=P["hero"], lw=1.0)
    c.text(346.0, 52.5, "$H=0$", fontsize=7.3, bold=True, color=P["hero"])
    c.ax.add_patch(FancyBboxPatch((365.0, 49.0), 34.0, 25.0, boxstyle="round,pad=2.5", facecolor="#FFFFFF", edgecolor=P["hero"], lw=0.85, zorder=3.0))
    _draw_uav_icon(c.ax, 382.0, 61.5, scale=0.78, color=P["hero"], zorder=3.6)
    c.text(351.8, 88.5, "零克隆推演 · 毫秒推理", fontsize=7.2, color=P["ink"])

    # Mode B: Entropy-calibrated Top-6 MPC (H = 3)
    c.container(294.0, 109.0, 115.5, 112.0, "B 神经引导 Top-6 MPC", fill="#F6FBF8", stroke=P["success"], lw=0.95, title_color=P["success"], title_size=7.4, title_align="center")
    c.text(351.8, 134.0, "熵校准先验 $\\tilde{p}$ 剪枝", fontsize=7.2, color=P["ink"])
    root_x, root_y = 307.0, 164.0
    c.ax.add_patch(Circle((root_x, root_y), radius=2.6, facecolor=P["success"], edgecolor="none", zorder=3.5))
    # Kept top branches (H = 3)
    for ky in (148.0, 160.0):
        c.line((root_x, root_y), (322.0, ky), color=P["success"], lw=0.95, zorder=3.1)
        draw_rollout_chain(322.0, ky, 3, 14.0, P["success"])
    c.text(384.0, 154.0, "$H=3$", fontsize=7.3, bold=True, color=P["success"])
    # Pruned low-prior branches (red cross centered right on each dashed stub)
    for py_b in (174.0, 187.0):
        c.line((root_x, root_y), (327.0, py_b), color=P["muted"], lw=0.85, ls="--", zorder=3.0)
        mx_p = 0.5 * (root_x + 327.0)
        my_p = 0.5 * (root_y + py_b)
        c.line((mx_p - 2.4, my_p - 2.4), (mx_p + 2.4, my_p + 2.4), color=P["crimson"], lw=1.0, zorder=3.6)
        c.line((mx_p - 2.4, my_p + 2.4), (mx_p + 2.4, my_p - 2.4), color=P["crimson"], lw=1.0, zorder=3.6)
    c.text(364.0, 179.0, "剪枝淘汰", fontsize=7.2, color=P["prior"])
    c.text(351.8, 207.5, "输出：联合运动 + 任务分配", fontsize=7.2, bold=True, color=P["ink"])

    return c.export(
        "fig5_03_distill_crn_mpc_framework",
        repo_root=REPO_ROOT,
        output_dirs=OUT_DIRS,
        qa_dir=QA_DIR,
    )


def build_fig5_04_main_confirmation_effects() -> dict[str, object]:
    """图 5-4：816 回合盲测确认集全部 17 方案 DSR 阶梯、(alpha, eta) 前沿与 Bonferroni 配对效应。"""
    sum_rows = {r["arm"]: r for r in _read_csv(DATA_DIR / "confirmation_summary.csv")}
    unit_rows = _read_csv(DATA_DIR / "confirmation_units.csv")
    eff_rows = {r["pair"]: r for r in _read_csv(DATA_DIR / "paired_dsr_effects.csv")}
    assert len(sum_rows) == 17 and len(unit_rows) == 816

    parent_succ: dict[tuple[str, int], int] = defaultdict(int)
    parent_gen: dict[tuple[str, int], int] = defaultdict(int)
    for r in unit_rows:
        key = (r["arm"], int(r["parent"]))
        parent_succ[key] += int(r["success"])
        parent_gen[key] += int(r["generated"])

    setup_redesign_style(8.0)
    fig = plt.figure(figsize=(TEXTWIDTH_IN, 4.68))
    gs = fig.add_gridspec(2, 2, left=0.228, right=0.972, bottom=0.100, top=0.910, wspace=0.38, hspace=0.56, width_ratios=[1.10, 1.0])
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    # Panel (a): All 17 schemes Cleveland dot-and-stem ladder + 3 upstream parent lineage markers
    style_redesign_axis(ax_a, grid="none")
    add_panel_tag(ax_a, "(a)", x_offset_pt=-78.0, y_offset_pt=14.0)
    ya = np.arange(len(ARM_ORDER_17))
    x_base = 43.30
    for idx, arm in enumerate(ARM_ORDER_17):
        dsr = float(sum_rows[arm]["dsr"]) * 100.0
        if arm == "joint_rl_mpc":
            col, fw = P["success"], "bold"
        elif arm == "joint_rl_finetuned":
            col, fw = P["hero"], "bold"
        elif arm in ("joint_distilled", "distilled_top6_mpc"):
            col, fw = P["distilled"], "normal"
        elif arm == "quality_amortized":
            col, fw = P["comparator"], "normal"
        else:
            col, fw = P["muted"], "normal"
        ax_a.plot([x_base, dsr], [idx, idx], color=col, lw=1.25 if fw == "bold" else 0.90, zorder=2)
        p_vals = [parent_succ[(arm, p)] / parent_gen[(arm, p)] * 100.0 for p in range(3)]
        ax_a.scatter(p_vals, [idx] * 3, s=9, color=P["border"], edgecolor=P["ink"], linewidth=0.35, zorder=3)
        ax_a.scatter([dsr], [idx], s=26 if fw == "bold" else 18, color=col, edgecolor=P["ink"], linewidth=0.45, zorder=4)
        if arm in ("uncoordinated_init", "joint_rl", "joint_distilled", "joint_rl_finetuned", "quality_amortized", "joint_rl_mpc"):
            ax_a.text(max(dsr, max(p_vals)) + 0.16, idx, f"{dsr:.2f}", fontsize=7.2, fontweight=fw, color=col if fw == "bold" else P["ink"], ha="left", va="center")
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([SHORT_LABELS[a] for a in ARM_ORDER_17], fontsize=7.2)
    ax_a.invert_yaxis()
    ax_a.set_xlim(x_base, 51.45)
    ax_a.set_ylim(16.65, -0.65)
    ax_a.set_xticks([44, 46, 48, 50])
    ax_a.set_xlabel("独立测试集 DSR (%)")

    # Panel (b): (alpha, eta) 2D frontier
    style_redesign_axis(ax_b, grid="none", box=True)
    add_panel_tag(ax_b, "(b)", y_offset_pt=12.0)
    frontier_specs = [
        ("uncoordinated_init", "初始先验", P["muted"], "o", (6.0, 1.0), "left"),
        ("joint_distilled", "联合蒸馏", P["distilled"], "o", (-6.0, -4.5), "right"),
        ("joint_rl_finetuned", "联合微调", P["hero"], "o", (6.0, -1.5), "left"),
        ("quality_amortized", "在线规划", P["comparator"], "^", (-6.0, -0.5), "right"),
        ("distilled_top6_mpc", "蒸馏MPC", P["ablation"], "s", (-6.0, -2.5), "right"),
        ("joint_rl_mpc", "微调MPC", P["success"], "D", (6.0, 2.5), "left"),
    ]
    alp_all = [float(sum_rows[a]["admission"]) * 100.0 for a, *_ in frontier_specs]
    eta_all = [float(sum_rows[a]["conditional"]) * 100.0 for a, *_ in frontier_specs]
    for arm, lbl, col, mk, off, ha in frontier_specs:
        alp = float(sum_rows[arm]["admission"]) * 100.0
        eta = float(sum_rows[arm]["conditional"]) * 100.0
        fw = "bold" if arm in ("joint_rl_finetuned", "joint_rl_mpc") else "normal"
        ax_b.scatter([alp], [eta], marker=mk, s=24, color=col, edgecolor=P["ink"], linewidth=0.45, zorder=4)
        ax_b.annotate(lbl, xy=(alp, eta), xytext=off, textcoords="offset points", fontsize=7.2, fontweight=fw, color=col if fw == "bold" else P["ink"], ha=ha, va="center", zorder=5)
    ax_b.set_xlim(min(alp_all) - 1.85, max(alp_all) + 2.05)
    ax_b.set_ylim(min(eta_all) - 2.2, max(eta_all) + 2.0)
    ax_b.set_yticks([86, 90, 94])
    ax_b.set_xlabel("接纳率 $\\alpha$ (%)")
    ax_b.set_ylabel("条件完成率 $\\eta$ (%)")

    # Panel (c): 6 key paired DSR contrasts with 95% CI + 31-Bonferroni simultaneous CI
    style_redesign_axis(ax_c, grid="none")
    add_panel_tag(ax_c, "(c)", y_offset_pt=10.0)
    focal_pairs = [
        ("joint_rl_finetuned--joint_distilled", "微调-蒸馏", P["hero"], True),
        ("joint_rl_finetuned--decomposed_rl_finetuned", "微调-去耦", P["distilled"], False),
        ("joint_rl_finetuned--joint_no_expectation_rl_finetuned", "微调-无期望", P["muted"], False),
        ("joint_rl_mpc--quality_amortized", "MPC-规划", P["success"], True),
        ("joint_rl_mpc--distilled_top6_mpc", "微调-蒸馏M", P["ablation"], False),
        ("joint_rl_finetuned--quality_amortized", "微调-规划", P["comparator"], False),
    ]
    ax_c.axvline(0.0, color=P["crimson"], lw=0.90, ls="--", zorder=1)
    yc = np.arange(len(focal_pairs))
    for idx, (pk, lbl, col, sig_bonf) in enumerate(focal_pairs):
        r = eff_rows[pk]
        est = float(r["effect_pp"])
        lo95, hi95 = float(r["ci95_low_pp"]), float(r["ci95_high_pp"])
        lob, hib = float(r["bonf31_low_pp"]), float(r["bonf31_high_pp"])
        ax_c.plot([lob, hib], [idx, idx], color=col, lw=0.85, zorder=2)
        ax_c.plot([lo95, hi95], [idx, idx], color=col, lw=2.3, zorder=3)
        ax_c.scatter([est], [idx], s=22, color=col, edgecolor=P["ink"], linewidth=0.45, zorder=4)
        if sig_bonf:
            ax_c.text(hib + 0.06, idx, f"+{est:.2f}*", fontsize=7.2, fontweight="bold", color=col, ha="left", va="center")
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([fp[1] for fp in focal_pairs], fontsize=7.2)
    ax_c.invert_yaxis()
    ax_c.set_xlim(-0.38, 2.02)
    ax_c.set_ylim(5.65, -0.65)
    ax_c.set_xticks([0.0, 0.7, 1.4])
    ax_c.set_xlabel("配对 $\\Delta\\mathrm{DSR}$ (pp, 粗95%/细Bonf)")

    return export_redesign_figure(
        fig,
        "fig5_04_main_confirmation_effects",
        repo_root=REPO_ROOT,
        output_dirs=OUT_DIRS,
        qa_dir=QA_DIR,
        axes=[ax_a, ax_b, ax_c],
    )


def build_fig5_05_training_counterfactual_coupling() -> dict[str, object]:
    """图 5-5：PPO 验证收敛轨迹、CRN 反事实开关受控消融与去耦策略零泄露审计。"""
    val_rows = _read_csv(DATA_DIR / "validation_curves.csv")
    cf_rows = {r["arm"]: r for r in _read_csv(DATA_DIR / "cf0_ablation_summary.csv")}
    indep = json.loads((AUDIT_DIR / "decomposed_independence_audit.json").read_text(encoding="utf-8"))
    assert indep["verified"] is True and float(indep["max_plan_dependence_uncoupled"]) == 0.0

    curves: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for r in val_rows:
        curves[r["arm"]].append((int(r["iteration"]), float(r["validation_dsr"]) * 100.0))
    for k in curves:
        curves[k].sort(key=lambda t: t[0])

    setup_redesign_style(8.0)
    fig = plt.figure(figsize=(TEXTWIDTH_IN, 2.82))
    gs = fig.add_gridspec(1, 3, left=0.092, right=0.970, bottom=0.205, top=0.775, wspace=0.41)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel (a): Validation DSR curves (warm-start fine-tuned vs cold-start scratch)
    style_redesign_axis(ax_a, grid="none")
    add_panel_tag(ax_a, "(a)", y_offset_pt=26.0)
    line_specs = [
        ("joint_rl_finetuned", "联合微调", P["hero"], "-", "o", 1.55),
        ("decomposed_rl_finetuned", "去耦微调", P["distilled"], "--", "s", 1.15),
        ("joint_rl", "联合冷启动", P["comparator"], "-", "^", 1.25),
        ("decomposed_rl", "去耦冷启动", P["muted"], ":", "d", 1.10),
    ]
    for arm, lbl, col, ls, mk, lw in line_specs:
        xs = [pt[0] for pt in curves[arm]]
        ys = [pt[1] for pt in curves[arm]]
        ax_a.plot(xs, ys, color=col, ls=ls, lw=lw, marker=mk, markersize=3.8, label=lbl, zorder=3)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.56, 1.01), ncol=2, fontsize=7.2, frameon=False, columnspacing=0.6, handlelength=1.1, handletextpad=0.25, labelspacing=0.26)
    ax_a.set_xlim(-0.25, 4.25)
    ax_a.set_ylim(43.4, 49.3)
    ax_a.set_xticks([0, 1, 2, 3, 4])
    ax_a.set_yticks([44, 46, 48])
    ax_a.set_xlabel("PPO 策略更新轮次")
    ax_a.set_ylabel("验证集 DSR (%)")

    # Panel (b): Controlled w_cf=0 vs w_cf=1.25 dumbbell ablation
    style_redesign_axis(ax_b, grid="none")
    add_panel_tag(ax_b, "(b)", y_offset_pt=26.0)
    cf_order = [
        ("decomposed_rl_finetuned", "去耦\n微调"),
        ("joint_no_expectation_rl_finetuned", "无期望\n微调"),
        ("joint_rl_finetuned", "联合\n微调"),
    ]
    xb = np.arange(3)
    for idx, (arm, _) in enumerate(cf_order):
        r = cf_rows[arm]
        v0 = float(r["cf0_dsr"]) * 100.0
        v1 = float(r["cf035_dsr"]) * 100.0
        dv = float(r["delta_dsr_pp"])
        ax_b.plot([idx, idx], [v0, v1], color=P["hero"] if idx == 2 else P["distilled"], lw=1.8, zorder=2)
        ax_b.scatter([idx], [v0], s=26, color=P["panel_bg"], edgecolor=P["prior"], linewidth=1.0, zorder=3, label="纯在策略 ($w_{\\mathrm{cf}}=0$)" if idx == 0 else None)
        ax_b.scatter([idx], [v1], s=30, color=P["hero"] if idx == 2 else P["distilled"], edgecolor=P["ink"], linewidth=0.5, zorder=4, label="反事实 ($w_{\\mathrm{cf}}=1.25$)" if idx == 0 else None)
        ax_b.text(idx, v1 + 0.10, f"+{dv:.2f}", fontsize=7.2, fontweight="bold" if idx == 2 else "normal", color=P["hero"] if idx == 2 else P["ink"], ha="center", va="bottom")
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.60, 1.01), ncol=1, fontsize=7.2, frameon=False, labelspacing=0.40, handletextpad=0.25)
    v0_all = [float(cf_rows[a]["cf0_dsr"]) * 100.0 for a, _ in cf_order]
    v1_all = [float(cf_rows[a]["cf035_dsr"]) * 100.0 for a, _ in cf_order]
    ax_b.set_xlim(-0.55, 2.55)
    ax_b.set_ylim(min(47.65, min(v0_all) - 0.18), max(49.18, max(v1_all) + 0.44))
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([item[1] for item in cf_order], fontsize=7.2)
    ax_b.set_yticks([47.8, 48.4, 49.0])
    ax_b.set_ylabel("独立测试集 DSR (%)")

    # Panel (c): Plan-dependence L_1 audit (exact 0.0 on uncoupled vs ~0.95 on joint)
    style_redesign_axis(ax_c, grid="none")
    add_panel_tag(ax_c, "(c)", y_offset_pt=26.0)
    dep = indep["max_plan_dependence_by_arm"]
    c_items = [
        ("去耦6臂", 0.0, P["muted"]),
        ("联合冷启", float(dep["joint_rl"]), P["comparator"]),
        ("联合蒸馏", float(dep["joint_distilled"]), P["distilled"]),
        ("联合微调", float(dep["joint_rl_finetuned"]), P["hero"]),
    ]
    xc = np.arange(4)
    vals_c = [it[1] for it in c_items]
    cols_c = [it[2] for it in c_items]
    ax_c.bar(xc, vals_c, width=0.48, color=cols_c, edgecolor=P["ink"], lw=0.6, zorder=3)
    ax_c.text(0, 0.04, "0.00", fontsize=7.2, fontweight="bold", color=P["success"], ha="center", va="bottom")
    ax_c.text(1, vals_c[1] + 0.04, f"{vals_c[1]:.2f}", fontsize=7.2, ha="center", va="bottom")
    ax_c.text(3, vals_c[3] + 0.04, f"{vals_c[3]:.2f}", fontsize=7.2, fontweight="bold", color=P["hero"], ha="center", va="bottom")
    ax_c.set_xlim(-0.55, 3.55)
    ax_c.set_ylim(0.0, 1.16)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(["去耦", "冷启", "蒸馏", "微调"], fontsize=7.2)
    ax_c.set_yticks([0.0, 0.5, 1.0])
    ax_c.set_ylabel("运动分支方案依赖度 $L_1$")

    return export_redesign_figure(
        fig,
        "fig5_05_training_counterfactual_coupling",
        repo_root=REPO_ROOT,
        output_dirs=OUT_DIRS,
        qa_dir=QA_DIR,
        axes=[ax_a, ax_b, ax_c],
    )


def build_fig5_06_cohort_peak_queue_dynamics() -> dict[str, object]:
    """图 5-6：请求三结局比例、三到达阶段（平峰/突发/恢复）DSR 与工作负载 955000 排队积压演化。"""
    sum_rows = {r["arm"]: r for r in _read_csv(DATA_DIR / "confirmation_summary.csv")}
    coh_rows = {(r["arm"], r["phase"]): r for r in _read_csv(DATA_DIR / "arrival_cohorts.csv")}
    pq = json.loads((DATA_DIR / "peak_queue_evolution_955000.json").read_text(encoding="utf-8"))

    setup_redesign_style(8.0)
    fig = plt.figure(figsize=(TEXTWIDTH_IN, 2.80))
    gs = fig.add_gridspec(1, 3, left=0.125, right=0.970, bottom=0.200, top=0.790, wspace=0.41)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel (a): 6 key schemes 100% stacked horizontal request outcomes
    style_redesign_axis(ax_a, grid="none")
    add_panel_tag(ax_a, "(a)", x_offset_pt=-36.0, y_offset_pt=24.0)
    arms_a = [
        ("uncoordinated_init", "初始先验"),
        ("joint_rl", "联合冷启"),
        ("joint_distilled", "联合蒸馏"),
        ("quality_amortized", "在线规划"),
        ("joint_rl_finetuned", "联合微调"),
        ("joint_rl_mpc", "微调MPC"),
    ]
    ya = np.arange(len(arms_a))
    s_pct = np.array([float(sum_rows[a]["dsr"]) * 100.0 for a, _ in arms_a])
    adm_pct = np.array([float(sum_rows[a]["admission"]) * 100.0 for a, _ in arms_a])
    fail_adm = adm_pct - s_pct
    unadm = 100.0 - adm_pct
    ax_a.barh(ya, s_pct, height=0.58, color=P["hero"], edgecolor=P["ink"], lw=0.45, label="按时完成", zorder=3)
    ax_a.barh(ya, fail_adm, left=s_pct, height=0.58, color=P["comparator"], edgecolor=P["ink"], lw=0.45, label="接纳超时", zorder=3)
    ax_a.barh(ya, unadm, left=adm_pct, height=0.58, color=P["panel_bg"], edgecolor=P["ink"], lw=0.45, label="未接纳过期", zorder=3)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=1, fontsize=7.2, frameon=False, labelspacing=0.10, handlelength=1.1)
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([lbl for _, lbl in arms_a], fontsize=7.2)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.0, 100.0)
    ax_a.set_xticks([0, 50, 100])
    ax_a.set_xlabel("生成请求结局占比 (%)")

    # Panel (b): Arrival cohort DSR (pre, peak, post)
    style_redesign_axis(ax_b, grid="none")
    add_panel_tag(ax_b, "(b)", y_offset_pt=24.0)
    phases = ["pre", "peak", "post"]
    xb = np.arange(3)
    coh_specs = [
        ("uncoordinated_init", "初始先验", P["muted"], ":", "o", 1.1),
        ("quality_amortized", "在线规划", P["comparator"], "--", "^", 1.2),
        ("joint_rl_finetuned", "联合微调", P["hero"], "-", "o", 1.45),
        ("joint_rl_mpc", "微调MPC", P["success"], "-", "D", 1.50),
    ]
    for arm, lbl, col, ls, mk, lw in coh_specs:
        ys = [float(coh_rows[(arm, ph)]["dsr"]) * 100.0 for ph in phases]
        ax_b.plot(xb, ys, color=col, ls=ls, lw=lw, marker=mk, markersize=4.0, label=lbl, zorder=3)
    ax_b.text(1.0, 63.8, "高峰 +1.30 pp", fontsize=7.2, fontweight="bold", color=P["success"], ha="center", va="top")
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.56, 1.01), ncol=2, fontsize=7.2, frameon=False, columnspacing=0.55, handlelength=1.05, handletextpad=0.25, labelspacing=0.24)
    ax_b.set_xlim(-0.30, 2.30)
    ax_b.set_ylim(36.0, 66.2)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["平峰前", "突发峰", "恢复期"], fontsize=7.2)
    ax_b.set_yticks([40, 50, 60])
    ax_b.set_ylabel("分阶段到达 DSR (%)")

    # Panel (c): Second-by-second cumulative unserved & expired requests on workload 955000
    style_redesign_axis(ax_c, grid="none")
    add_panel_tag(ax_c, "(c)", y_offset_pt=24.0)
    pq_arms = pq["arms"]
    max_exp = max(max(v["cum_unserved_and_expired"]) for v in pq_arms.values())
    y_top = float(max_exp) * 1.12
    ax_c.add_patch(Rectangle((50.0, 10.0), 50.0, y_top - 20.0, facecolor="#FDECEC", edgecolor="none", zorder=1))
    trace_specs = [
        ("uncoordinated_init", "先验", P["muted"], ":", 1.15),
        ("quality_amortized", "规划", P["comparator"], "--", 1.15),
        ("joint_rl_finetuned", "微调", P["hero"], "-", 1.35),
        ("joint_rl_mpc", "MPC", P["success"], "-", 1.40),
    ]
    for arm, lbl, col, ls, lw in trace_specs:
        if arm in pq_arms:
            ts = pq_arms[arm]["times"]
            ce = pq_arms[arm]["cum_unserved_and_expired"]
            ax_c.plot(ts, ce, color=col, ls=ls, lw=lw, label=lbl, zorder=3)
    ax_c.text(138.0, 1120.0, "较先验\n-443次", fontsize=7.2, fontweight="bold", color=P["success"], ha="center", va="center")
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.56, 1.01), ncol=2, fontsize=7.2, frameon=False, columnspacing=0.6, handlelength=1.1, handletextpad=0.25, labelspacing=0.24)
    ax_c.set_xlim(0.0, 205.0)
    ax_c.set_ylim(0.0, y_top)
    ax_c.set_xticks([0, 50, 100, 200])
    ax_c.set_yticks([0, 1000, 2000, 3000])
    ax_c.set_xlabel("决策时隙 $t$ ($\\mathrm{s}$)")
    ax_c.set_ylabel("累计未结与过期请求数")

    return export_redesign_figure(
        fig,
        "fig5_06_cohort_peak_queue_dynamics",
        repo_root=REPO_ROOT,
        output_dirs=OUT_DIRS,
        qa_dir=QA_DIR,
        axes=[ax_a, ax_b, ax_c],
    )


def build_fig5_07_decision_cost_pareto() -> dict[str, object]:
    """图 5-7：服务质量-耗时经验帕累托前沿、运行阶段耗时拆解与零前瞻内部四模块占比。"""
    sum_rows = {r["arm"]: r for r in _read_csv(DATA_DIR / "confirmation_summary.csv")}
    stg_rows = {r["arm"]: r for r in _read_csv(DATA_DIR / "stage_decision_cost.csv")}

    setup_redesign_style(8.0)
    fig = plt.figure(figsize=(TEXTWIDTH_IN, 2.78))
    gs = fig.add_gridspec(1, 3, left=0.092, right=0.970, bottom=0.205, top=0.790, wspace=0.41)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel (a): Empirical DSR vs Mean Decision Time Pareto frontier
    style_redesign_axis(ax_a, grid="none", box=True)
    add_panel_tag(ax_a, "(a)", y_offset_pt=24.0)
    displayed_arms = [
        "uncoordinated_init",
        "prior_top6_mpc",
        "joint_distilled",
        "joint_rl_finetuned",
        "distilled_top6_mpc",
        "joint_rl_mpc",
        "quality_amortized",
    ]
    pareto_arms = sorted(
        [
            a
            for a in displayed_arms
            if not any(
                b != a
                and float(sum_rows[b]["decision_mean_s"]) <= float(sum_rows[a]["decision_mean_s"])
                and float(sum_rows[b]["dsr"]) >= float(sum_rows[a]["dsr"])
                and (
                    float(sum_rows[b]["decision_mean_s"]) < float(sum_rows[a]["decision_mean_s"])
                    or float(sum_rows[b]["dsr"]) > float(sum_rows[a]["dsr"])
                )
                for b in displayed_arms
            )
        ],
        key=lambda a: float(sum_rows[a]["decision_mean_s"]),
    )
    px = [float(sum_rows[a]["decision_mean_s"]) for a in pareto_arms]
    py = [float(sum_rows[a]["dsr"]) * 100.0 for a in pareto_arms]
    ax_a.plot(px, py, color=P["hero"], lw=1.35, zorder=2)

    pts = [
        ("uncoordinated_init", "初始先验", P["muted"], "o", (6.0, -1.0), "left"),
        ("prior_top6_mpc", "先验MPC", P["muted"], "s", (6.0, -1.0), "left"),
        ("joint_distilled", "联合蒸馏", P["distilled"], "o", (6.0, -7.5), "left"),
        ("joint_rl_finetuned", "联合微调", P["hero"], "o", (-6.0, 18.5), "left"),
        ("distilled_top6_mpc", "蒸馏MPC", P["ablation"], "s", (6.0, -4.5), "left"),
        ("joint_rl_mpc", "微调MPC", P["success"], "D", (24.0, 10.5), "left"),
        ("quality_amortized", "在线规划", P["comparator"], "^", (0.0, -9.5), "center"),
    ]
    for arm, lbl, col, mk, off, ha in pts:
        tx = float(sum_rows[arm]["decision_mean_s"])
        ty = float(sum_rows[arm]["dsr"]) * 100.0
        fw = "bold" if arm in ("joint_rl_finetuned", "joint_rl_mpc") else "normal"
        ax_a.scatter([tx], [ty], marker=mk, s=24, color=col, edgecolor=P["ink"], linewidth=0.45, zorder=4)
        ap = dict(arrowstyle="-", color=col, lw=0.65, shrinkA=2.2, shrinkB=3.5) if arm in ("joint_rl_finetuned", "joint_rl_mpc") else None
        ax_a.annotate(lbl, xy=(tx, ty), xytext=off, textcoords="offset points", fontsize=7.2, fontweight=fw, color=col if fw == "bold" else P["ink"], ha=ha, va="center", arrowprops=ap, zorder=5)
    ax_a.set_xlim(0.28, 1.82)
    ax_a.set_ylim(43.6, 51.45)
    ax_a.set_xticks([0.5, 1.0, 1.5])
    ax_a.set_yticks([44, 46, 48, 50])
    ax_a.set_xlabel("单步平均决策耗时 ($\\mathrm{s}$)")
    ax_a.set_ylabel("独立测试集 DSR (%)")

    # Panel (b): Operating stage decision cost (pre, peak, post)
    style_redesign_axis(ax_b, grid="none")
    add_panel_tag(ax_b, "(b)", y_offset_pt=24.0)
    bar_arms = [
        ("joint_distilled", "蒸馏", P["distilled"]),
        ("joint_rl_finetuned", "微调", P["hero"]),
        ("joint_rl_mpc", "MPC", P["success"]),
        ("quality_amortized", "规划", P["comparator"]),
    ]
    xb = np.arange(3)
    bw = 0.18
    st_keys = ["pre_mean_s", "peak_mean_s", "post_mean_s"]
    for idx_b, (arm, lbl, col) in enumerate(bar_arms):
        offs = xb + (idx_b - 1.5) * bw
        vals = [float(stg_rows[arm][sk]) for sk in st_keys]
        ax_b.bar(offs, vals, width=bw * 0.90, color=col, edgecolor=P["ink"], lw=0.45, label=lbl, zorder=3)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.56, 1.01), ncol=2, fontsize=7.2, frameon=False, columnspacing=0.6, handlelength=1.05, handletextpad=0.25, labelspacing=0.24)
    ax_b.set_xlim(-0.52, 2.52)
    ax_b.set_ylim(0.0, 4.35)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["平峰\n<40s", "拥塞\n40-105s", "恢复\n≥105s"], fontsize=7.2)
    ax_b.set_yticks([0, 1, 2, 3, 4])
    ax_b.set_ylabel("分阶段单步耗时 ($\\mathrm{s}$)")

    # Panel (c): 606-step internal zero-lookahead 4-module runtime breakdown (chap05 Sec 5.5.3)
    style_redesign_axis(ax_c, grid="none")
    add_panel_tag(ax_c, "(c)", y_offset_pt=24.0)
    comp_labels = ["上游候选", "串联排队", "安全几何", "网络前向"]
    comp_pcts = [73.7, 22.9, 3.2, 0.21]
    comp_cols = [P["distilled"], P["hero"], P["ablation"], P["success"]]
    yc = np.arange(4)
    ax_c.barh(yc, comp_pcts, height=0.54, color=comp_cols, edgecolor=P["ink"], lw=0.55, zorder=3)
    ax_c.text(73.7 + 2.5, 0, "73.7%", fontsize=7.2, color=P["ink"], ha="left", va="center")
    ax_c.text(22.9 + 2.5, 1, "22.9%", fontsize=7.2, color=P["hero"], ha="left", va="center")
    ax_c.text(3.2 + 2.5, 2, "3.2%", fontsize=7.2, color=P["ink"], ha="left", va="center")
    ax_c.text(0.21 + 2.5, 3, "0.21% (1.1ms)", fontsize=7.2, fontweight="bold", color=P["success"], ha="left", va="center")
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(comp_labels, fontsize=7.2)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0.0, 106.0)
    ax_c.set_xticks([0, 40, 80])
    ax_c.set_xlabel("零前瞻耗时占比 (%)")

    return export_redesign_figure(
        fig,
        "fig5_07_decision_cost_pareto",
        repo_root=REPO_ROOT,
        output_dirs=OUT_DIRS,
        qa_dir=QA_DIR,
        axes=[ax_a, ax_b, ax_c],
    )


def build_fig5_08_two_stage_reward_convergence() -> dict[str, object]:
    """图 5-8：阶段一两轮规划蒸馏损失收敛、全流程闭环净环境奖励跃升与阶段二同簇塑形回报演化。"""
    kl_raw = _read_csv(DATA_DIR / "distill_stage1_kl.csv")
    rw_raw = _read_csv(DATA_DIR / "two_stage_reward_curves.csv")

    kl_by_arm: dict[str, dict[int, dict[str, float]]] = defaultdict(dict)
    for r in kl_raw:
        kl_by_arm[r["arm"]][int(r["round"])] = {
            "mean": float(r["mean_val_kl"]),
            "sem": float(r["sem_val_kl"]),
        }

    rw_by_arm: dict[str, dict[int, dict[str, float]]] = defaultdict(dict)
    for r in rw_raw:
        it = int(r["iteration"])
        entry: dict[str, float] = {
            "val_mean": float(r["val_net_reward_mean"]),
            "val_sem": float(r["val_net_reward_sem"]),
        }
        if r["train_shaped_reward_mean"] != "":
            entry["tr_mean"] = float(r["train_shaped_reward_mean"])
            entry["tr_sem"] = float(r["train_shaped_reward_sem"])
        rw_by_arm[r["arm"]][it] = entry

    setup_redesign_style(8.0)
    fig = plt.figure(figsize=(TEXTWIDTH_IN, 2.86))
    gs = fig.add_gridspec(1, 3, left=0.096, right=0.976, bottom=0.205, top=0.770, wspace=0.46)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel (a): Stage I Two-Round DAgger Distillation Forward KL
    style_redesign_axis(ax_a, grid="none")
    add_panel_tag(ax_a, "(a)", y_offset_pt=26.0)
    kl_specs = [
        ("joint_distilled", "联合蒸馏", P["hero"], "-", "o", 1.55, -0.045),
        ("decomposed_distilled", "去耦蒸馏", P["distilled"], "--", "s", 1.20, 0.0),
        ("joint_no_expectation_distilled", "无期望蒸馏", P["ablation"], ":", "^", 1.20, 0.045),
    ]
    xa = np.array([1.0, 2.0])
    for arm, lbl, col, ls, mk, lw, dx in kl_specs:
        means = np.array([kl_by_arm[arm][1]["mean"], kl_by_arm[arm][2]["mean"]])
        sems = np.array([kl_by_arm[arm][1]["sem"], kl_by_arm[arm][2]["sem"]])
        ax_a.errorbar(
            xa + dx,
            means,
            yerr=sems,
            color=col,
            ls=ls,
            lw=lw,
            marker=mk,
            markersize=3.8,
            elinewidth=0.75,
            capsize=2.0,
            capthick=0.75,
            label=lbl,
            zorder=4 if arm == "joint_distilled" else 3,
        )
    ax_a.text(1.50, 1.318, "联合: $1.52\\rightarrow 1.46$", fontsize=7.2, fontweight="bold", color=P["hero"], ha="center", va="bottom")
    ax_a.legend(
        loc="lower center",
        bbox_to_anchor=(0.54, 1.01),
        ncol=2,
        fontsize=7.2,
        frameon=False,
        columnspacing=0.55,
        handlelength=1.05,
        handletextpad=0.25,
        labelspacing=0.24,
    )
    ax_a.set_xlim(0.70, 2.30)
    ax_a.set_ylim(1.29, 1.75)
    ax_a.set_xticks([1, 2])
    ax_a.set_xticklabels(["第1轮", "第2轮"], fontsize=7.4)
    ax_a.set_yticks([1.35, 1.50, 1.65])
    ax_a.set_xlabel("阶段 I：DAgger 蒸馏轮次")
    ax_a.set_ylabel("教师前向 KL 散度")

    # Panel (b): Full Two-Stage Lifecycle Closed-Loop Net Environment Reward R_env
    style_redesign_axis(ax_b, grid="none")
    add_panel_tag(ax_b, "(b)", y_offset_pt=26.0)
    ax_b.add_patch(Rectangle((-1.28, 340.0), 1.28, 455.0, facecolor=P["dist_light"], alpha=0.50, edgecolor="none", zorder=1))
    ax_b.plot([0.0, 0.0], [340.0, 795.0], color=P["border"], ls="--", lw=0.75, zorder=2)

    prior_joint = rw_by_arm["joint_rl"][0]
    prior_decomp = rw_by_arm["decomposed_rl"][0]
    xs_ppo = np.array([0.0, 1.0, 2.0, 3.0, 4.0])

    warm_specs = [
        ("joint_rl_finetuned", prior_joint, "联合微调", P["hero"], "-", "o", 1.55, True),
        ("decomposed_rl_finetuned", prior_decomp, "去耦微调", P["distilled"], "--", "s", 1.15, False),
    ]
    for arm, prior_pt, lbl, col, ls, mk, lw, show_band in warm_specs:
        # Stage I jump (-1 -> 0)
        y_jump = np.array([prior_pt["val_mean"], rw_by_arm[arm][0]["val_mean"]])
        ax_b.plot([-1.0, 0.0], y_jump, color=col, ls=":", lw=1.15, zorder=3)
        ax_b.scatter([-1.0], [prior_pt["val_mean"]], marker=mk, s=14, facecolor="white", edgecolor=col, linewidth=0.9, zorder=4)
        # Stage II PPO fine-tuning (0..4)
        means = np.array([rw_by_arm[arm][k]["val_mean"] for k in range(5)])
        sems = np.array([rw_by_arm[arm][k]["val_sem"] for k in range(5)])
        if show_band:
            ax_b.fill_between(xs_ppo, means - sems, means + sems, color=col, alpha=0.15, edgecolor="none", zorder=2)
        ax_b.plot(xs_ppo, means, color=col, ls=ls, lw=lw, marker=mk, markersize=3.8, label=lbl, zorder=4)

    cold_specs = [
        ("joint_rl", "联合冷启", P["comparator"], "-", "^", 1.25, True),
        ("decomposed_rl", "去耦冷启", P["muted"], ":", "d", 1.10, False),
    ]
    for arm, lbl, col, ls, mk, lw, show_band in cold_specs:
        means = np.array([rw_by_arm[arm][k]["val_mean"] for k in range(5)])
        sems = np.array([rw_by_arm[arm][k]["val_sem"] for k in range(5)])
        if show_band:
            ax_b.fill_between(xs_ppo, means - sems, means + sems, color=col, alpha=0.14, edgecolor="none", zorder=2)
        ax_b.plot(xs_ppo, means, color=col, ls=ls, lw=lw, marker=mk, markersize=3.6, label=lbl, zorder=3)

    ax_b.text(-0.65, 760.0, "阶段I", fontsize=7.2, color=P["distilled"], ha="center", va="center")
    ax_b.text(2.15, 590.0, "蒸馏 $+288.1$", fontsize=7.2, color=P["distilled"], ha="center", va="center")
    ax_b.text(2.15, 515.0, "微调 $+62.6$", fontsize=7.2, fontweight="bold", color=P["hero"], ha="center", va="center")
    ax_b.legend(
        loc="lower center",
        bbox_to_anchor=(0.54, 1.01),
        ncol=2,
        fontsize=7.2,
        frameon=False,
        columnspacing=0.55,
        handlelength=1.05,
        handletextpad=0.25,
        labelspacing=0.24,
    )
    ax_b.set_xlim(-1.35, 4.30)
    ax_b.set_ylim(330.0, 815.0)
    ax_b.set_xticks([-1, 0, 1, 2, 3, 4])
    ax_b.set_xticklabels(["先验", "0", "1", "2", "3", "4"], fontsize=7.2)
    ax_b.set_yticks([400, 500, 600, 700, 800])
    ax_b.set_xlabel("训练阶段与 PPO 更新轮次")
    ax_b.set_ylabel("闭环回合净奖励 $R_{\\mathrm{env}}$")

    # Panel (c): Stage II Online Rollout Shaped Return Grouped by Homogeneous Clusters R1 & R2
    style_redesign_axis(ax_c, grid="none")
    add_panel_tag(ax_c, "(c)", y_offset_pt=26.0)
    ax_c.plot([-0.28, 3.08], [0.0, 0.0], color=P["crimson"], ls=":", lw=0.80, zorder=1)
    ax_c.plot([1.40, 1.40], [-205.0, 295.0], color=P["grid"], ls="--", lw=0.75, zorder=1)

    tr_specs = [
        ("joint_rl_finetuned", "联合微调", P["hero"], "-", "o", 1.50, True),
        ("decomposed_rl_finetuned", "去耦微调", P["distilled"], "--", "s", 1.15, False),
        ("joint_rl", "联合冷启", P["comparator"], "-", "^", 1.25, True),
        ("decomposed_rl", "去耦冷启", P["muted"], ":", "d", 1.10, False),
    ]
    x_r1 = np.array([0.0, 0.85])
    x_r2 = np.array([1.95, 2.80])
    for arm, lbl, col, ls, mk, lw, show_band in tr_specs:
        m_r1 = np.array([rw_by_arm[arm][1]["tr_mean"], rw_by_arm[arm][3]["tr_mean"]])
        s_r1 = np.array([rw_by_arm[arm][1]["tr_sem"], rw_by_arm[arm][3]["tr_sem"]])
        m_r2 = np.array([rw_by_arm[arm][2]["tr_mean"], rw_by_arm[arm][4]["tr_mean"]])
        s_r2 = np.array([rw_by_arm[arm][2]["tr_sem"], rw_by_arm[arm][4]["tr_sem"]])
        if show_band:
            ax_c.fill_between(x_r1, m_r1 - s_r1, m_r1 + s_r1, color=col, alpha=0.14, edgecolor="none", zorder=2)
            ax_c.fill_between(x_r2, m_r2 - s_r2, m_r2 + s_r2, color=col, alpha=0.14, edgecolor="none", zorder=2)
        ax_c.plot(x_r1, m_r1, color=col, ls=ls, lw=lw, marker=mk, markersize=3.6, label=lbl, zorder=3)
        ax_c.plot(x_r2, m_r2, color=col, ls=ls, lw=lw, marker=mk, markersize=3.6, zorder=3)

    ax_c.text(0.425, 266.0, "簇 R1", fontsize=7.2, color=P["ink"], ha="center", va="bottom")
    ax_c.text(2.375, 266.0, "簇 R2", fontsize=7.2, color=P["ink"], ha="center", va="bottom")
    ax_c.legend(
        loc="lower center",
        bbox_to_anchor=(0.54, 1.01),
        ncol=2,
        fontsize=7.2,
        frameon=False,
        columnspacing=0.55,
        handlelength=1.05,
        handletextpad=0.25,
        labelspacing=0.24,
    )
    ax_c.set_xlim(-0.32, 3.12)
    ax_c.set_ylim(-215.0, 308.0)
    ax_c.set_xticks([0.0, 0.85, 1.95, 2.80])
    ax_c.set_xticklabels(["轮1", "轮3", "轮2", "轮4"], fontsize=7.2)
    ax_c.set_yticks([-200, -100, 0, 100, 200])
    ax_c.set_xlabel("同分布训练簇内 PPO 轮次")
    ax_c.set_ylabel("采样塑形回报 $\\hat{R}_{\\mathrm{shape}}$")

    return export_redesign_figure(
        fig,
        "fig5_08_two_stage_reward_convergence",
        repo_root=REPO_ROOT,
        output_dirs=OUT_DIRS,
        qa_dir=QA_DIR,
        axes=[ax_a, ax_b, ax_c],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Chapter 5 redesigned thesis figures.")
    parser.add_argument("--only", nargs="*", default=None, help="Optional substring filter on figure stems")
    args = parser.parse_args()

    builders = [
        ("fig5_00_system_closed_loop_workflow", build_fig5_00_system_closed_loop_workflow),
        ("fig5_01_burst_tandem_edf", build_fig5_01_burst_tandem_edf),
        ("fig5_02_equivariant_dual_branch", build_fig5_02_equivariant_dual_branch),
        ("fig5_03_distill_crn_mpc_framework", build_fig5_03_distill_crn_mpc_framework),
        ("fig5_04_main_confirmation_effects", build_fig5_04_main_confirmation_effects),
        ("fig5_05_training_counterfactual_coupling", build_fig5_05_training_counterfactual_coupling),
        ("fig5_06_cohort_peak_queue_dynamics", build_fig5_06_cohort_peak_queue_dynamics),
        ("fig5_07_decision_cost_pareto", build_fig5_07_decision_cost_pareto),
        ("fig5_08_two_stage_reward_convergence", build_fig5_08_two_stage_reward_convergence),
    ]
    results = []
    for stem, fn in builders:
        if args.only and not any(tok in stem for tok in args.only):
            continue
        results.append(fn())
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
