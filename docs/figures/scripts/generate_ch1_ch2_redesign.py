#!/usr/bin/env python3
"""Generate Chapter 1 and Chapter 2 redesigned figures (Figs 1-1, 2-1, 2-2, 2-3).

Canvas width is locked 1:1 to SYSU master's thesis \\textwidth = 146.6 mm (415.56 pt).
All outputs pass SVG schematic audit, panel alignment gate, PDF glyph floor (>= 5 pt),
and PyMuPDF rendered collision checks.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from paths import REPO_ROOT

sys.path.insert(0, str(Path(__file__).resolve().parent))
from svg_schematic_builder import SchematicCanvas
from thesis_figure_style import (
    REDESIGN_PALETTE as P,
    TEXTWIDTH_IN,
    add_panel_tag,
    export_redesign_figure,
    setup_redesign_style,
    style_redesign_axis,
)

OUT_DIRS = [
    REPO_ROOT / "docs" / "figures",
    REPO_ROOT / "output" / "thesis_figure_redesign_20261112" / "deliverables",
]
QA_DIR = REPO_ROOT / "output" / "thesis_figure_redesign_20261112" / "validation"


def build_fig1_01_roadmap() -> dict[str, object]:
    """图 1-1：论文章节安排与总体技术路线组织结构图（自顶向下五层章节架构，仅保留各章大标题）。"""
    c = SchematicCanvas(height_mm=112.2)

    chapter_blue = "#2B5B9E"
    card_bg = "#E9EFF6"
    card_stroke = "#2B5B9E"
    group_stroke = "#3B6FB6"
    arrow_col = P["ink"]
    cx = c.w / 2.0  # 207.78 pt

    def draw_chapter_card(
        x: float,
        y: float,
        w: float,
        h: float,
        chap_chars: tuple[str, ...] | None,
        title: str,
        *,
        strip_w: float = 22.0,
        title_size: float = 8.8,
        line_step: float = 12.2,
    ) -> None:
        c.ax.add_patch(
            Rectangle(
                (x, y),
                w,
                h,
                facecolor=card_bg,
                edgecolor=card_stroke,
                linewidth=0.95,
                joinstyle="miter",
                zorder=2.2,
            )
        )
        if chap_chars:
            c.ax.add_patch(
                Rectangle(
                    (x, y),
                    strip_w,
                    h,
                    facecolor=chapter_blue,
                    edgecolor=card_stroke,
                    linewidth=0.95,
                    joinstyle="miter",
                    zorder=2.5,
                )
            )
            mid_y = y + h / 2.0
            step_y = 9.2
            offsets = [(i - (len(chap_chars) - 1) / 2.0) * step_y for i in range(len(chap_chars))]
            for ch, dy in zip(chap_chars, offsets):
                c.text(
                    x + strip_w / 2.0,
                    mid_y + dy,
                    ch,
                    fontsize=8.0,
                    color="#FFFFFF",
                    bold=True,
                    zorder=3.0,
                )
            rx = x + strip_w
            rw = w - strip_w
        else:
            rx = x
            rw = w

        rcx = rx + rw / 2.0
        mid_y = y + h / 2.0
        title_lines = [ln for ln in title.split("\n") if ln]
        offsets = [(i - (len(title_lines) - 1) / 2.0) * line_step for i in range(len(title_lines))]
        for ln, dy in zip(title_lines, offsets):
            c.text(rcx, mid_y + dy, ln, fontsize=title_size, color=P["ink"], bold=True, zorder=3.0)

    def draw_group_frame(x: float, y: float, w: float, h: float, label: str) -> None:
        c.ax.add_patch(
            Rectangle(
                (x, y),
                w,
                h,
                facecolor="none",
                edgecolor=group_stroke,
                linewidth=0.95,
                linestyle=(0, (5.0, 3.2)),
                joinstyle="miter",
                zorder=1.2,
            )
        )
        c.text(
            x + 8.5,
            y + 5.5,
            label,
            fontsize=8.4,
            color=chapter_blue,
            bold=True,
            ha="left",
            va="top",
            zorder=2.0,
        )

    # 1. Chapter 1: Introduction
    w1, h1 = 164.0, 36.0
    x1, y1 = cx - w1 / 2.0, 6.0
    draw_chapter_card(
        x1,
        y1,
        w1,
        h1,
        ("第", "一", "章"),
        "绪　论",
        title_size=9.0,
    )

    # Group 1: System Modeling & Evaluation Foundation (Chapter 2)
    draw_group_frame(10.0, 52.0, c.w - 20.0, 64.0, "系统建模与评价基础")
    w2, h2 = 256.0, 36.0
    x2, y2 = cx - w2 / 2.0, 71.0
    draw_chapter_card(
        x2,
        y2,
        w2,
        h2,
        ("第", "二", "章"),
        "无人机集群空地协同计算系统建模与分析",
        title_size=8.8,
    )
    c.arrow((cx, y1 + h1 + 0.5), (cx, y2 - 0.5), color=arrow_col, lw=1.05)

    # Group 2: Cooperative Planning, Allocation & Dynamic Queuing Control (Chapters 3, 4, 5)
    draw_group_frame(10.0, 127.0, c.w - 20.0, 138.5, "协同规划与控制方法研究")

    w34, h34 = 181.0, 39.0
    x3, y34 = 16.0, 158.0
    x4 = c.w - 16.0 - w34
    cx3 = x3 + w34 / 2.0
    cx4 = x4 + w34 / 2.0

    draw_chapter_card(
        x3,
        y34,
        w34,
        h34,
        ("第", "三", "章"),
        "无人机集群\n需求感知协同轨迹规划",
        strip_w=21.0,
        title_size=8.8,
    )
    draw_chapter_card(
        x4,
        y34,
        w34,
        h34,
        ("第", "四", "章"),
        "跨机资源竞争下的\n无人机集群计算任务分配",
        strip_w=21.0,
        title_size=8.8,
    )

    # Split connector: Ch 2 -> Ch 3 & Ch 4 (clean miter corners via ortho_arrow + stem)
    y_split = 146.5
    c.line((cx, y2 + h2 + 0.5), (cx, y_split), color=arrow_col, lw=1.05, zorder=3.0)
    c.ortho_arrow([(cx, y_split), (cx3, y_split), (cx3, y34 - 0.5)], color=arrow_col, lw=1.05)
    c.ortho_arrow([(cx, y_split), (cx4, y_split), (cx4, y34 - 0.5)], color=arrow_col, lw=1.05)

    # Horizontal handoff arrow: Ch 3 -> Ch 4
    mid_y34 = y34 + h34 / 2.0
    c.arrow((x3 + w34 + 0.6, mid_y34), (x4 - 0.6, mid_y34), color=arrow_col, lw=1.05)

    # Chapter 5: Dynamic Queuing Joint Control
    w5, h5 = 292.0, 36.0
    x5, y5 = cx - w5 / 2.0, 220.0
    draw_chapter_card(
        x5,
        y5,
        w5,
        h5,
        ("第", "五", "章"),
        "动态排队服务中的规划蒸馏与反事实辅助协同控制",
        title_size=8.8,
    )

    # Merge connector: Ch 3 & Ch 4 -> Ch 5 (clean orthogonal polyline + arrow)
    y_merge = 208.0
    c.ax.plot(
        [cx3, cx3, cx4, cx4],
        [y34 + h34 + 0.5, y_merge, y_merge, y34 + h34 + 0.5],
        color=arrow_col,
        linewidth=1.05,
        solid_joinstyle="miter",
        solid_capstyle="butt",
        zorder=3.0,
    )
    c.arrow((cx, y_merge), (cx, y5 - 0.5), color=arrow_col, lw=1.05)

    # Conclusion
    w6, h6 = 164.0, 34.0
    x6, y6 = cx - w6 / 2.0, 278.0
    draw_chapter_card(
        x6,
        y6,
        w6,
        h6,
        None,
        "结　论",
        title_size=9.0,
    )
    c.arrow((cx, y5 + h5 + 0.5), (cx, y6 - 0.5), color=arrow_col, lw=1.05)

    return c.export("fig1_01_thesis_roadmap", repo_root=REPO_ROOT, output_dirs=OUT_DIRS, qa_dir=QA_DIR)


def _draw_uav_icon(
    ax: plt.Axes,
    cx: float,
    cy: float,
    scale: float = 1.0,
    color: str = "#1F2328",
    zorder: float = 4.5,
) -> None:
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


def build_fig2_01_spatial_kinematics() -> dict[str, object]:
    """图 2-1：三维端—空—地协同三频段几何架构与离散机动安全间距修复机理。"""
    c = SchematicCanvas(height_mm=83.0, font_size=8.0)

    # ==================== Panel (a): 3D air-ground spatial architecture & 3-band links ====================
    c.panel_tag(4.0, 4.0, "(a)")

    # Compact two-row semantic legend for Panel (a)
    ly1, ly2 = 10.5, 23.0
    c.ax.add_patch(Circle((26.0, ly1), radius=2.2, facecolor=P["success"], edgecolor="none", zorder=4.0))
    c.text(31.0, ly1, "已覆盖终端", fontsize=7.2, ha="left")
    c.ax.add_patch(
        Circle((84.0, ly1), radius=2.2, facecolor="#FFFFFF", edgecolor=P["comparator"], lw=0.90, zorder=4.0)
    )
    c.text(89.0, ly1, "未覆盖终端", fontsize=7.2, ha="left")
    c.line((140.0, ly1), (153.0, ly1), color=P["hero"], lw=1.35, ls="-")
    c.text(156.0, ly1, "上行 $B^{\\mathrm{edge}}$", fontsize=7.2, ha="left")

    c.line((24.0, ly2), (37.0, ly2), color=P["distilled"], lw=1.30, ls="--")
    c.text(40.0, ly2, "机间 $B^{\\mathrm{inter}}$", fontsize=7.2, ha="left")
    c.line((94.0, ly2), (107.0, ly2), color="#B8621B", lw=1.30, ls="-.")
    c.text(110.0, ly2, "回传 $B^{\\mathrm{bh}}$", fontsize=7.2, ha="left")
    c.line((156.0, ly2), (169.0, ly2), color=P["prior"], lw=0.95, ls="--")
    c.text(172.0, ly2, "可行域 $\\mathcal{Q}$", fontsize=7.2, ha="left")

    # Oblique 3D ground plane P(u, v) = p00 + u * vec_u + v * vec_v (bbox x in [16, 186])
    p00 = np.array([54.0, 146.0])
    vec_u = np.array([132.0, 0.0])
    vec_v = np.array([-38.0, 62.0])

    def gnd_pt(u: float, v: float) -> tuple[float, float]:
        pt = p00 + u * vec_u + v * vec_v
        return float(pt[0]), float(pt[1])

    outer_quad = [gnd_pt(0.0, 0.0), gnd_pt(1.0, 0.0), gnd_pt(1.0, 1.0), gnd_pt(0.0, 1.0)]
    c.ax.add_patch(Polygon(outer_quad, closed=True, facecolor="#F8FAFC", edgecolor=P["ink"], lw=0.95, zorder=1.2))

    # Feasible domain Q = [50, 650]^2 inside [0, 700]^2
    q_lo, q_hi = 50.0 / 700.0, 650.0 / 700.0
    inner_quad = [gnd_pt(q_lo, q_lo), gnd_pt(q_hi, q_lo), gnd_pt(q_hi, q_hi), gnd_pt(q_lo, q_hi)]
    c.ax.add_patch(
        Polygon(inner_quad, closed=True, facecolor="none", edgecolor=P["prior"], lw=0.82, ls="--", zorder=1.5)
    )
    qx, qy = gnd_pt(0.87, 0.17)
    c.text(qx, qy, "$\\mathcal{Q}$", fontsize=7.3, color=P["prior"], bold=True)

    # 3D X, Y, Z coordinate axes and area span
    c.arrow((54.0, 146.0), (54.0, 48.0), color=P["ink"], lw=0.95, head_len=4.6, head_half_w=2.0)
    c.text(54.0, 40.5, "$Z$", fontsize=7.5, bold=True)
    c.arrow((186.0, 146.0), (203.0, 146.0), color=P["ink"], lw=0.95, head_len=4.6, head_half_w=2.0)
    c.text(209.0, 146.0, "$X$", fontsize=7.5, bold=True)
    c.arrow((16.0, 208.0), (8.2, 220.6), color=P["ink"], lw=0.95, head_len=4.6, head_half_w=2.0)
    c.text(4.5, 225.5, "$Y$", fontsize=7.5, bold=True)
    c.text(83.0, 220.5, "$L_{\\mathrm{area}}=700\\,\\mathrm{m}$", fontsize=7.3)

    # Disjoint ground coverage ellipses (well separated horizontally so uplink beams never cross UAV icons)
    g1x, g1y = gnd_pt(0.24, 0.67)
    g2x, g2y = gnd_pt(0.52, 0.19)
    g3x, g3y = gnd_pt(0.82, 0.69)

    c.ax.add_patch(
        Ellipse(
            (g1x, g1y),
            width=40.0,
            height=15.6,
            facecolor=P["hero_light"],
            edgecolor=P["hero"],
            lw=0.88,
            alpha=0.72,
            zorder=1.8,
        )
    )
    c.ax.add_patch(
        Ellipse(
            (g2x, g2y),
            width=36.0,
            height=13.6,
            facecolor=P["hero_light"],
            edgecolor=P["hero"],
            lw=0.80,
            alpha=0.58,
            zorder=1.7,
        )
    )
    c.ax.add_patch(
        Ellipse(
            (g3x, g3y),
            width=40.0,
            height=15.6,
            facecolor=P["hero_light"],
            edgecolor=P["hero"],
            lw=0.88,
            alpha=0.72,
            zorder=1.8,
        )
    )

    # UAV positions strictly above their coverage ellipse centers (altitude H = 100 m)
    u1x, u1y = g1x, 108.0
    u2x, u2y = g2x, 82.0
    u3x, u3y = g3x, 110.0

    # Translucent access coverage cones
    c.ax.add_patch(
        Polygon(
            [(u1x, u1y + 2.5), (g1x - 19.5, g1y), (g1x + 19.5, g1y)],
            closed=True,
            facecolor=P["hero_light"],
            edgecolor="none",
            alpha=0.34,
            zorder=1.6,
        )
    )
    c.ax.add_patch(
        Polygon(
            [(u2x, u2y + 2.5), (g2x - 17.5, g2y), (g2x + 17.5, g2y)],
            closed=True,
            facecolor=P["hero_light"],
            edgecolor="none",
            alpha=0.22,
            zorder=1.55,
        )
    )
    c.ax.add_patch(
        Polygon(
            [(u3x, u3y + 2.5), (g3x - 19.5, g3y), (g3x + 19.5, g3y)],
            closed=True,
            facecolor=P["hero_light"],
            edgecolor="none",
            alpha=0.34,
            zorder=1.6,
        )
    )

    # Coverage radius R_c = 100 m callout strictly outside ground plane bbox (x >= 188 > 186)
    c.line((g3x + 20.0, g3y), (186.5, g3y), color=P["hero"], lw=0.72, ls=":", zorder=2.5)
    c.text(188.5, g3y, "$R_c=100\\,\\mathrm{m}$", fontsize=7.2, color=P["hero"], bold=True, ha="left")

    # Altitude dimension H = 100 m on far left (label placed cleanly above ground quad)
    c.line((32.0, u1y), (43.5, u1y), color=P["prior"], lw=0.65, ls=":")
    c.line((32.0, g1y), (40.0, g1y), color=P["prior"], lw=0.65, ls=":")
    c.arrow((35.0, g1y - 1.0), (35.0, u1y + 1.0), color=P["prior"], lw=0.82, head_len=4.0, head_half_w=1.7)
    c.arrow((35.0, u1y + 1.0), (35.0, g1y - 1.0), color=P["prior"], lw=0.82, head_len=4.0, head_half_w=1.7)
    c.text(17.0, 121.5, "$H=$", fontsize=7.2, color=P["ink"])
    c.text(17.0, 131.5, "$100\\,\\mathrm{m}$", fontsize=7.2, color=P["ink"])

    # Central MBS lattice tower cleanly positioned between UAV 1 and UAV 3 discs
    gmx, gmy = gnd_pt(0.47, 0.59)
    c.ax.add_patch(
        Polygon(
            [(gmx - 4.8, gmy), (gmx + 4.8, gmy), (gmx + 1.5, gmy - 18.5), (gmx - 1.5, gmy - 18.5)],
            closed=True,
            facecolor="#E2E8F0",
            edgecolor=P["ink"],
            lw=0.85,
            zorder=3.0,
        )
    )
    c.ax.add_patch(Circle((gmx, gmy - 20.0), radius=2.0, facecolor="#D97706", edgecolor=P["ink"], lw=0.65, zorder=3.4))
    c.text(gmx, gmy + 8.5, "MBS", fontsize=7.2, bold=True)

    # Ground UEs: covered (solid green) & uncovered (hollow orange)
    covered_ues = (
        (g1x - 7.2, g1y - 1.2),
        (g1x + 5.2, g1y + 2.0),
        (g1x + 0.4, g1y - 3.0),
        (g2x - 4.8, g2y + 1.0),
        (g2x + 5.2, g2y - 1.5),
        (g3x - 5.8, g3y + 1.5),
        (g3x + 5.8, g3y - 1.8),
        (g3x + 1.2, g3y + 2.8),
    )
    for ux_pt, uy_pt in covered_ues:
        c.ax.add_patch(Circle((ux_pt, uy_pt), radius=1.9, facecolor=P["success"], edgecolor="none", zorder=2.6))
    for wx_pt, wy_pt in ((31.5, 197.5), (84.0, 160.0), (159.5, 169.5)):
        c.ax.add_patch(
            Circle((wx_pt, wy_pt), radius=2.1, facecolor="#FFFFFF", edgecolor=P["comparator"], lw=0.85, zorder=2.6)
        )

    # Orthogonal three-band wireless links
    c.line((g1x + 5.2, g1y + 2.0), (u1x, u1y + 2.5), color=P["hero"], lw=1.22, ls="-", zorder=2.8)
    c.line((g2x - 4.8, g2y + 1.0), (u2x, u2y + 2.5), color=P["hero"], lw=1.05, ls="-", zorder=2.7)
    c.line((g3x + 5.8, g3y - 1.8), (u3x, u3y + 2.5), color=P["hero"], lw=1.20, ls="-", zorder=2.8)
    c.line((u1x + 3.0, u1y + 2.5), (gmx - 1.0, gmy - 19.5), color="#B8621B", lw=1.22, ls="-.", zorder=2.8)
    c.line((u1x + 8.0, u1y - 2.5), (u2x - 8.0, u2y + 2.5), color=P["distilled"], lw=1.28, ls="--", zorder=2.9)
    c.text(85.0, 82.0, "$d_{uv}\\leq R_s$", fontsize=7.2, color=P["distilled"], bold=True)

    # Safety spacing bar d_min = 2 R_c = 200 m above UAV 1 & UAV 2
    c.line((u1x, 65.5), (u1x, u1y - 7.5), color=P["crimson"], lw=0.55, ls=":", zorder=2.2)
    c.line((u2x, 65.5), (u2x, u2y - 7.5), color=P["crimson"], lw=0.55, ls=":", zorder=2.2)
    c.arrow((u1x, 63.0), (u2x, 63.0), color=P["crimson"], lw=0.90, head_len=4.2, head_half_w=1.8)
    c.arrow((u2x, 63.0), (u1x, 63.0), color=P["crimson"], lw=0.90, head_len=4.2, head_half_w=1.8)
    c.text(0.5 * (u1x + u2x) + 5.0, 53.5, "$d_{\\min}=2R_c=200\\,\\mathrm{m}$", fontsize=7.2, color=P["crimson"], bold=True)

    # Multirotor UAV icons & motion displacement vector delta_u(t)
    _draw_uav_icon(c.ax, u1x, u1y, scale=0.90, color=P["ink"], zorder=4.2)
    _draw_uav_icon(c.ax, u2x, u2y, scale=0.86, color=P["ink"], zorder=4.2)
    _draw_uav_icon(c.ax, u3x, u3y, scale=0.90, color=P["ink"], zorder=4.2)
    c.text(47.0, u1y - 12.5, "$\\mathbf{q}_u(t)$", fontsize=7.2, bold=True, ha="right")

    c.arrow((u3x + 9.0, u3y - 1.5), (173.5, u3y - 8.5), color=P["hero"], lw=1.18, head_len=4.6, head_half_w=2.0)
    c.ax.add_patch(Circle((177.0, u3y - 9.2), radius=2.6, facecolor="none", edgecolor=P["hero"], lw=0.82, ls="--", zorder=4.0))
    c.text(175.5, u3y - 19.5, "$\\delta_u(t)$", fontsize=7.3, color=P["hero"], bold=True)

    # ==================== Panel (b): Safety-distance trajectory d(tau) under raw proposal vs repair E(.) ====================
    c.panel_tag(232.0, 4.0, "(b)")
    ax_b = c.fig.add_axes([0.642, 0.165, 0.338, 0.675])
    style_redesign_axis(ax_b, grid="none", box=True)

    tau = np.linspace(0.0, 1.0, 201)
    q1_0 = np.array([200.0, 300.0])
    q2_0 = np.array([404.0, 300.0])
    q1_raw = q1_0 + np.array([14.0, 3.0])
    q2_raw = q2_0 + np.array([-14.0, -3.0])

    mid = 0.5 * (q1_raw + q2_raw)
    unit_vec = (q2_raw - q1_raw) / np.linalg.norm(q2_raw - q1_raw)
    q1_rep = mid - 100.0 * unit_vec
    q2_rep = mid + 100.0 * unit_vec

    d_raw = np.linalg.norm(
        ((1 - tau)[:, None] * q1_0 + tau[:, None] * q1_raw)
        - ((1 - tau)[:, None] * q2_0 + tau[:, None] * q2_raw),
        axis=1,
    )
    d_rep = np.linalg.norm(
        ((1 - tau)[:, None] * q1_0 + tau[:, None] * q1_rep)
        - ((1 - tau)[:, None] * q2_0 + tau[:, None] * q2_rep),
        axis=1,
    )
    d_hov = np.full_like(tau, float(np.linalg.norm(q2_0 - q1_0)))

    ax_b.set_xlim(0.0, 1.06)
    ax_b.set_ylim(172.0, 214.0)
    ax_b.add_patch(
        Rectangle((0.0, 172.0), 1.06, 28.0, facecolor="#FADBD8", edgecolor="none", alpha=0.40, zorder=0.5)
    )
    ax_b.plot([0.0, 1.06], [200.0, 200.0], color=P["crimson"], lw=1.05, ls="--", zorder=2)
    ax_b.plot(tau, d_raw, color=P["comparator"], lw=1.35, ls="-.", label="原始提案", zorder=3)
    ax_b.plot(tau, d_rep, color=P["hero"], lw=1.55, ls="-", label="对称推离 $\\mathcal{E}$", zorder=4)
    ax_b.plot(tau, d_hov, color=P["distilled"], lw=1.2, ls=":", label="悬停回退", zorder=3.5)

    ax_b.scatter([1.0], [d_raw[-1]], s=18, color=P["comparator"], zorder=5)
    ax_b.scatter([1.0], [d_rep[-1]], s=18, color=P["hero"], zorder=5)

    ax_b.text(0.05, 183.0, "碰撞禁区 $d(\\tau)<200\\,\\mathrm{m}$", fontsize=7.4, color=P["crimson"], ha="left", va="center")
    ax_b.text(0.92, 174.5, "$176.1\\,\\mathrm{m}$", fontsize=7.4, color=P["comparator"], ha="right", va="bottom")
    ax_b.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_b.set_yticks([175, 185, 200, 210])
    ax_b.set_xlabel("宏时隙归一化运动进度 $\\tau\\in[0,1]$", fontsize=7.8)
    ax_b.set_ylabel("机间水平距离 $d_{uv}(\\tau)$ ($\\mathrm{m}$)", fontsize=7.8)
    ax_b.legend(
        loc="lower center",
        bbox_to_anchor=(0.48, 1.02),
        ncol=3,
        fontsize=7.2,
        frameon=False,
        handlelength=1.20,
        handletextpad=0.20,
        columnspacing=0.45,
    )

    return c.export(
        "fig2_01_spatial_kinematics",
        repo_root=REPO_ROOT,
        output_dirs=OUT_DIRS,
        qa_dir=QA_DIR,
    )


def build_fig2_02_execution_contention() -> dict[str, object]:
    """图 2-2：请求接入后三级执行路径分流与通信—计算资源竞争耦合关系。"""
    c = SchematicCanvas(height_mm=79.0)

    c.container(
        8.0,
        6.0,
        106.0,
        188.0,
        "1. 自然接入与上行",
        stroke=P["border"],
        fill=P["panel_bg"],
    )
    c.box(
        14.0,
        32.0,
        94.0,
        44.0,
        "已覆盖服务请求",
        "$(L_m, C_m, D_m, s_m)$",
        stroke=P["ink"],
    )
    c.box(
        14.0,
        93.0,
        94.0,
        45.0,
        "空地上行接入",
        "等时分 $B^{\\mathrm{edge}}/N_{\\mathrm{act}}$",
        fill=P["hero_light"],
        stroke=P["hero"],
    )
    c.box(
        14.0,
        150.0,
        94.0,
        36.0,
        "接入无人机 $u\\in\\mathcal{U}$",
        "路由指定 $b_m\\in\\mathcal{J}$",
        stroke=P["hero"],
        bold_title=True,
    )
    c.arrow((61.0, 76.5), (61.0, 92.5), color=P["hero"], lw=1.1)
    c.arrow((61.0, 138.5), (61.0, 149.5), color=P["hero"], lw=1.1)

    # Middle column: 3 execution paths (w=160 pt -> inner 150 pt -> max 18 CJK chars)
    c.container(
        124.0,
        6.0,
        162.0,
        188.0,
        "2. 三类异构执行路径",
        stroke=P["hero"],
        fill="#F8FBFF",
        title_color=P["hero"],
    )
    c.box(
        131.0,
        30.0,
        148.0,
        46.0,
        "路径 I：本地执行 ($b_m=u$)",
        "未命中时回源拉取镜像 $B_s$",
        stroke=P["hero"],
    )
    c.box(
        131.0,
        85.0,
        148.0,
        46.0,
        "路径 II：邻机中继 ($b_m=j$)",
        "机间链路 $B^{\\mathrm{inter}}$ ($d_{uj}\\leq R_s$)",
        stroke=P["distilled"],
    )
    c.box(
        131.0,
        140.0,
        148.0,
        45.0,
        "路径 III：宏站回传 ($b_m=\\mathrm{MBS}$)",
        "经回传链路 $B^{\\mathrm{bh}}$ 至全库宏站",
        stroke=P["comparator"],
    )

    c.ortho_arrow([(108.5, 169.5), (118.0, 169.5), (118.0, 53.0), (130.5, 53.0)], color=P["hero"], lw=1.05)
    c.ortho_arrow([(108.5, 169.5), (118.0, 169.5), (118.0, 108.0), (130.5, 108.0)], color=P["distilled"], lw=1.05)
    c.arrow((108.5, 169.5), (130.5, 169.5), color=P["comparator"], lw=1.05)

    # Right column: Resource contention & deadline settlement (w=111.5 pt -> box w=97.5 pt)
    c.container(
        296.0,
        6.0,
        111.5,
        188.0,
        "3. 竞争与截止期",
        stroke=P["border"],
        fill=P["panel_bg"],
    )
    c.box(
        303.0,
        30.0,
        97.5,
        46.0,
        "缓存容量竞争",
        "$\\sum h_{j,s}B_s\\leq S_j^{\\mathrm{cache}}$",
        stroke=P["distilled"],
    )
    c.box(
        303.0,
        85.0,
        97.5,
        46.0,
        "节点算力竞争",
        "$F_j/N_j$ 或 EDF",
        fill=P["comp_light"],
        stroke=P["comparator"],
    )
    c.box(
        303.0,
        140.0,
        97.5,
        45.0,
        "截止期满足判定",
        "$T_m\\leq D_m\\Rightarrow S+1$",
        fill=P["dist_light"],
        stroke=P["success"],
        bold_title=True,
    )

    c.arrow((279.5, 53.0), (302.5, 53.0), color=P["hero"], lw=1.0)
    c.arrow((279.5, 108.0), (302.5, 108.0), color=P["distilled"], lw=1.0)
    c.arrow((279.5, 162.5), (302.5, 162.5), color=P["comparator"], lw=1.0)
    c.arrow((351.8, 76.5), (351.8, 84.5), color=P["ink"], lw=1.0)
    c.arrow((351.8, 131.5), (351.8, 139.5), color=P["ink"], lw=1.0)

    c.legend_row(
        209.0,
        [
            ("box:" + P["hero_light"], P["hero"], "通信带宽共享"),
            ("box:" + P["comp_light"], P["comparator"], "节点算力竞争"),
            ("box:" + P["dist_light"], P["success"], "按时完成结算"),
        ],
        x_start=26.0,
        x_end=395.0,
    )
    return c.export("fig2_02_execution_contention", repo_root=REPO_ROOT, output_dirs=OUT_DIRS, qa_dir=QA_DIR)


def build_fig2_03_dual_protocol_accounting() -> dict[str, object]:
    """图 2-3：单时隙批量结算协议与跨时隙持续排队协议对照及全量 DSR 归因口径。"""
    c = SchematicCanvas(height_mm=93.0)

    c.panel_tag(6.0, 5.0, "(a)")
    c.container(
        24.0,
        5.0,
        184.0,
        134.0,
        "协议 I：单时隙批量共享（第 3–4 章）",
        stroke=P["hero"],
        fill="#F8FBFF",
        title_color=P["hero"],
    )
    c.box(
        31.0,
        27.0,
        80.0,
        35.0,
        "时隙 $t$ 到达",
        "未覆盖即失败",
        stroke=P["crimson"],
    )
    c.box(
        120.0,
        27.0,
        81.0,
        35.0,
        "当步等份共享",
        "$f_{m,j}=F_j/N_j$",
        fill=P["hero_light"],
        stroke=P["hero"],
    )
    c.arrow((111.5, 44.5), (119.5, 44.5), color=P["hero"], lw=1.05)

    c.line((31.0, 70.0), (201.0, 70.0), color=P["crimson"], lw=0.90, ls="--")
    c.text(116.0, 79.5, "时隙末队列清零（剥离跨步积压干扰）", fontsize=7.5, color=P["crimson"])

    c.box(
        31.0,
        91.0,
        170.0,
        40.0,
        "时隙 $t+1$ 独立批次重新结算",
        "聚焦前端盲区与同批算力外部性",
        stroke=P["border"],
    )

    # Right protocol container: Protocol II
    c.container(
        218.0,
        5.0,
        189.5,
        134.0,
        "协议 II：持续 EDF 排队（第 5 章）",
        stroke=P["distilled"],
        fill="#F6FCF9",
        title_color=P["distilled"],
    )
    c.box(
        225.0,
        27.0,
        82.0,
        35.0,
        "未覆盖等待池",
        "入圈首次接纳",
        stroke=P["amber"],
    )
    c.box(
        316.0,
        27.0,
        84.5,
        35.0,
        "不可变关联传输",
        "$10\\times 0.1\\,\\mathrm{s}$ 微步",
        stroke=P["distilled"],
    )
    c.arrow((307.5, 44.5), (315.5, 44.5), color=P["distilled"], lw=1.05)

    c.arrow((386.0, 62.5), (386.0, 90.5), color=P["distilled"], lw=1.15)
    c.text(301.0, 76.5, "剩余传输/计算进度跨步保留", fontsize=7.5, color=P["distilled"], bold=True)

    c.box(
        225.0,
        91.0,
        175.5,
        40.0,
        "节点抢占式 EDF 队列 + 排空步",
        "$200$ 到达步 + 至多 $4$ 排空步",
        fill=P["dist_light"],
        stroke=P["distilled"],
    )

    # Panel (b): Full-request conservation & paired cluster inference
    c.panel_tag(6.0, 148.0, "(b)")
    c.container(
        24.0,
        147.0,
        383.5,
        108.0,
        "全量请求守恒分解与同源工作负载簇配对推断（引理 2.3.1）",
        stroke=P["ink"],
        fill=P["panel_bg"],
    )
    c.box(
        32.0,
        171.0,
        88.0,
        38.0,
        "全部生成请求 $G_b$",
        "同源外生工作负载流",
        stroke=P["ink"],
        bold_title=True,
    )
    c.box(
        134.0,
        167.0,
        94.0,
        24.0,
        "自然接纳 $A=\\alpha G$",
        fill=P["hero_light"],
        stroke=P["hero"],
    )
    c.box(
        134.0,
        197.0,
        94.0,
        24.0,
        "未接纳失败 $G-A$",
        fill="#FCE8E6",
        stroke=P["crimson"],
    )
    c.arrow((120.5, 183.0), (133.5, 179.0), color=P["hero"], lw=1.05)
    c.arrow((120.5, 196.0), (133.5, 209.0), color=P["crimson"], lw=1.05)

    c.box(
        242.0,
        167.0,
        157.5,
        24.0,
        "按时完成 $S=\\eta A$ ($\\mathrm{DSR}=\\alpha\\eta$)",
        fill=P["dist_light"],
        stroke=P["success"],
    )
    c.box(
        242.0,
        197.0,
        157.5,
        24.0,
        "接纳后超时 $A-S=(1-\\eta)A$",
        fill=P["comp_light"],
        stroke=P["comparator"],
    )
    c.arrow((228.5, 179.0), (241.5, 179.0), color=P["success"], lw=1.05)
    c.arrow((228.5, 179.0), (241.5, 209.0), color=P["comparator"], lw=1.05)

    c.text(
        215.8,
        238.5,
        "精确对称配对差分：$d_b = \\Delta\\mathrm{DSR}_b = \\bar{\\eta}_b\\Delta\\alpha_b + \\bar{\\alpha}_b\\Delta\\eta_b$  |  按独立种子/工作负载簇构造 $95\\%$ 置信区间",
        fontsize=7.5,
    )
    return c.export("fig2_03_dual_protocol_accounting", repo_root=REPO_ROOT, output_dirs=OUT_DIRS, qa_dir=QA_DIR)


def main() -> None:
    results = [
        build_fig1_01_roadmap(),
        build_fig2_01_spatial_kinematics(),
        build_fig2_02_execution_contention(),
        build_fig2_03_dual_protocol_accounting(),
    ]
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
