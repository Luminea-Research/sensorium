"""Data-Driven Vector SVG Publication Figure Generator for Project Sensorium (V3).

Reads exact empirical metrics and 95% bootstrap confidence intervals from:
  - `v3/results/phase1_revised_holdout_k30.json`
  - `v3/results/phase2_confirmatory_k30.json`
  - `v3/results/phase3_confirmatory_k30.json`
  - `v3/results/phase4_confirmatory_k30.json`
  - `v3/results/v3_revision_statistical_supplements.json`
  - `v3/results/v3_round2_controls_and_sensitivity_k30.json`

Generates nine localized (EN / DE / ZH) academic SVG figures audited for zero text collisions:
  1. `v3/publication/figures/fig0_architecture_{en,de,zh}.svg`
  2. `v3/publication/figures/fig1_phase12_embodied_rebasin_{en,de,zh}.svg`
  3. `v3/publication/figures/fig2_phase34_social_2x2_{en,de,zh}.svg`
"""

from __future__ import annotations

import html
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

V3_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = V3_ROOT / "results"
FIG_DIR = V3_ROOT / "publication" / "figures"

FONT_STACK = "Segoe UI, Microsoft YaHei, PingFang SC, Noto Sans SC, Helvetica, Arial, sans-serif"


def _boot_ci95(vals: list[float], seed: int = 20261208, n_boot: int = 10_000) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(arr)), float(lo), float(hi)


def _estimate_text_px(text: str, font_size: float, bold: bool = False) -> float:
    w = 0.0
    for ch in text:
        if ord(ch) >= 0x2E80:
            w += font_size * 1.02
        elif ch.isupper() or ch in ("M", "W", "@", "%", "Ø", "Δ", "±", "⊗"):
            w += font_size * 0.65
        elif ch in ("i", "l", "I", "1", ".", ",", ":", ";", "·", " ", "!", "|", "(", ")", "[", "]", "/", "-", "+"):
            w += font_size * 0.33
        else:
            w += font_size * 0.54
    if bold:
        w *= 1.06
    return w


def audit_svg_no_overlaps(svg_name: str, svg_xml: str) -> None:
    root = ET.fromstring(svg_xml)
    vb = [float(v) for v in root.attrib["viewBox"].split()]
    vb_w = vb[2]

    cards = []
    for el in root.iter():
        if el.tag.endswith("rect") and el.attrib.get("data-card") == "1":
            cards.append(
                (
                    float(el.attrib["x"]),
                    float(el.attrib["y"]),
                    float(el.attrib["width"]),
                    float(el.attrib["height"]),
                )
            )

    row_spans: list[tuple[float, float, float, str]] = []
    for el in root.iter():
        if not el.tag.endswith("text"):
            continue
        txt = "".join(el.itertext()).strip()
        if not txt:
            continue
        x = float(el.attrib["x"])
        y = float(el.attrib["y"])
        fs = float(el.attrib.get("font-size", "12"))
        bold = el.attrib.get("font-weight", "") in ("600", "700", "bold")
        anchor = el.attrib.get("text-anchor", "start")
        est_w = _estimate_text_px(txt, fs, bold=bold)

        if anchor == "middle":
            x0, x1 = x - est_w / 2.0, x + est_w / 2.0
        elif anchor == "end":
            x0, x1 = x - est_w, x
        else:
            x0, x1 = x, x + est_w

        if x0 < 6 or x1 > vb_w - 6:
            raise AssertionError(f"[{svg_name}] Text '{txt}' ({x0:.1f}..{x1:.1f}) overflows viewBox width {vb_w}")

        enclosing = [
            (rx, ry, rw, rh)
            for (rx, ry, rw, rh) in cards
            if (rx - 2 <= x <= rx + rw + 2) and (ry + 4 <= y <= ry + rh + 2)
        ]
        if enclosing:
            rx, ry, rw, rh = min(enclosing, key=lambda r: r[2] * r[3])
            if x0 < rx + 4 or x1 > rx + rw - 4:
                raise AssertionError(
                    f"[{svg_name}] Text '{txt}' ({x0:.1f}..{x1:.1f}) overflows card ({rx}..{rx+rw})"
                )

        for py, px0, px1, ptxt in row_spans:
            if abs(y - py) < fs * 0.72:
                if not (x1 + 5 <= px0 or px1 + 5 <= x0):
                    raise AssertionError(
                        f"[{svg_name}] Collision at y={y}: '{ptxt}' ({px0:.1f}..{px1:.1f}) vs '{txt}' ({x0:.1f}..{x1:.1f})"
                    )
        row_spans.append((y, x0, x1, txt))


def _map_x(val: float, vmin: float, vmax: float, px0: float, px1: float) -> float:
    frac = (val - vmin) / max(1e-9, (vmax - vmin))
    frac = max(0.0, min(1.0, frac))
    return px0 + frac * (px1 - px0)


def _draw_axis(
    vmin: float,
    vmax: float,
    ticks: list[float],
    px0: float,
    px1: float,
    axis_y: float,
    top_y: float,
    ref_val: float | None = 0.0,
    fmt: str = "{:+.1f}",
    unit_label: str = "",
) -> str:
    parts = [f'<line x1="{px0:.1f}" y1="{axis_y:.1f}" x2="{px1:.1f}" y2="{axis_y:.1f}" stroke="#64748b" stroke-width="1.1"/>']
    if ref_val is not None and vmin <= ref_val <= vmax:
        rx = _map_x(ref_val, vmin, vmax, px0, px1)
        parts.append(
            f'<line x1="{rx:.1f}" y1="{top_y:.1f}" x2="{rx:.1f}" y2="{axis_y:.1f}" '
            f'stroke="#64748b" stroke-width="1.1" stroke-dasharray="3,3"/>'
        )
    for t in ticks:
        tx = _map_x(t, vmin, vmax, px0, px1)
        parts.append(f'<line x1="{tx:.1f}" y1="{axis_y:.1f}" x2="{tx:.1f}" y2="{axis_y + 4:.1f}" stroke="#64748b" stroke-width="1.0"/>')
        lbl = "0" if abs(t) < 1e-9 and "+" in fmt else fmt.format(t)
        parts.append(
            f'<text x="{tx:.1f}" y="{axis_y + 14:.1f}" font-size="9.3" text-anchor="middle" fill="#475569">{html.escape(lbl)}</text>'
        )
    if unit_label:
        mid_x = 0.5 * (px0 + px1)
        parts.append(
            f'<text x="{mid_x:.1f}" y="{axis_y + 26:.1f}" font-size="9.3" font-style="italic" text-anchor="middle" fill="#475569">{html.escape(unit_label)}</text>'
        )
    return "".join(parts)


def _draw_ci_bar_row(
    label: str,
    mean_val: float,
    ci_low: float,
    ci_high: float,
    val_txt: str,
    y: float,
    vmin: float,
    vmax: float,
    px0: float,
    px1: float,
    color: str,
    label_x: float,
    val_x: float,
    ref_val: float = 0.0,
    bar_h: float = 13.5,
) -> str:
    rx = _map_x(ref_val, vmin, vmax, px0, px1)
    mx = _map_x(mean_val, vmin, vmax, px0, px1)
    lx = _map_x(ci_low, vmin, vmax, px0, px1)
    hx = _map_x(ci_high, vmin, vmax, px0, px1)

    bx = min(rx, mx)
    bw = max(1.8, abs(mx - rx))
    cy = y + bar_h * 0.5

    esc_lbl = html.escape(label)
    esc_val = html.escape(val_txt)
    whisker = (
        f'<line x1="{lx:.1f}" y1="{cy:.1f}" x2="{hx:.1f}" y2="{cy:.1f}" stroke="#0f172a" stroke-width="1.3"/>'
        f'<line x1="{lx:.1f}" y1="{cy - 3.4:.1f}" x2="{lx:.1f}" y2="{cy + 3.4:.1f}" stroke="#0f172a" stroke-width="1.3"/>'
        f'<line x1="{hx:.1f}" y1="{cy - 3.4:.1f}" x2="{hx:.1f}" y2="{cy + 3.4:.1f}" stroke="#0f172a" stroke-width="1.3"/>'
    )
    return (
        f'<text x="{label_x}" y="{y + 10.5:.1f}" font-size="10.2" fill="#1e293b">{esc_lbl}</text>'
        f'<rect x="{bx:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="2.5" fill="{color}" fill-opacity="0.88"/>'
        f"{whisker}"
        f'<text x="{val_x}" y="{y + 10.5:.1f}" font-size="10.1" font-weight="600" text-anchor="end" fill="#0f172a">{esc_val}</text>'
    )


def _tr(lang: str, en: str, de: str, zh: str) -> str:
    if lang == "de":
        return de
    if lang == "zh":
        return zh
    return en


def build_fig0_architecture(lang: str) -> str:
    title = _tr(
        lang,
        "Figure 1 · Sensorium Architecture: Compilation of the 302-Gene Developmental Genome Into the 16,956-Synapse World Model",
        "Abbildung 1 · Sensorium-Architektur: Kompilierung des 302-Gen-Entwicklungsgenoms in das 16.956-Synapsen-Weltmodell",
        "图 1 · Sensorium 模型架构：302 基因发育基因组编译为 16,956 突触可塑前向世界模型",
    )
    sub = _tr(
        lang,
        "At birth (t = 0), 302 heritable genes compile into W_innate (6 active GRU modes in slots 0..5); all 16,956 plastic offsets dW_fast reset to 0",
        "Bei Geburt (t = 0) kompilieren 302 vererbbare Gene in W_innate (6 aktive GRU-Moden in Kanal 0..5); alle 16.956 Lerngewichte dW_fast starten bei 0",
        "出生时 (t = 0)，302 个可遗传基因编译入先天权重 W_innate（6 个活跃 GRU 模态占单元 0..5）；全部 16,956 个可塑偏置 dW_fast 归零",
    )

    c1_hdr = _tr(lang, "1. Individual Sensors M_i", "1. Individuelle Sensorik M_i", "1. 个体传感器形态 M_i")
    c1_l1 = _tr(lang, "2D Arena: S = 4 spectral bands", "2D-Arena: S = 4 Spektralbänder", "二维场地：S = 4 个光谱通道")
    c1_l2 = _tr(lang, "||s_food|| = ||s_tox|| = 1 (equal norm)", "||s_food|| = ||s_tox|| = 1 (normgleich)", "||s_food|| = ||s_tox|| = 1（等范数光谱）")
    c1_l3 = _tr(lang, "Visual range R_i & noise sigma_i", "Sichtweite R_i & Rauschen sigma_i", "感知半径 R_i 与受体噪声 sigma_i")
    c1_l4 = _tr(lang, "Mount offset d_psi_i (K = 12 sectors)", "Montagewinkel d_psi_i (K = 12 Sekt.)", "安装偏角 d_psi_i（K = 12 个扇区）")
    c1_l5 = _tr(lang, "4x4 mixing matrix D_i, bias b_i", "4x4-Mischmatrix D_i, Offset b_i", "4x4 混频矩阵 D_i 与偏置 b_i")
    c1_l6 = _tr(lang, "Ring-buffer delay tau_i in {0, 1, 2}", "Verzögerung tau_i in {0, 1, 2} Ticks", "传导延迟 tau_i in {0, 1, 2} 步")
    c1_l7 = _tr(lang, "+ P = 5 proprioception (walls, v_ego)", "+ P = 5 Propriozeption (Wand, v_ego)", "+ P = 5 本体感觉（边界与速度）")
    c1_out = _tr(lang, "Observation o_{i,t} in [-1, 1]^53", "Beobachtung o_{i,t} in [-1, 1]^53", "观测向量 o_{i,t} in [-1, 1]^53")

    c2_hdr = _tr(lang, "2. Developmental Genome (302 Genes)", "2. Entwicklungsgenom (302 Gene)", "2. 发育基因组（共 302 个基因）")
    c2_l1 = _tr(lang, "M1 Cone filters: 4x3 + 3 = 15 genes", "M1 Spektralfilter: 4x3 + 3 = 15 Gene", "M1 视锥滤波器：4x3 + 3 = 15 基因")
    c2_l2 = _tr(lang, "   -> Signed symmetry B_3 ({+-1}^3 x S_3)", "   -> Symmetriegruppe B_3 ({+-1}^3 x S_3)", "   -> 带符号置换对称群 B_3")
    c2_l3 = _tr(lang, "M2a Harmonic GRU modes (M = 6):", "M2a Harmonische GRU-Moden (M = 6):", "M2a 空间谐波 GRU 模态 (M = 6)：")
    c2_l4 = _tr(lang, "   in 14x6, rec 6x18, act 2x18, b 18", "   in 14x6, rec 6x18, act 2x18, b 18", "   in 14x6, rec 6x18, act 2x18, b 18")
    c2_l5 = _tr(lang, "   = 246 genes -> Mode symmetry S_6", "   = 246 Gene -> Symmetrie S_6", "   = 246 基因 -> 模态置换群 S_6")
    c2_l6 = _tr(lang, "M2b Flow & valence priors: 37 genes", "M2b Fluss- & Valenz-Priors: 37 Gene", "M2b 光流与效价先验：37 基因")
    c2_l7 = _tr(lang, "Meta-learning rates log_lr: 4 genes", "Meta-Lernraten log_lr: 4 Gene", "元学习率参数 log_lr：4 基因")
    c2_out = _tr(lang, "Non-Lamarckian: dW_fast(t=0) = 0", "Nicht-Lamarcksch: dW_fast(t=0) = 0", "非拉马克遗传：dW_fast(t=0) = 0")

    c3_hdr = _tr(lang, "3. World Model (W_innate + dW_fast)", "3. Weltmodell (W_innate + dW_fast)", "3. 世界模型 (W_innate + dW_fast)")
    c3_l1 = _tr(lang, "M1 Photoreceptors (15 synapses)", "M1 Photorezeptoren (15 Synapsen)", "M1 光感受器层（15 个可塑参数）")
    c3_l2 = _tr(lang, "   12 sectors x 3 cones -> c_flat (36)", "   12 Sektoren x 3 Zapfen -> c_flat (36)", "   12 扇区 x 3 视锥 -> c_flat (36)")
    c3_l3 = _tr(lang, "M2a Encoder 41->32 (1,344 synapses)", "M2a Encoder 41->32 (1.344 Synapsen)", "M2a 编码层 41->32（1,344 参数）")
    c3_g0 = _tr(lang, "32-Unit GRU (6,432) & Readout (528):", "32-Unit-GRU (6.432) & Readout (528):", "32 单元 GRU (6,432) 与读出层 (528)：")
    c3_g1 = _tr(lang, "Units 0..5: 6 compiled innate modes", "Kanal 0..5: 6 kompilierte Gen-Moden", "单元 0..5：6 个先天编译模态")
    c3_g2 = _tr(lang, "Units 6..31: W_innate=0, plastic capacity", "Kanal 6..31: W_innate=0, frei für dW_fast", "单元 6..31：W_innate=0，后天可塑容量")
    c3_out = _tr(lang, "Memory readout h_proj in [-1, 1]^16", "Gedächtnis h_proj in [-1, 1]^16", "记忆读出向量 h_proj in [-1, 1]^16")

    c4_hdr = _tr(lang, "4. Bilinear Heads M2b (8,637 Syn.)", "4. Bilineare Köpfe M2b (8.637 Syn.)", "4. 双线性预测头 M2b（8,637 参数）")
    c4_l1 = _tr(lang, "Efference u_aug = [u_x, u_y, 1]^T in R^3", "Efferenz u_aug = [u_x, u_y, 1]^T in R^3", "运动副本 u_aug = [u_x, u_y, 1]^T")
    c4_l2 = _tr(lang, "Forward Obs. Head (8,480 synapses):", "Beobachtungskopf (8.480 Synapsen):", "前向观测预测头（8,480 参数）：")
    c4_l3 = _tr(lang, "   (phi_fwd[53] (x) u_aug[3]) W_fwd -> o_hat", "   (phi_fwd[53] (x) u_aug[3]) W_fwd -> o_hat", "   (phi_fwd[53] (x) u_aug[3]) W_fwd -> o_hat")
    c4_l4 = _tr(lang, "Metabolic Valence Head (157 synapses):", "Valenzkopf (157 Synapsen):", "能量效价预测头（157 参数）：")
    c4_l5 = _tr(lang, "   (phi_val[52] (x) u_aug[3]) W_val -> e_hat", "   (phi_val[52] (x) u_aug[3]) W_val -> e_hat", "   (phi_val[52] (x) u_aug[3]) W_val -> e_hat")
    c4_l6 = _tr(lang, "If u = (0,0), only [1]-column updates;", "Bei u = (0,0) lernt nur die [1]-Spalte;", "若 u = (0,0)，仅常数列 [1] 更新；")
    c4_l7 = _tr(lang, "cancels identically in f(u_a) - f(u_b)", "kürzt sich in f(u_a) - f(u_b) exakt weg", "在动作差分 f(u_a)-f(u_b) 中恒等抵消")
    c4_out = _tr(lang, "Total: 16,956 plastic parameters", "Gesamt: 16.956 plastische Parameter", "总计：16,956 个可塑突触参数")

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 318" font-family="{FONT_STACK}">
  <rect x="0" y="0" width="1040" height="318" fill="#ffffff"/>
  <rect x="12" y="10" width="1016" height="298" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="26" y="34" font-size="14.2" font-weight="700" fill="#0f172a">{html.escape(title)}</text>
  <text x="26" y="52" font-size="10.6" fill="#475569">{html.escape(sub)}</text>

  <!-- Card 1 -->
  <rect data-card="1" x="22" y="66" width="234" height="228" rx="8" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="32" y="87" font-size="11.3" font-weight="700" fill="#0f766e">{html.escape(c1_hdr)}</text>
  <text x="32" y="109" font-size="10.0" fill="#1e293b">{html.escape(c1_l1)}</text>
  <text x="32" y="126" font-size="9.7" fill="#475569">{html.escape(c1_l2)}</text>
  <text x="32" y="146" font-size="10.0" fill="#1e293b">{html.escape(c1_l3)}</text>
  <text x="32" y="164" font-size="10.0" fill="#1e293b">{html.escape(c1_l4)}</text>
  <text x="32" y="182" font-size="10.0" fill="#1e293b">{html.escape(c1_l5)}</text>
  <text x="32" y="200" font-size="10.0" fill="#1e293b">{html.escape(c1_l6)}</text>
  <text x="32" y="218" font-size="10.0" fill="#1e293b">{html.escape(c1_l7)}</text>
  <rect x="30" y="256" width="218" height="26" rx="5" fill="#f0fdfa" stroke="#0f766e" stroke-width="1.0"/>
  <text x="139" y="273" font-size="10.1" font-weight="700" text-anchor="middle" fill="#0f766e">{html.escape(c1_out)}</text>

  <!-- Arrow 1 -> 3/2 -->
  <line x1="256" y1="180" x2="270" y2="180" stroke="#64748b" stroke-width="1.6"/>

  <!-- Card 2 -->
  <rect data-card="1" x="270" y="66" width="246" height="228" rx="8" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="280" y="87" font-size="11.3" font-weight="700" fill="#0284c7">{html.escape(c2_hdr)}</text>
  <text x="280" y="109" font-size="10.0" fill="#1e293b">{html.escape(c2_l1)}</text>
  <text x="280" y="126" font-size="9.6" fill="#0369a1">{html.escape(c2_l2)}</text>
  <text x="280" y="146" font-size="10.0" fill="#1e293b">{html.escape(c2_l3)}</text>
  <text x="280" y="163" font-size="9.6" fill="#475569">{html.escape(c2_l4)}</text>
  <text x="280" y="180" font-size="9.6" fill="#0369a1">{html.escape(c2_l5)}</text>
  <text x="280" y="200" font-size="10.0" fill="#1e293b">{html.escape(c2_l6)}</text>
  <text x="280" y="218" font-size="10.0" fill="#1e293b">{html.escape(c2_l7)}</text>
  <rect x="278" y="256" width="230" height="26" rx="5" fill="#f0f9ff" stroke="#0284c7" stroke-width="1.0"/>
  <text x="393" y="273" font-size="10.0" font-weight="700" text-anchor="middle" fill="#0369a1">{html.escape(c2_out)}</text>

  <!-- Arrow 2 -> 3 -->
  <line x1="516" y1="180" x2="530" y2="180" stroke="#0284c7" stroke-width="1.6"/>

  <!-- Card 3 -->
  <rect data-card="1" x="530" y="66" width="248" height="228" rx="8" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="540" y="87" font-size="11.3" font-weight="700" fill="#0f766e">{html.escape(c3_hdr)}</text>
  <text x="540" y="109" font-size="10.0" fill="#1e293b">{html.escape(c3_l1)}</text>
  <text x="540" y="126" font-size="9.6" fill="#475569">{html.escape(c3_l2)}</text>
  <text x="540" y="146" font-size="10.0" fill="#1e293b">{html.escape(c3_l3)}</text>
  <text x="540" y="166" font-size="10.0" font-weight="600" fill="#1e293b">{html.escape(c3_g0)}</text>
  <rect x="538" y="175" width="232" height="22" rx="4" fill="#ecfdf5" stroke="#0f766e" stroke-width="0.9"/>
  <text x="544" y="190" font-size="9.6" font-weight="600" fill="#0f766e">{html.escape(c3_g1)}</text>
  <rect x="538" y="201" width="232" height="22" rx="4" fill="#f8fafc" stroke="#94a3b8" stroke-width="0.9" stroke-dasharray="3,2"/>
  <text x="544" y="216" font-size="9.6" fill="#475569">{html.escape(c3_g2)}</text>
  <rect x="538" y="256" width="232" height="26" rx="5" fill="#f0fdfa" stroke="#0f766e" stroke-width="1.0"/>
  <text x="654" y="273" font-size="10.0" font-weight="700" text-anchor="middle" fill="#0f766e">{html.escape(c3_out)}</text>

  <!-- Arrow 3 -> 4 -->
  <line x1="778" y1="180" x2="792" y2="180" stroke="#64748b" stroke-width="1.6"/>

  <!-- Card 4 -->
  <rect data-card="1" x="792" y="66" width="226" height="228" rx="8" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="802" y="87" font-size="11.3" font-weight="700" fill="#4f46e5">{html.escape(c4_hdr)}</text>
  <text x="802" y="109" font-size="9.8" font-weight="600" fill="#1e293b">{html.escape(c4_l1)}</text>
  <text x="802" y="131" font-size="9.9" fill="#1e293b">{html.escape(c4_l2)}</text>
  <text x="802" y="147" font-size="9.3" fill="#4338ca">{html.escape(c4_l3)}</text>
  <text x="802" y="169" font-size="9.9" fill="#1e293b">{html.escape(c4_l4)}</text>
  <text x="802" y="185" font-size="9.3" fill="#4338ca">{html.escape(c4_l5)}</text>
  <text x="802" y="209" font-size="9.4" fill="#475569">{html.escape(c4_l6)}</text>
  <text x="802" y="224" font-size="9.4" fill="#475569">{html.escape(c4_l7)}</text>
  <rect x="800" y="256" width="210" height="26" rx="5" fill="#eef2ff" stroke="#4f46e5" stroke-width="1.0"/>
  <text x="905" y="273" font-size="9.9" font-weight="700" text-anchor="middle" fill="#4338ca">{html.escape(c4_out)}</text>
</svg>"""
    audit_svg_no_overlaps(f"fig0_arch_{lang}", svg)
    return svg


def build_fig1(lang: str, p1_rev: dict, p2: dict, supp: dict, r2: dict) -> str:
    s1 = p1_rev["summary"]
    p2_ci = supp["phase2"]["arm_ci95"]
    r2_p1 = r2["phase1_efference_controls"]["per_seed_series"]
    r2_p2 = r2["phase2_natural_recombination_controls"]["per_seed_series"]

    eff_net_m, eff_net_lo, eff_net_hi = _boot_ci95(r2_p1["passive_efference_yoked"]["net"], seed=20261209)
    rnd_net_m, rnd_net_lo, rnd_net_hi = _boot_ci95(r2_p1["open_loop_random_efference"]["net"], seed=20261210)
    eff_mir_m, eff_mir_lo, eff_mir_hi = _boot_ci95([100.0 * v for v in r2_p1["passive_efference_yoked"]["mir"]], seed=20261211)
    rnd_mir_m, rnd_mir_lo, rnd_mir_hi = _boot_ci95([100.0 * v for v in r2_p1["open_loop_random_efference"]["mir"]], seed=20261212)

    nr_mat_m, nr_mat_lo, nr_mat_hi = _boot_ci95(r2_p2["A4_naive_no_relabel"]["gf_mature_net"], seed=20261213)
    sa_mat_m, sa_mat_lo, sa_mat_hi = _boot_ci95(r2_p2["A4_naive_single_ancestor"]["gf_mature_net"], seed=20261214)
    nr_bir_m, nr_bir_lo, nr_bir_hi = _boot_ci95(r2_p2["A4_naive_no_relabel"]["gf_birth_net"], seed=20261215)
    sa_bir_m, sa_bir_lo, sa_bir_hi = _boot_ci95(r2_p2["A4_naive_single_ancestor"]["gf_birth_net"], seed=20261216)

    title = _tr(
        lang,
        "Figure 2 · Phases I & II (k = 30 Worlds Each): Efference-Copy Controls & Recombination by Ancestry",
        "Abbildung 2 · Phasen I & II (je k = 30 Welten): Efferenzkopie-Kontrollen & Rekombination nach Abstammung",
        "图 2 · 阶段 I 与阶段 II（各 k = 30 个留出世界）：运动指令副本对照与不同谱系来源下的神经重组",
    )
    sub = _tr(
        lang,
        "Means across k = 30 independent holdout worlds with 95% bootstrap confidence intervals (10,000 resamples)",
        "Mittelwerte über k = 30 unabhängige Holdout-Welten mit 95%-Bootstrap-Konfidenzintervallen (10.000 Ziehungen)",
        "k = 30 个独立留出世界的均值及 95% 自助法置信区间（10,000 次重采样）",
    )

    p1_hdr = _tr(
        lang,
        "A · Phase I: Sensorimotor Calibration (Seeds 95,001–95,030)",
        "A · Phase I: Sensomotorische Kalibrierung (Seeds 95.001–95.030)",
        "A · 阶段 I：感觉运动校准（种子 95,001–95,030）",
    )
    p1_sub1 = _tr(
        lang,
        "1. Net Energy Intake in Unseen Test Arena",
        "1. Netto-Energieaufnahme in neuer Testarena",
        "1. 新测试场地中的净能量摄取",
    )
    p1_sub2 = _tr(
        lang,
        "2. Mirror Motor-Contingency Accuracy (Chance = 50%)",
        "2. Spiegel-Kontingenztest (Zufall = 50%)",
        "2. 镜面运动关联判别准确率（随机水平 = 50%）",
    )

    p1_net_tuples = [
        (_tr(lang, "Active Closed-Loop", "Aktiv (Closed-Loop)", "主动闭环控制"), s1["active_closed_loop"]["foraging_net_intake_mean"], s1["active_closed_loop"]["foraging_net_intake_ci95_low"], s1["active_closed_loop"]["foraging_net_intake_ci95_high"], "#0f766e"),
        (_tr(lang, "Efference-Yoked (true u)", "Gondel + Efferenzkopie", "被动同轨+真实指令副本"), eff_net_m, eff_net_lo, eff_net_hi, "#14b8a6"),
        (_tr(lang, "Open-Loop Random (e=1)", "Zufalls-Motorik (e=1)", "开环随机探索 (e=1)"), rnd_net_m, rnd_net_lo, rnd_net_hi, "#0ea5e9"),
        (_tr(lang, "Foreign-Sensor Log", "Fremdsensor-Protokoll", "异体传感器回放"), s1["passive_alien_sensor"]["foraging_net_intake_mean"], s1["passive_alien_sensor"]["foraging_net_intake_ci95_low"], s1["passive_alien_sensor"]["foraging_net_intake_ci95_high"], "#64748b"),
        (_tr(lang, "Active-Limb Yoked", "Gondel (eigene Motorik)", "被动同轨+解耦动作"), s1["passive_yoked_gondola"]["foraging_net_intake_mean"], s1["passive_yoked_gondola"]["foraging_net_intake_ci95_low"], s1["passive_yoked_gondola"]["foraging_net_intake_ci95_high"], "#0284c7"),
        (_tr(lang, "Motionless / Untrained", "Bewegungslos / Untrain.", "静止观察 / 未训练"), s1["passive_no_motor"]["foraging_net_intake_mean"], s1["passive_no_motor"]["foraging_net_intake_ci95_low"], s1["passive_no_motor"]["foraging_net_intake_ci95_high"], "#94a3b8"),
    ]
    bars_p1_net = [
        _draw_ci_bar_row(lbl, m, lo, hi, f"{m:+.3f}", 124 + idx * 20, -0.20, 0.65, 190, 416, col, 34, 488, ref_val=0.0)
        for idx, (lbl, m, lo, hi, col) in enumerate(p1_net_tuples)
    ]
    axis_p1_net = _draw_axis(
        -0.20, 0.65, [-0.2, 0.0, 0.2, 0.4, 0.6], 190, 416, 248, 120, ref_val=0.0,
        fmt="{:+.1f}", unit_label=_tr(lang, "Dimensionless metabolic energy units", "Dimensionslose Energieeinheiten", "无量纲代谢能量单位")
    )

    p1_mir_tuples = [
        (_tr(lang, "Open-Loop Random (e=1)", "Zufalls-Motorik (e=1)", "开环随机探索 (e=1)"), rnd_mir_m, rnd_mir_lo, rnd_mir_hi, "#0ea5e9"),
        (_tr(lang, "Active Closed-Loop", "Aktiv (Closed-Loop)", "主动闭环控制"), 100.0 * s1["active_closed_loop"]["mirror_self_acc_mean"], 100.0 * s1["active_closed_loop"]["mirror_self_acc_ci95_low"], 100.0 * s1["active_closed_loop"]["mirror_self_acc_ci95_high"], "#0f766e"),
        (_tr(lang, "Efference-Yoked (true u)", "Gondel + Efferenzkopie", "被动同轨+真实指令副本"), eff_mir_m, eff_mir_lo, eff_mir_hi, "#14b8a6"),
        (_tr(lang, "Active-Limb Yoked", "Gondel (eigene Motorik)", "被动同轨+解耦动作"), 100.0 * s1["passive_yoked_gondola"]["mirror_self_acc_mean"], 100.0 * s1["passive_yoked_gondola"]["mirror_self_acc_ci95_low"], 100.0 * s1["passive_yoked_gondola"]["mirror_self_acc_ci95_high"], "#0284c7"),
        (_tr(lang, "Foreign-Sensor / u=0", "Fremdsensor / u=0", "异体传感器 / u=0"), 100.0 * s1["passive_alien_sensor"]["mirror_self_acc_mean"], 100.0 * s1["passive_alien_sensor"]["mirror_self_acc_ci95_low"], 100.0 * s1["passive_alien_sensor"]["mirror_self_acc_ci95_high"], "#94a3b8"),
    ]
    bars_p1_mir = [
        _draw_ci_bar_row(lbl, m, lo, hi, f"{m:.1f}%", 312 + idx * 20, 35.0, 95.0, 190, 416, col, 34, 488, ref_val=50.0)
        for idx, (lbl, m, lo, hi, col) in enumerate(p1_mir_tuples)
    ]
    axis_p1_mir = _draw_axis(
        35.0, 95.0, [40.0, 50.0, 65.0, 80.0, 95.0], 190, 416, 416, 308, ref_val=50.0,
        fmt="{:.0f}%", unit_label=_tr(lang, "Self-vs.-peer discrimination (%)", "Selbst-vs.-Fremd-Trefferrate (%)", "镜像与同伴判别准确率 (%)")
    )

    p2_hdr = _tr(
        lang,
        "B · Phase II: Recombination & Ancestry (Seeds 90,001–90,030, Gen. 10)",
        "B · Phase II: Rekombination & Abstammung (Seeds 90.001–90.030, Gen. 10)",
        "B · 阶段 II：神经重组与谱系来源（种子 90,001–90,030，第 10 代）",
    )
    p2_sub1 = _tr(
        lang,
        "1. Mature Net Intake (t = T, post-calibration)",
        "1. Reife-Ertrag (t = T, nach Lebenszeit-Kalibrierung)",
        "1. 成熟期净能量摄取（t = T，经一生在线校准）",
    )
    p2_sub2 = _tr(
        lang,
        "2. Innate Net Intake at Birth (t = 0, zero plasticity)",
        "2. Angeborener Ertrag bei Geburt (t = 0, ohne Lernen)",
        "2. 出生时先天净能量摄取（t = 0，无在线学习）",
    )

    p2_mat_tuples = [
        (_tr(lang, "Activity-Aligned Blend", "Aktivitäts-Mittelung", "激活对齐权重平均"), p2_ci["A3_aligned"]["gf_mature_net"]["mean"], p2_ci["A3_aligned"]["gf_mature_net"]["ci95_low"], p2_ci["A3_aligned"]["gf_mature_net"]["ci95_high"], "#0f766e"),
        (_tr(lang, "Clonal Mutation Only", "Klonale Mutation", "无性克隆变异"), p2_ci["A2_asexual"]["gf_mature_net"]["mean"], p2_ci["A2_asexual"]["gf_mature_net"]["ci95_low"], p2_ci["A2_asexual"]["gf_mature_net"]["ci95_high"], "#0284c7"),
        (_tr(lang, "Unaligned (1 Ancestor)", "Ungeordnet (1 Vorfahr)", "未对齐（单一共同祖先）"), sa_mat_m, sa_mat_lo, sa_mat_hi, "#14b8a6"),
        (_tr(lang, "No-Learning Evolution", "Evolution ohne Lernen", "无在线学习演化"), p2_ci["evo_no_plasticity"]["gf_mature_net"]["mean"], p2_ci["evo_no_plasticity"]["gf_mature_net"]["ci95_low"], p2_ci["evo_no_plasticity"]["gf_mature_net"]["ci95_high"], "#f59e0b"),
        (_tr(lang, "Unaligned (No Relabel)", "Ungeordnet (ohne Umnum.)", "未对齐（自然多始祖）"), nr_mat_m, nr_mat_lo, nr_mat_hi, "#ea580c"),
        (_tr(lang, "Unaligned (Relabeled)", "Ungeordnet (umnummeriert)", "未对齐（强制重编号）"), p2_ci["A4_naive"]["gf_mature_net"]["mean"], p2_ci["A4_naive"]["gf_mature_net"]["ci95_low"], p2_ci["A4_naive"]["gf_mature_net"]["ci95_high"], "#dc2626"),
    ]
    bars_p2_mat = [
        _draw_ci_bar_row(lbl, m, lo, hi, f"{m:+.3f}", 124 + idx * 20, -0.20, 0.75, 704, 934, col, 532, 1002, ref_val=0.0)
        for idx, (lbl, m, lo, hi, col) in enumerate(p2_mat_tuples)
    ]
    axis_p2_mat = _draw_axis(
        -0.20, 0.75, [-0.2, 0.0, 0.2, 0.4, 0.6], 704, 934, 248, 120, ref_val=0.0,
        fmt="{:+.1f}", unit_label=_tr(lang, "Mature net energy intake (Gen. 10)", "Reife-Energieaufnahme (Gen. 10)", "第 10 代成熟期净能量摄取")
    )

    p2_bir_tuples = [
        (_tr(lang, "Activity-Aligned (G10)", "Aktivitäts-Mittelung (G10)", "激活对齐平均 (G10)"), p2_ci["A3_aligned"]["gf_birth_net"]["mean"], p2_ci["A3_aligned"]["gf_birth_net"]["ci95_low"], p2_ci["A3_aligned"]["gf_birth_net"]["ci95_high"], "#0f766e"),
        (_tr(lang, "Clonal Mutation (G10)", "Klonale Mutation (G10)", "无性克隆变异 (G10)"), p2_ci["A2_asexual"]["gf_birth_net"]["mean"], p2_ci["A2_asexual"]["gf_birth_net"]["ci95_low"], p2_ci["A2_asexual"]["gf_birth_net"]["ci95_high"], "#0284c7"),
        (_tr(lang, "Unaligned (1 Ancestor)", "Ungeordnet (1 Vorfahr)", "未对齐（单一共同祖先）"), sa_bir_m, sa_bir_lo, sa_bir_hi, "#14b8a6"),
        (_tr(lang, "No-Learning Evo. (G10)", "Evo. ohne Lernen (G10)", "无在线学习演化 (G10)"), p2_ci["evo_no_plasticity"]["gf_birth_net"]["mean"], p2_ci["evo_no_plasticity"]["gf_birth_net"]["ci95_low"], p2_ci["evo_no_plasticity"]["gf_birth_net"]["ci95_high"], "#f59e0b"),
        (_tr(lang, "Unaligned (No Relabel)", "Ungeordnet (ohne Umnum.)", "未对齐（自然多始祖）"), nr_bir_m, nr_bir_lo, nr_bir_hi, "#ea580c"),
    ]
    bars_p2_bir = [
        _draw_ci_bar_row(lbl, m, lo, hi, f"{m:+.3f}", 312 + idx * 20, -0.20, 0.75, 704, 934, col, 532, 1002, ref_val=0.0)
        for idx, (lbl, m, lo, hi, col) in enumerate(p2_bir_tuples)
    ]
    axis_p2_bir = _draw_axis(
        -0.20, 0.75, [-0.2, 0.0, 0.2, 0.4, 0.6], 704, 934, 416, 308, ref_val=0.0,
        fmt="{:+.1f}",
        unit_label=_tr(
            lang,
            "Innate birth intake t = 0 (G0 founder baseline = +0.078)",
            "Geburtsertrag t = 0 (G0-Startwert = +0,078)",
            "出生时净能量摄取 t = 0（G0 始祖基线 = +0.078）",
        ),
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 476" font-family="{FONT_STACK}">
  <rect x="0" y="0" width="1040" height="476" fill="#ffffff"/>
  <rect x="12" y="10" width="1016" height="456" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="28" y="35" font-size="14.6" font-weight="700" fill="#0f172a">{html.escape(title)}</text>
  <text x="28" y="53" font-size="11.0" fill="#475569">{html.escape(sub)}</text>

  <!-- Left Card: Phase I -->
  <rect data-card="1" x="24" y="66" width="480" height="386" rx="8" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="34" y="88" font-size="11.8" font-weight="700" fill="#0f766e">{html.escape(p1_hdr)}</text>
  <text x="34" y="109" font-size="10.8" font-weight="600" fill="#334155">{html.escape(p1_sub1)}</text>
  {axis_p1_net}
  {"".join(bars_p1_net)}
  <line x1="34" y1="282" x2="490" y2="282" stroke="#e2e8f0"/>
  <text x="34" y="299" font-size="10.8" font-weight="600" fill="#334155">{html.escape(p1_sub2)}</text>
  {axis_p1_mir}
  {"".join(bars_p1_mir)}

  <!-- Right Card: Phase II -->
  <rect data-card="1" x="518" y="66" width="498" height="386" rx="8" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="532" y="88" font-size="11.8" font-weight="700" fill="#0f766e">{html.escape(p2_hdr)}</text>
  <text x="532" y="109" font-size="10.8" font-weight="600" fill="#334155">{html.escape(p2_sub1)}</text>
  {axis_p2_mat}
  {"".join(bars_p2_mat)}
  <line x1="532" y1="282" x2="1002" y2="282" stroke="#e2e8f0"/>
  <text x="532" y="299" font-size="10.8" font-weight="600" fill="#334155">{html.escape(p2_sub2)}</text>
  {axis_p2_bir}
  {"".join(bars_p2_bir)}
</svg>"""
    audit_svg_no_overlaps(f"fig1_{lang}", svg)
    return svg


def build_fig2(lang: str, p3: dict, p4: dict, supp: dict, r2: dict) -> str:
    p3_s = supp["phase3"]
    p4_s = supp["phase4"]
    r2_p3 = r2["phase3_single_factor_D_ablation_and_betaD_sweep"]["regimes"]
    r2_p4 = r2["phase4_pathogen_virulence_dose_response"]["dose_levels"]

    sf_dec_m, sf_dec_lo, sf_dec_hi = _boot_ci95(
        r2_p3["high_deception_5h_5d_2b"]["arms"]["single_factor_D_full_bD085"]["per_world_net_intake"],
        seed=20261217,
    )
    sf_syn_m, sf_syn_lo, sf_syn_hi = _boot_ci95(
        r2_p3["complementary_coop_7h_1d_2b"]["arms"]["single_factor_D_full_bD085"]["per_world_net_intake"],
        seed=20261218,
    )

    title = _tr(
        lang,
        "Figure 3 · Phases III & IV (k = 30 Worlds): Signal Filtering, 2x2 Factorial Assay & Virulence Sweep",
        "Abbildung 3 · Phasen III & IV (k = 30 Welten): Signalfilterung, 2x2-Faktortest & Virulenzreihe",
        "图 3 · 阶段 III 与阶段 IV（k = 30 个世界）：信号过滤、2x2 析因实验与病原体毒力梯度",
    )
    sub = _tr(
        lang,
        "Means across k = 30 holdout worlds (Seeds 90,001–90,030) with 95% bootstrap confidence intervals",
        "Mittelwerte über k = 30 Welten (Seeds 90.001–90.030) mit 95%-Bootstrap-Konfidenzintervallen",
        "k = 30 个留出世界（种子 90,001–90,030）的均值及 95% 自助法置信区间",
    )

    p3_hdr = _tr(
        lang,
        "A · Phase III: Receiver Signal Filtering (N = 480 receivers/group)",
        "A · Phase III: Empfänger-Signalfilterung (N = 480 Empfänger/Gruppe)",
        "A · 阶段 III：接收端信号过滤（每组 N = 480 个接收个体）",
    )
    p3_s1 = _tr(
        lang,
        "1. Environment 1: 58% Deceptive/Noisy Senders (5H : 5D : 2B)",
        "1. Umgebung 1: 58% Täuschung/Rauschen (5E : 5T : 2R)",
        "1. 环境 1：58% 欺骗与噪声广播（5 诚实 : 5 诱骗 : 2 噪声）",
    )
    p3_s2 = _tr(
        lang,
        "2. Environment 2: Predominantly Honest Senders (7H : 1D : 2B)",
        "2. Umgebung 2: Überwiegend ehrliche Sender (7E : 1T : 2R)",
        "2. 环境 2：诚实信号占主导（7 诚实 : 1 诱骗 : 2 噪声）",
    )

    c_dec = p3_s["high_deception_5h_5d_2b"]["arm_ci95"]
    dec_tuples = [
        (_tr(lang, "Single-Factor D (bD=0.85)", "Ein-Faktor D (bD=0,85)", "单因子一致性 (bD=0.85)"), sf_dec_m, sf_dec_lo, sf_dec_hi, "#14b8a6"),
        (_tr(lang, "Three-Criterion Filter", "Dreikriterien-Filter", "三准则综合过滤"), c_dec["tripartite_adc"]["net_intake"]["mean"], c_dec["tripartite_adc"]["net_intake"]["ci95_low"], c_dec["tripartite_adc"]["net_intake"]["ci95_high"], "#0f766e"),
        (_tr(lang, "Outcome-Only Filter", "Ergebnis-Filter", "仅事后结果过滤"), c_dec["consequence_only"]["net_intake"]["mean"], c_dec["consequence_only"]["net_intake"]["ci95_low"], c_dec["consequence_only"]["net_intake"]["ci95_high"], "#0284c7"),
        (_tr(lang, "Solo Foraging", "Einzelsuche (kein Signal)", "独立觅食（屏蔽信号）"), c_dec["no_social"]["net_intake"]["mean"], c_dec["no_social"]["net_intake"]["ci95_low"], c_dec["no_social"]["net_intake"]["ci95_high"], "#64748b"),
        (_tr(lang, "Unfiltered Following", "Ungefiltertes Folgen", "无过滤盲从"), c_dec["credulous"]["net_intake"]["mean"], c_dec["credulous"]["net_intake"]["ci95_low"], c_dec["credulous"]["net_intake"]["ci95_high"], "#dc2626"),
    ]
    bars_dec = [
        _draw_ci_bar_row(lbl, m, lo, hi, f"{m:+.2f}", 124 + idx * 20, -5.0, 2.0, 190, 418, col, 34, 488, ref_val=0.0)
        for idx, (lbl, m, lo, hi, col) in enumerate(dec_tuples)
    ]
    axis_dec = _draw_axis(
        -5.0, 2.0, [-4.0, -2.0, 0.0, 2.0], 190, 418, 228, 120, ref_val=0.0,
        fmt="{:+.0f}", unit_label=_tr(lang, "Net energy intake (Environment 1)", "Netto-Energieaufnahme (Umgebung 1)", "净能量摄取（环境 1）")
    )

    c_syn = p3_s["complementary_coop_7h_1d_2b"]["arm_ci95"]
    syn_tuples = [
        (_tr(lang, "Single-Factor D (bD=0.85)", "Ein-Faktor D (bD=0,85)", "单因子一致性 (bD=0.85)"), sf_syn_m, sf_syn_lo, sf_syn_hi, "#14b8a6"),
        (_tr(lang, "Three-Criterion Filter", "Dreikriterien-Filter", "三准则综合过滤"), c_syn["tripartite_adc"]["net_intake"]["mean"], c_syn["tripartite_adc"]["net_intake"]["ci95_low"], c_syn["tripartite_adc"]["net_intake"]["ci95_high"], "#0f766e"),
        (_tr(lang, "Unfiltered Following", "Ungefiltertes Folgen", "无过滤盲从"), c_syn["credulous"]["net_intake"]["mean"], c_syn["credulous"]["net_intake"]["ci95_low"], c_syn["credulous"]["net_intake"]["ci95_high"], "#f59e0b"),
        (_tr(lang, "Outcome-Only Filter", "Ergebnis-Filter", "仅事后结果过滤"), c_syn["consequence_only"]["net_intake"]["mean"], c_syn["consequence_only"]["net_intake"]["ci95_low"], c_syn["consequence_only"]["net_intake"]["ci95_high"], "#0284c7"),
        (_tr(lang, "Solo Foraging", "Einzelsuche (kein Signal)", "独立觅食（屏蔽信号）"), c_syn["no_social"]["net_intake"]["mean"], c_syn["no_social"]["net_intake"]["ci95_low"], c_syn["no_social"]["net_intake"]["ci95_high"], "#64748b"),
    ]
    bars_syn = [
        _draw_ci_bar_row(lbl, m, lo, hi, f"{m:+.2f}", 298 + idx * 20, -0.4, 2.8, 190, 418, col, 34, 488, ref_val=0.0)
        for idx, (lbl, m, lo, hi, col) in enumerate(syn_tuples)
    ]
    axis_syn = _draw_axis(
        -0.4, 2.8, [0.0, 0.8, 1.6, 2.4], 190, 418, 404, 294, ref_val=0.0,
        fmt="{:+.1f}", unit_label=_tr(lang, "Net energy intake (Environment 2)", "Netto-Energieaufnahme (Umgebung 2)", "净能量摄取（环境 2）")
    )

    p4_hdr = _tr(
        lang,
        "B · Phase IV: 2x2 Factorial Assay & Ecological Contrasts",
        "B · Phase IV: 2x2-Faktorversuch & Ökologische Kontraste",
        "B · 阶段 IV：2x2 析因实验与生态压力配对效应",
    )
    p4_s1 = _tr(
        lang,
        "1. 2x2 Cells: Total Intake Across Mid-Life Valence Reversal",
        "1. 2x2-Zellen: Gesamtertrag über Valenzumkehr (Schritt 120)",
        "1. 2x2 各组：生命中期（第 120 步）效价反转全程总摄取",
    )
    p4_s2 = _tr(
        lang,
        "2. Paired Contrasts Incl. 5x Pathogen Virulence (95% CI)",
        "2. Gepaarte Differenzen inkl. 5x-Pathogen-Virulenz (95%-KI)",
        "2. 配对差值与交互项（含 5x 病原体毒力，95% 置信区间）",
    )

    ns_ci = p4_s["neuro_symbolic_2x2"]["cell_ci95"]
    ns_rows = [
        (_tr(lang, "Symbolic Rules Only", "Nur Symbolregeln", "仅符号规则模块"), ns_ci["N0_S1_A8_symbolic"]["total_intake"], "#0284c7"),
        (_tr(lang, "Residual Hybrid", "Residuen-Hybrid", "残差价值耦合混合"), ns_ci["N1_S1_A9_hybrid"]["total_intake"], "#0f766e"),
        (_tr(lang, "Neural Plasticity Only", "Nur Neuronales Lernen", "仅在线神经学习"), ns_ci["N1_S0_Path2_neural"]["total_intake"], "#6366f1"),
        (_tr(lang, "Static Baseline", "Statische Basis", "静态无学习基线"), ns_ci["N0_S0_A0_static"]["total_intake"], "#94a3b8"),
    ]
    bars_ns = [
        _draw_ci_bar_row(lbl, ci_d["mean"], ci_d["ci95_low"], ci_d["ci95_high"], f"{ci_d['mean']:+.3f}", 124 + idx * 22, -0.3, 1.2, 704, 932, col, 532, 1002, ref_val=0.0)
        for idx, (lbl, ci_d, col) in enumerate(ns_rows)
    ]
    axis_ns = _draw_axis(
        -0.3, 1.2, [-0.2, 0.0, 0.4, 0.8, 1.2], 704, 932, 220, 120, ref_val=0.0,
        fmt="{:+.1f}", unit_label=_tr(lang, "Total energy intake (240 steps)", "Gesamt-Energieaufnahme (240 Schritte)", "总净能量摄取（240 步）")
    )

    sh_fam = p4_s["regime_shock_3test_holm_family"]
    cc_ns = p4["neuro_symbolic_2x2_factorial"]["confirmatory_contrasts_holm"]
    v1_con = r2_p4["vir_0.52"]["sexual_minus_asexual_energy_contrast"]
    v5_con = r2_p4["vir_2.60"]["sexual_minus_asexual_energy_contrast"]

    contrast_rows = [
        (_tr(lang, "Plastic - Fixed (Birth Swap)", "Lernend - Fix (Geburts-Tausch)", "在线学习 - 固定本能（出生反转）"), sh_fam["with_shock_plastic_vs_innate"], "#0f766e"),
        (_tr(lang, "Plastic - Fixed (Stable)", "Lernend - Fix (Stabil)", "在线学习 - 固定本能（稳定环境）"), sh_fam["no_shock_plastic_vs_innate"], "#0284c7"),
        (_tr(lang, "Sex - Clonal Energy (1x Vir)", "Sex - Klonal Energie (1x Vir)", "重组 - 克隆终末能量 (1x 毒力)"), v1_con, "#94a3b8"),
        (_tr(lang, "Sex - Clonal Energy (5x Vir)", "Sex - Klonal Energie (5x Vir)", "重组 - 克隆终末能量 (5x 毒力)"), v5_con, "#64748b"),
        (_tr(lang, "2x2 Interaction beta_12", "2x2-Interaktion beta_12", "2x2 交互效应 beta_12"), cc_ns["interaction_beta12_total"], "#dc2626"),
    ]
    bars_con = [
        _draw_ci_bar_row(lbl, cd["mean_diff"], cd["ci95_boot_low"], cd["ci95_boot_high"], f"{cd['mean_diff']:+.3f}", 298 + idx * 20, -1.2, 0.9, 704, 932, col, 532, 1002, ref_val=0.0)
        for idx, (lbl, cd, col) in enumerate(contrast_rows)
    ]
    axis_con = _draw_axis(
        -1.2, 0.9, [-1.0, -0.5, 0.0, 0.5], 704, 932, 404, 294, ref_val=0.0,
        fmt="{:+.1f}", unit_label=_tr(lang, "Paired effect estimate (energy units)", "Gepaarte Differenz (Energieeinheiten)", "配对效应估计值（能量单位）")
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 468" font-family="{FONT_STACK}">
  <rect x="0" y="0" width="1040" height="468" fill="#ffffff"/>
  <rect x="12" y="10" width="1016" height="448" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="28" y="35" font-size="14.6" font-weight="700" fill="#0f172a">{html.escape(title)}</text>
  <text x="28" y="53" font-size="11.0" fill="#475569">{html.escape(sub)}</text>

  <!-- Left Card: Phase III -->
  <rect data-card="1" x="24" y="66" width="480" height="378" rx="8" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="34" y="88" font-size="11.8" font-weight="700" fill="#0f766e">{html.escape(p3_hdr)}</text>
  <text x="34" y="109" font-size="10.8" font-weight="600" fill="#334155">{html.escape(p3_s1)}</text>
  {axis_dec}
  {"".join(bars_dec)}
  <line x1="34" y1="272" x2="490" y2="272" stroke="#e2e8f0"/>
  <text x="34" y="289" font-size="10.8" font-weight="600" fill="#334155">{html.escape(p3_s2)}</text>
  {axis_syn}
  {"".join(bars_syn)}

  <!-- Right Card: Phase IV -->
  <rect data-card="1" x="518" y="66" width="498" height="378" rx="8" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="532" y="88" font-size="11.8" font-weight="700" fill="#0f766e">{html.escape(p4_hdr)}</text>
  <text x="532" y="109" font-size="10.8" font-weight="600" fill="#334155">{html.escape(p4_s1)}</text>
  {axis_ns}
  {"".join(bars_ns)}
  <line x1="532" y1="272" x2="1002" y2="272" stroke="#e2e8f0"/>
  <text x="532" y="289" font-size="10.8" font-weight="600" fill="#334155">{html.escape(p4_s2)}</text>
  {axis_con}
  {"".join(bars_con)}
</svg>"""
    audit_svg_no_overlaps(f"fig2_{lang}", svg)
    return svg


def main() -> None:
    p1_rev = json.loads((RESULTS_DIR / "phase1_revised_holdout_k30.json").read_text(encoding="utf-8"))
    p2 = json.loads((RESULTS_DIR / "phase2_confirmatory_k30.json").read_text(encoding="utf-8"))
    p3 = json.loads((RESULTS_DIR / "phase3_confirmatory_k30.json").read_text(encoding="utf-8"))
    p4 = json.loads((RESULTS_DIR / "phase4_confirmatory_k30.json").read_text(encoding="utf-8"))
    supp = json.loads((RESULTS_DIR / "v3_revision_statistical_supplements.json").read_text(encoding="utf-8"))
    r2 = json.loads((RESULTS_DIR / "v3_round2_controls_and_sensitivity_k30.json").read_text(encoding="utf-8"))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for lang in ("en", "de", "zh"):
        outputs[f"fig0_architecture_{lang}.svg"] = build_fig0_architecture(lang)
        outputs[f"fig1_phase12_embodied_rebasin_{lang}.svg"] = build_fig1(lang, p1_rev, p2, supp, r2)
        outputs[f"fig2_phase34_social_2x2_{lang}.svg"] = build_fig2(lang, p3, p4, supp, r2)

    for fname, content in outputs.items():
        path = FIG_DIR / fname
        path.write_text(content, encoding="utf-8")
        print(f"[PASS] Generated & XML-audited -> {path}")


if __name__ == "__main__":
    main()
