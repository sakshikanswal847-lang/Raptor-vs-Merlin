from __future__ import annotations

from pathlib import Path
from math import isclose
import re

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import image as mpimg
from matplotlib.backends.backend_pdf import PdfPages

import app


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "poster_outputs"
OUT.mkdir(parents=True, exist_ok=True)

A0_WIDTH_MM = 841.0
A0_HEIGHT_MM = 1189.0
MM_PER_INCH = 25.4
A0_WIDTH_IN = A0_WIDTH_MM / MM_PER_INCH
A0_HEIGHT_IN = A0_HEIGHT_MM / MM_PER_INCH

NAVY = "#17324D"
BLUE = app.COLOR_MERLIN
ORANGE = app.COLOR_RAPTOR
LIGHT_BLUE = "#EAF2F8"
LIGHT_ORANGE = "#FFF3E7"
LIGHT_GREY = "#F4F6F8"
MID_GREY = "#CBD5E0"
DARK_GREY = "#44546A"
WHITE = "#FFFFFF"


def validate_baseline(merlin: dict, raptor: dict) -> None:
    targets = {
        "Merlin mass flow": (float(merlin["m_dot_total"]), 305.55),
        "Raptor mass flow": (float(raptor["m_dot_total"]), 757.58),
        "Merlin pump power": (float(merlin["p_total_mw"]), 9.97),
        "Raptor pump power": (float(raptor["p_total_mw"]), 42.57),
        "Merlin Ve": (float(merlin["ve_m_s"]), 2765.48),
        "Raptor Ve": (float(raptor["ve_m_s"]), 3236.19),
    }
    for label, (actual, expected) in targets.items():
        if not isclose(actual, expected, rel_tol=0.002, abs_tol=0.02):
            raise ValueError(f"{label} validation failed: {actual:.4f} != {expected:.4f}")

    for engine in (merlin, raptor):
        flow_sum = float(engine["m_dot_fuel"]) + float(engine["m_dot_ox"])
        pump_sum = float(engine["p_fuel_mw"]) + float(engine["p_ox_mw"])
        if not isclose(flow_sum, float(engine["m_dot_total"]), abs_tol=1e-6):
            raise ValueError(f"{engine['name']} mass-flow balance failed")
        if not isclose(pump_sum, float(engine["p_total_mw"]), abs_tol=1e-6):
            raise ValueError(f"{engine['name']} pump-power balance failed")
    print("Baseline numerical validation: PASSED")


def save_individual_charts(merlin: dict, raptor: dict) -> dict:
    eff_df = app.compute_efficiency_sensitivity(merlin, raptor)
    dp_df = app.compute_pressure_sensitivity(merlin, raptor)
    paths = {}

    def finish(key, fig):
        path = OUT / f"PBL_CAS_03_{key}_chart.png"
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor=WHITE)
        paths[key] = path
        plt.close(fig)

    labels = ["Merlin 1D", "Raptor 3"]
    colors = [BLUE, ORANGE]

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    vals = [float(merlin["isp_s"]), float(raptor["isp_s"])]
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    ax.set_title("Specific Impulse Comparison", fontsize=20, fontweight="bold", color=NAVY)
    ax.set_ylabel("Specific Impulse, Isp (s)", fontsize=13)
    ax.set_ylim(0, 396)
    ax.grid(axis="y", alpha=0.25)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, val+6, f"{val:.1f} s",
                ha="center", va="bottom", fontsize=14, fontweight="bold")
    finish("isp", fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    fuel = [float(merlin["p_fuel_mw"]), float(raptor["p_fuel_mw"])]
    ox = [float(merlin["p_ox_mw"]), float(raptor["p_ox_mw"])]
    total = [float(merlin["p_total_mw"]), float(raptor["p_total_mw"])]
    pump_colors = [("#1F4E78", "#5B9BD5"), (ORANGE, "#F2A46F")]
    for i, label in enumerate(labels):
        ax.bar(label, fuel[i], color=pump_colors[i][0], width=0.55)
        ax.bar(label, ox[i], bottom=fuel[i], color=pump_colors[i][1], width=0.55)
    ax.set_title("Estimated Propellant Pump Shaft Power", fontsize=20, fontweight="bold", color=NAVY)
    ax.set_ylabel("Estimated Pump Shaft Power (MW)", fontsize=13)
    ax.set_ylim(0, 54)
    ax.grid(axis="y", alpha=0.25)
    ax.text(0.02, 0.97, "Dark segment: fuel pump  |  Light segment: oxidizer pump",
            transform=ax.transAxes, ha="left", va="top", fontsize=9, color=DARK_GREY)
    for i, val in enumerate(total):
        ax.text(i, val+1.2, f"TOTAL {val:.2f} MW", ha="center", va="bottom",
                fontsize=12, fontweight="bold")
    for i in range(2):
        ax.text(i, fuel[i]/2, f"{fuel[i]:.2f}", ha="center", va="center",
                fontsize=10, color=WHITE, fontweight="bold")
        ax.text(i, fuel[i]+ox[i]/2, f"{ox[i]:.2f}", ha="center", va="center",
                fontsize=10, color=WHITE, fontweight="bold")
    finish("pump", fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    vals = [float(merlin["ve_m_s"]), float(raptor["ve_m_s"])]
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    ax.set_title("Effective Exhaust Velocity", fontsize=20, fontweight="bold", color=NAVY)
    ax.set_ylabel("Effective Exhaust Velocity (m/s)", fontsize=13)
    ax.set_ylim(0, 3880)
    ax.grid(axis="y", alpha=0.25)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, val+55, f"{val:,.2f} m/s",
                ha="center", va="bottom", fontsize=13, fontweight="bold")
    finish("ve", fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    x = [0, 1]
    fuel_flow = [float(merlin["m_dot_fuel"]), float(raptor["m_dot_fuel"])]
    ox_flow = [float(merlin["m_dot_ox"]), float(raptor["m_dot_ox"])]
    total_flow = [float(merlin["m_dot_total"]), float(raptor["m_dot_total"])]
    bar_colors = [("#1F4E78", "#5B9BD5"), (ORANGE, "#F2A46F")]
    for i in x:
        ax.bar(i, fuel_flow[i], 0.52, color=bar_colors[i][0])
        ax.bar(i, ox_flow[i], 0.52, bottom=fuel_flow[i], color=bar_colors[i][1])
    ax.set_xticks(x, labels)
    ax.set_title("Calculated Propellant Mass-Flow Rate", fontsize=19, fontweight="bold", color=NAVY)
    ax.set_ylabel("Mass Flow Rate (kg/s)", fontsize=12)
    ax.set_ylim(0, 890)
    ax.grid(axis="y", alpha=0.25)
    ax.text(0.02, 0.97, "Dark segment: fuel  |  Light segment: oxidizer",
            transform=ax.transAxes, ha="left", va="top", fontsize=9, color=DARK_GREY)
    for i in x:
        ax.text(i, total_flow[i]+20, f"Total {total_flow[i]:.2f} kg/s",
                ha="center", fontsize=9.5, fontweight="bold")
        ax.text(i, fuel_flow[i]/2, f"{fuel_flow[i]:.2f}", ha="center",
                va="center", fontsize=8.5, color=WHITE, fontweight="bold")
        ax.text(i, fuel_flow[i]+ox_flow[i]/2, f"{ox_flow[i]:.2f}",
                ha="center", va="center", fontsize=8.5, color=NAVY, fontweight="bold")
    finish("mass", fig)

    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    ax.plot(eff_df["Pump Efficiency (%)"], eff_df["Merlin 1D Estimated Total Pump Power (MW)"],
            color=BLUE, linewidth=3, label="Merlin 1D")
    ax.plot(eff_df["Pump Efficiency (%)"], eff_df["Raptor 3 Estimated Total Pump Power (MW)"],
            color=ORANGE, linewidth=3, label="Raptor 3")
    ax.set_title("Pump Efficiency Sensitivity", fontsize=16, fontweight="bold", color=NAVY)
    ax.set_xlabel("Pump Efficiency (%)", fontsize=11)
    ax.set_ylabel("Estimated Total Pump Shaft Power (MW)", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    ax.text(0.02, -0.25,
            "Ppump ∝ 1/ηp: higher assumed efficiency lowers required shaft power.",
            transform=ax.transAxes, fontsize=9.5, color=DARK_GREY)
    ax.text(0.5, 1.13, "ILLUSTRATIVE SENSITIVITY STUDY — NOT ENGINE OPERATING DATA",
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=9.5, color="#7A3025", fontweight="bold")
    finish("eff", fig)

    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    ax.plot(dp_df["Assumed Pump Pressure Rise (MPa)"], dp_df["Merlin 1D Estimated Total Pump Power (MW)"],
            color=BLUE, linewidth=3, label="Merlin 1D")
    ax.plot(dp_df["Assumed Pump Pressure Rise (MPa)"], dp_df["Raptor 3 Estimated Total Pump Power (MW)"],
            color=ORANGE, linewidth=3, label="Raptor 3")
    ax.set_title("Pressure-Rise Sensitivity", fontsize=16, fontweight="bold", color=NAVY)
    ax.set_xlabel("Assumed Pump Pressure Rise (MPa)", fontsize=11)
    ax.set_ylabel("Estimated Total Pump Shaft Power (MW)", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    ax.text(0.02, -0.25,
            "Power rises approximately linearly with assumed pressure rise.",
            transform=ax.transAxes, fontsize=9.5, color=DARK_GREY)
    ax.text(0.5, 1.13, "ILLUSTRATIVE SENSITIVITY STUDY — NOT ENGINE OPERATING DATA",
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=9.5, color="#7A3025", fontweight="bold")
    finish("pressure", fig)
    return paths


def section_title(ax, x, y, w, title, color=NAVY, h=0.026):
    ax.add_patch(patches.Rectangle((x, y-h), w, h, transform=ax.transAxes,
                                   facecolor=color, edgecolor="none"))
    ax.text(x + 0.012, y-h/2, title, transform=ax.transAxes, va="center",
            ha="left", fontsize=18, fontweight="bold", color=WHITE)


def box(ax, x, y, w, h, face=LIGHT_GREY, edge=MID_GREY, lw=1.0):
    ax.add_patch(patches.FancyBboxPatch(
        (x, y), w, h, transform=ax.transAxes,
        boxstyle="round,pad=0.002,rounding_size=0.004",
        facecolor=face, edgecolor=edge, linewidth=lw,
    ))


def add_wrapped(ax, x, y, w, text, fontsize=9, color=DARK_GREY,
                weight="normal", ha="left", va="top", linespacing=1.25):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=fontsize,
            color=color, fontweight=weight, ha=ha, va=va, wrap=True,
            linespacing=linespacing, bbox=dict(boxstyle="square,pad=0",
                                               facecolor="none", edgecolor="none"))


def draw_cycle(ax, merlin, raptor):
    section_title(ax, 0.025, 0.855, 0.950,
                  "CYCLE ARCHITECTURES  |  SIMPLIFIED CONCEPTUAL FLOW", h=0.024)

    def node(x, y, w, h, text, edge, face=WHITE, color=DARK_GREY, fontsize=11):
        ax.add_patch(patches.FancyBboxPatch(
            (x, y), w, h, transform=ax.transAxes,
            boxstyle="round,pad=0.002,rounding_size=0.003",
            facecolor=face, edgecolor=edge, linewidth=1.2))
        ax.text(x+w/2, y+h/2, text, transform=ax.transAxes,
                ha="center", va="center", fontsize=fontsize,
                color=color, fontweight="bold", linespacing=1.0)

    def arrow(x1, y1, x2, y2, color, style="-|>", dashed=False):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), xycoords=ax.transAxes,
                    arrowprops=dict(arrowstyle=style, color=color, lw=1.4,
                                    linestyle="--" if dashed else "-"))

    box(ax, 0.025, 0.672, 0.465, 0.160, LIGHT_BLUE, "#A9C7E2")
    box(ax, 0.510, 0.672, 0.465, 0.160, LIGHT_ORANGE, "#E3B887")
    ax.text(0.2575, 0.817, "MERLIN 1D  |  GAS GENERATOR",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=17, fontweight="bold", color=BLUE)
    ax.text(0.7425, 0.817, "RAPTOR 3  |  FULL-FLOW STAGED COMBUSTION",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=17, fontweight="bold", color=ORANGE)

    # Merlin main path and open-cycle turbine-exhaust branch.
    my = 0.760
    m_nodes = [(0.045, .105, "Propellant tanks\nRP-1 + LOX"),
               (0.166, .080, "Pumps"),
               (0.263, .119, "Main combustion\nchamber"),
               (0.397, .070, "Nozzle")]
    for x, w, label in m_nodes:
        node(x, my, w, .033, label, BLUE, fontsize=10)
    for x1, x2 in [(0.150, .166), (.246, .263), (.382, .397)]:
        arrow(x1, my+.016, x2, my+.016, BLUE)
    node(.166, .696, .102, .034, "Gas generator", "#A64B3C",
         face="#FDE8E8", color="#7A3025", fontsize=9.5)
    node(.298, .696, .085, .034, "Turbine", "#A64B3C",
         face="#FDE8E8", color="#7A3025", fontsize=9.5)
    arrow(.205, my, .205, .730, "#A64B3C")
    arrow(.268, .713, .298, .713, "#A64B3C")
    arrow(.383, .713, .423, .713, "#A64B3C")
    ax.text(.427, .713, "Exhaust\n(open cycle)", transform=ax.transAxes,
            ha="left", va="center", fontsize=9.5, color="#7A3025")
    arrow(.320, .730, .220, .758, "#A64B3C", style="->", dashed=True)
    ax.text(.035, .681, "Turbine exhaust is not routed to the main chamber.",
            transform=ax.transAxes, fontsize=9.5, color=DARK_GREY, va="center")

    # Raptor parallel propellant streams and common staged flow path.
    stream_rows = [
        (.774, "Fuel tank · CH₄", "Fuel pump", "Fuel-rich preburner"),
        (.729, "LOX tank", "Oxidizer pump", "Oxidizer-rich preburner"),
    ]
    xs = [.525, .647, .758]
    widths = [.105, .096, .135]
    for y, a, b, c in stream_rows:
        node(xs[0], y, widths[0], .027, a, ORANGE, fontsize=9)
        node(xs[1], y, widths[1], .027, b, ORANGE, face="#FFE7CB", fontsize=9)
        node(xs[2], y, widths[2], .027, c, ORANGE, face="#FBD5A5", fontsize=9)
        arrow(xs[0]+widths[0], y+.0135, xs[1], y+.0135, ORANGE)
        arrow(xs[1]+widths[1], y+.0135, xs[2], y+.0135, ORANGE)
    node(.888, .750, .073, .045, "Turbines\n(full flow)", ORANGE,
         face="#F3A361", color=WHITE, fontsize=8.5)
    arrow(.893, .787, .914, .795, ORANGE)
    arrow(.893, .742, .914, .765, ORANGE)
    node(.639, .682, .153, .031, "Main combustion chamber", ORANGE,
         face="#F3A361", color=WHITE, fontsize=9.5)
    node(.814, .682, .105, .031, "Nozzle", ORANGE,
         face=ORANGE, color=WHITE, fontsize=9.5)
    ax.plot([.924, .924, .715], [.750, .720, .720],
            transform=ax.transAxes, color=ORANGE, lw=1.4)
    arrow(.715, .720, .715, .713, ORANGE)
    arrow(.792, .697, .814, .697, ORANGE)

    ax.text(.5, .660,
            "Educational flow representation; conceptual only, not a detailed SpaceX plumbing diagram.",
            transform=ax.transAxes, ha="center", va="center", fontsize=10.5,
            color=DARK_GREY, style="italic")


def add_chart(ax, path, x, y, w, h):
    box(ax, x, y, w, h, WHITE, MID_GREY)
    ia = ax.inset_axes([x+0.008, y+0.008, w-0.016, h-0.016],
                       transform=ax.transAxes)
    ia.imshow(mpimg.imread(path))
    ia.set_axis_off()


def build_poster(merlin: dict, raptor: dict, chart_paths: dict) -> tuple[Path, Path]:
    fig = plt.figure(figsize=(A0_WIDTH_IN, A0_HEIGHT_IN), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.patch.set_facecolor(WHITE)

    # Header and editable university/team information area.
    ax.add_patch(patches.Rectangle((0, 0.979), 1, 0.021, transform=ax.transAxes,
                                   facecolor=NAVY, edgecolor="none"))
    ax.text(0.025, 0.991, "B.TECH AEROSPACE ENGINEERING  |  THERMODYNAMICS PROJECT",
            transform=ax.transAxes, va="center", fontsize=12,
            color=WHITE, fontweight="bold")
    ax.text(0.975, 0.991, "PBL-CAS-03", transform=ax.transAxes,
            va="center", ha="right", fontsize=16, color=WHITE, fontweight="bold")
    ax.text(0.035, 0.966, "RAPTOR 3 vs MERLIN 1D",
            transform=ax.transAxes, va="top", fontsize=48,
            color=NAVY, fontweight="bold")
    ax.text(0.035, 0.935,
            "Thermodynamic Comparison of Full-Flow Staged-Combustion and Gas-Generator Rocket Engine Cycles",
            transform=ax.transAxes, va="top", fontsize=20, color=DARK_GREY)

    box(ax, 0.720, 0.884, 0.255, 0.066, LIGHT_GREY, MID_GREY)
    ax.text(0.735, 0.939, "UNIVERSITY / TEAM DETAILS",
            transform=ax.transAxes, va="top", fontsize=12,
            color=NAVY, fontweight="bold")
    ax.text(0.735, 0.919,
            "Logo: __________________________\nStudent names: __________________\nSAP IDs: __________  Mentor: __________",
            transform=ax.transAxes, va="top", fontsize=11, color=DARK_GREY,
            linespacing=1.45)

    box(ax, 0.025, 0.884, 0.675, 0.041, "#F3F6F9", "#D7E0E8")
    ax.text(0.038, 0.914, "OBJECTIVE",
            transform=ax.transAxes, va="top", fontsize=13,
            color=NAVY, fontweight="bold")
    ax.text(0.135, 0.914,
            "Compare thermodynamic performance and estimated propellant-pumping requirements of gas-generator and full-flow staged-combustion cycles using a simplified engineering model.",
            transform=ax.transAxes, va="top", fontsize=12.5,
            color=DARK_GREY, wrap=True)

    # Cycle architecture is the lead technical visual.
    draw_cycle(ax, merlin, raptor)
    ax.text(0.5, 0.648,
            "Merlin 1D uses a gas-generator architecture; Raptor 3 uses full-flow staged combustion.",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=13, color=NAVY, fontweight="bold")

    # Three-column row: the four headline model results.
    section_title(ax, 0.025, 0.632, 0.950, "BASELINE PERFORMANCE  |  CALCULATED MODEL RESULTS")
    add_chart(ax, chart_paths["isp"], 0.025, 0.420, 0.300, 0.180)
    add_chart(ax, chart_paths["pump"], 0.350, 0.420, 0.300, 0.180)
    add_chart(ax, chart_paths["ve"], 0.675, 0.420, 0.300, 0.180)

    ax.text(0.175, 0.414,
            "Selected Raptor Isp is approximately 17% higher.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=12, color=DARK_GREY)
    ax.text(0.500, 0.414,
            "Engineering estimate based on assumed pressure rise, propellant density and pump efficiency.\n"
            "Values are not published SpaceX turbopump measurements.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=11.5, color="#7A3025", fontweight="bold", linespacing=1.2)
    ax.text(0.825, 0.414,
            "Raptor's selected Isp corresponds to approximately 17% greater effective exhaust velocity.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=12, color=DARK_GREY)

    # Middle row: method/equations, supporting flow chart and full input classification.
    row_y, row_h = 0.253, 0.145
    box(ax, 0.025, row_y, 0.300, row_h, LIGHT_GREY, MID_GREY)
    ax.text(0.038, row_y+row_h-0.012, "METHOD & GOVERNING EQUATIONS",
            transform=ax.transAxes, va="top", fontsize=14,
            color=NAVY, fontweight="bold")
    ax.text(0.040, row_y+row_h-0.040,
            "ṁ = F / (Isp g₀)     [kg/s]\n"
            "ṁf = ṁ / (1 + O/F)     [kg/s]\n"
            "ṁox = ṁ − ṁf     [kg/s]\n"
            "Ppump = ṁ ΔP / (ρ ηp)     [W; MW = W/10⁶]\n"
            "Ve = Isp g₀     [m/s]",
            transform=ax.transAxes, va="top", fontsize=13,
            color=DARK_GREY, fontweight="bold", linespacing=1.5)
    ax.text(0.040, row_y+0.010,
            "Isp, O/F, propellant properties and pump inputs are illustrative model assumptions.",
            transform=ax.transAxes, va="bottom", fontsize=10.5, color=DARK_GREY)

    add_chart(ax, chart_paths["mass"], 0.350, row_y, 0.300, row_h)
    box(ax, 0.675, row_y, 0.300, row_h, WHITE, MID_GREY)
    ax.text(0.687, row_y+row_h-0.012, "DATA CLASSIFICATION & MODEL INPUTS",
            transform=ax.transAxes, va="top", fontsize=14,
            color=NAVY, fontweight="bold")
    input_rows = [
        ["CLASS / INPUT", "MERLIN 1D", "RAPTOR 3"],
        ["Public thrust", "845,000 N", "2,451,662.5 N"],
        ["Isp (assumed)", "282 s", "330 s"],
        ["O/F (assumed)", "2.5", "3.6"],
        ["Fuel density", "RP-1: 810 kg/m³", "CH₄: 420 kg/m³"],
        ["LOX density", "1140 kg/m³", "1140 kg/m³"],
        ["Pump ΔP", "25 MPa / pump", "35 MPa / pump"],
        ["Pump efficiency", "75%", "75%"],
    ]
    tx, ty = 0.687, row_y+row_h-0.036
    widths = [0.100, 0.087, 0.089]
    cell_h = 0.0122
    for r, row in enumerate(input_rows):
        for c, value in enumerate(row):
            x0 = tx + sum(widths[:c])
            y0 = ty-r*cell_h
            fill = NAVY if r == 0 else (LIGHT_BLUE if c == 1 else LIGHT_ORANGE if c == 2 else WHITE)
            text_color = WHITE if r == 0 else DARK_GREY
            ax.add_patch(patches.Rectangle(
                (x0, y0-cell_h), widths[c], cell_h, transform=ax.transAxes,
                facecolor=fill, edgecolor=MID_GREY, linewidth=0.55))
            ax.text(x0+0.003, y0-cell_h/2, value, transform=ax.transAxes,
                    va="center", ha="left", fontsize=9.5 if r else 10,
                    color=text_color, fontweight="bold" if r == 0 else "normal")
    ax.text(0.687, row_y+0.004,
            "Calculated outputs: mass flow, pump power and Ve. g₀ = 9.80665 m/s².",
            transform=ax.transAxes, va="bottom", fontsize=9.5, color=DARK_GREY)

    # Small sensitivity plots and a visually prominent engineering interpretation.
    section_title(ax, 0.025, 0.254, 0.950,
                  "SENSITIVITY ANALYSIS  |  INTERPRETATION", NAVY)
    add_chart(ax, chart_paths["eff"], 0.025, 0.095, 0.295, 0.123)
    add_chart(ax, chart_paths["pressure"], 0.335, 0.095, 0.295, 0.123)

    box(ax, 0.645, 0.095, 0.330, 0.123, "#F3F6F9", "#9FB3C8", lw=1.4)
    ax.text(0.660, 0.205, "KEY FINDINGS",
            transform=ax.transAxes, va="top", fontsize=18,
            color=NAVY, fontweight="bold")
    findings = (
        "• Higher selected Raptor thrust and Isp produce 2.48× the total propellant flow.\n"
        "• Higher flow, assumed pressure rise and lower methane density drive the larger pump-power estimate.\n"
        "• Pump efficiency and pressure rise affect shaft power in opposite directions.\n"
        "• These are modelled architecture trade-offs—not proprietary SpaceX performance data."
    )
    ax.text(0.660, 0.180, findings, transform=ax.transAxes, va="top",
            fontsize=12.5, color=DARK_GREY, linespacing=1.45)

    # Concise conclusion, limitations note and clearly marked source placeholders.
    box(ax, 0.025, 0.057, 0.950, 0.045, WHITE, MID_GREY)
    ax.text(0.038, 0.094, "CONCLUSION",
            transform=ax.transAxes, va="top", fontsize=15,
            color=NAVY, fontweight="bold")
    ax.text(0.160, 0.094,
            "With the selected inputs, Raptor 3 combines higher specific impulse and effective exhaust velocity with substantially greater flow and estimated pump power. "
            "Merlin 1D represents the simpler gas-generator cycle; Raptor 3 represents full-flow staged combustion. Pump-power values illustrate fluid-power "
            "relationships and are not measurements of proprietary turbomachinery.",
            transform=ax.transAxes, va="top", fontsize=12.2, color=DARK_GREY,
            wrap=True, linespacing=1.3)

    box(ax, 0.025, 0.006, 0.575, 0.043, "#FFF7E8", "#E3B887")
    ax.text(0.038, 0.043, "ASSUMPTIONS & LIMITATIONS",
            transform=ax.transAxes, va="top", fontsize=13,
            color=NAVY, fontweight="bold")
    ax.text(0.038, 0.024,
            "Thrust is treated as public specification. Isp, O/F, propellant densities, pump pressure rises and 75% pump efficiency are illustrative inputs—not verified internal SpaceX measurements. "
            "Estimated pump power is a simplified model output, not published turbopump data.",
            transform=ax.transAxes, va="top", fontsize=10.5, color=DARK_GREY,
            wrap=True, linespacing=1.25)

    box(ax, 0.615, 0.006, 0.360, 0.043, LIGHT_GREY, MID_GREY)
    ax.text(0.628, 0.043, "REFERENCES — PLACEHOLDERS TO REPLACE",
            transform=ax.transAxes, va="top", fontsize=13,
            color=NAVY, fontweight="bold")
    ax.text(0.628, 0.024,
            "[1] Verified public source: Raptor 3 thrust\n"
            "[2] Verified public source: Merlin 1D thrust\n"
            "[3] Rocket propulsion / thermodynamics reference for equations",
            transform=ax.transAxes, va="top", fontsize=10.5,
            color=DARK_GREY, linespacing=1.3)

    png_path = OUT / "PBL_CAS_03_Raptor_vs_Merlin_Poster.png"
    pdf_path = OUT / "PBL_CAS_03_Raptor_vs_Merlin_Poster.pdf"
    fig.savefig(png_path, dpi=200, facecolor=WHITE)
    with PdfPages(pdf_path) as pdf:
        pdf.savefig(fig, facecolor=WHITE, pad_inches=0)
    plt.close(fig)
    validate_pdf_page_size(pdf_path)
    return pdf_path, png_path


def validate_pdf_page_size(path: Path) -> None:
    content = path.read_bytes()
    media_box = re.search(
        rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]",
        content)
    if not media_box:
        raise ValueError("Could not verify generated PDF page dimensions")
    width_pt, height_pt = (float(value) for value in media_box.groups())
    width_mm, height_mm = width_pt*25.4/72, height_pt*25.4/72
    if not (isclose(width_mm, A0_WIDTH_MM, abs_tol=0.1)
            and isclose(height_mm, A0_HEIGHT_MM, abs_tol=0.1)):
        raise ValueError(f"PDF page is {width_mm:.2f} x {height_mm:.2f} mm, not A0 portrait")
    print(f"PDF page validation: PASSED ({width_mm:.1f} x {height_mm:.1f} mm, portrait)")


def main() -> None:
    merlin = app.calculate_engine(app.BASELINE_ENGINES["Merlin 1D"])
    raptor = app.calculate_engine(app.BASELINE_ENGINES["Raptor 3"])
    validate_baseline(merlin, raptor)
    chart_paths = save_individual_charts(merlin, raptor)
    pdf_path, png_path = build_poster(merlin, raptor, chart_paths)
    print(f"PDF: {pdf_path}")
    print(f"PNG: {png_path}")
    print(f"A0: {A0_WIDTH_MM:.0f} x {A0_HEIGHT_MM:.0f} mm portrait")


if __name__ == "__main__":
    main()
