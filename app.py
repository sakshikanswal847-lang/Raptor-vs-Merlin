"""
PBL-CAS-03 — Raptor 3 vs Merlin 1D
Full-Flow Staged-Combustion Cycle vs Gas-Generator Cycle

A beginner-friendly Streamlit dashboard comparing SpaceX Raptor 3 and Merlin 1D
using simplified thermodynamic/propulsion calculations and clearly labelled
illustrative engineering assumptions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# 1. CONSTANTS AND BASELINE ENGINE DATA
# ==============================================================================

# Standard gravitational acceleration (m/s^2)
G0 = 9.80665

# Output directory for optional local PNG exports
OUTPUT_DIR = Path(__file__).parent / "outputs"

# Color palette (clean, high-contrast academic aerospace styling)
COLOR_MERLIN = "#1F4E78"      # Deep Steel Blue
COLOR_RAPTOR = "#C55A11"      # Aerospace Copper / Burnt Orange
COLOR_FUEL_PUMP = "#1F4E78"   # Navy Blue (stacked bar)
COLOR_OX_PUMP = "#5B9BD5"     # Sky Blue (stacked bar)
COLOR_TOTAL_FLOW = "#2E75B6"  # Medium Blue (grouped bar)

# Baseline data:
# - Thrust is treated as a public engine specification.
# - All other numerical inputs are illustrative engineering assumptions for this academic model.
BASELINE_ENGINES: Dict[str, Dict[str, object]] = {
    "Merlin 1D": {
        "name": "Merlin 1D",
        "thrust_N": 845000.0,
        "isp_s": 282.0,
        "of_ratio": 2.5,
        "fuel_name": "RP-1",
        "fuel_density_kg_m3": 810.0,
        "ox_name": "LOX",
        "ox_density_kg_m3": 1140.0,
        "fuel_dp_mpa": 25.0,
        "ox_dp_mpa": 25.0,
        "pump_efficiency_pct": 75.0,
        "cycle": "Gas Generator",
    },
    "Raptor 3": {
        "name": "Raptor 3",
        "thrust_N": 2451662.5,
        "isp_s": 330.0,
        "of_ratio": 3.6,
        "fuel_name": "Methane / CH4",
        "fuel_density_kg_m3": 420.0,
        "ox_name": "LOX",
        "ox_density_kg_m3": 1140.0,
        "fuel_dp_mpa": 35.0,
        "ox_dp_mpa": 35.0,
        "pump_efficiency_pct": 75.0,
        "cycle": "Full-Flow Staged Combustion (FFSC)",
    },
}


# ==============================================================================
# 2. CORE ENGINEERING CALCULATION FUNCTIONS
# ==============================================================================

def calculate_pump_power_mw(
    mass_flow_kg_s: float | np.ndarray,
    dp_mpa: float | np.ndarray,
    density_kg_m3: float,
    efficiency_decimal: float | np.ndarray,
) -> float | np.ndarray:
    """
    Calculate estimated pump shaft power in MW.

    Formula:
        DeltaP_Pa = DeltaP_MPa * 1e6
        P_W = m_dot * DeltaP_Pa / (rho * eta)
        P_MW = P_W / 1e6
    """
    dp_pa = dp_mpa * 1e6
    power_w = (mass_flow_kg_s * dp_pa) / (density_kg_m3 * efficiency_decimal)
    return power_w / 1e6


def calculate_engine(params: Dict[str, object]) -> Dict[str, object]:
    """
    Compute propulsion mass flows, effective exhaust velocity, and
    estimated propellant pump shaft powers from engine inputs.
    """
    thrust_n = float(params["thrust_N"])
    isp_s = float(params["isp_s"])
    of_ratio = float(params["of_ratio"])
    fuel_density = float(params["fuel_density_kg_m3"])
    ox_density = float(params["ox_density_kg_m3"])
    fuel_dp_mpa = float(params["fuel_dp_mpa"])
    ox_dp_mpa = float(params["ox_dp_mpa"])
    pump_eff_pct = float(params["pump_efficiency_pct"])

    # Convert percentage efficiency (e.g., 75%) to decimal (0.75)
    eta = pump_eff_pct / 100.0

    # Effective exhaust velocity: Ve = Isp * g0 (m/s)
    ve_m_s = isp_s * G0

    # Total propellant mass flow: m_dot_total = F / (Isp * g0) (kg/s)
    m_dot_total = thrust_n / (isp_s * G0)

    # Mixture ratio O/F = m_dot_ox / m_dot_fuel
    m_dot_fuel = m_dot_total / (1.0 + of_ratio)
    m_dot_ox = m_dot_total - m_dot_fuel

    # Estimated pump shaft powers (MW)
    p_fuel_mw = float(
        calculate_pump_power_mw(m_dot_fuel, fuel_dp_mpa, fuel_density, eta)
    )
    p_ox_mw = float(
        calculate_pump_power_mw(m_dot_ox, ox_dp_mpa, ox_density, eta)
    )
    p_total_mw = p_fuel_mw + p_ox_mw

    return {
        "name": params["name"],
        "cycle": params["cycle"],
        "fuel_name": params["fuel_name"],
        "ox_name": params["ox_name"],
        "thrust_N": thrust_n,
        "thrust_kN": thrust_n / 1000.0,
        "isp_s": isp_s,
        "of_ratio": of_ratio,
        "fuel_density_kg_m3": fuel_density,
        "ox_density_kg_m3": ox_density,
        "fuel_dp_mpa": fuel_dp_mpa,
        "ox_dp_mpa": ox_dp_mpa,
        "pump_efficiency_pct": pump_eff_pct,
        "pump_efficiency_decimal": eta,
        "ve_m_s": ve_m_s,
        "m_dot_total": m_dot_total,
        "m_dot_fuel": m_dot_fuel,
        "m_dot_ox": m_dot_ox,
        "p_fuel_mw": p_fuel_mw,
        "p_ox_mw": p_ox_mw,
        "p_total_mw": p_total_mw,
    }


def compute_efficiency_sensitivity(
    merlin: Dict[str, object],
    raptor: Dict[str, object],
) -> pd.DataFrame:
    """
    Sweep pump efficiency from 50% to 95% using NumPy while keeping selected
    pressure rises, mass flows, and propellant densities constant.
    """
    eff_pct = np.linspace(50.0, 95.0, 46)
    eta_arr = eff_pct / 100.0

    merlin_power = (
        calculate_pump_power_mw(
            float(merlin["m_dot_fuel"]),
            float(merlin["fuel_dp_mpa"]),
            float(merlin["fuel_density_kg_m3"]),
            eta_arr,
        )
        + calculate_pump_power_mw(
            float(merlin["m_dot_ox"]),
            float(merlin["ox_dp_mpa"]),
            float(merlin["ox_density_kg_m3"]),
            eta_arr,
        )
    )

    raptor_power = (
        calculate_pump_power_mw(
            float(raptor["m_dot_fuel"]),
            float(raptor["fuel_dp_mpa"]),
            float(raptor["fuel_density_kg_m3"]),
            eta_arr,
        )
        + calculate_pump_power_mw(
            float(raptor["m_dot_ox"]),
            float(raptor["ox_dp_mpa"]),
            float(raptor["ox_density_kg_m3"]),
            eta_arr,
        )
    )

    return pd.DataFrame(
        {
            "Pump Efficiency (%)": eff_pct,
            "Merlin 1D Estimated Total Pump Power (MW)": np.round(merlin_power, 4),
            "Raptor 3 Estimated Total Pump Power (MW)": np.round(raptor_power, 4),
        }
    )


def compute_pressure_sensitivity(
    merlin: Dict[str, object],
    raptor: Dict[str, object],
) -> pd.DataFrame:
    """
    Sweep assumed fuel and oxidizer pump pressure rise together from 10 to 60 MPa
    using NumPy while keeping all other selected parameters constant.
    """
    dp_mpa = np.linspace(10.0, 60.0, 51)

    merlin_eta = float(merlin["pump_efficiency_decimal"])
    raptor_eta = float(raptor["pump_efficiency_decimal"])

    merlin_power = (
        calculate_pump_power_mw(
            float(merlin["m_dot_fuel"]),
            dp_mpa,
            float(merlin["fuel_density_kg_m3"]),
            merlin_eta,
        )
        + calculate_pump_power_mw(
            float(merlin["m_dot_ox"]),
            dp_mpa,
            float(merlin["ox_density_kg_m3"]),
            merlin_eta,
        )
    )

    raptor_power = (
        calculate_pump_power_mw(
            float(raptor["m_dot_fuel"]),
            dp_mpa,
            float(raptor["fuel_density_kg_m3"]),
            raptor_eta,
        )
        + calculate_pump_power_mw(
            float(raptor["m_dot_ox"]),
            dp_mpa,
            float(raptor["ox_density_kg_m3"]),
            raptor_eta,
        )
    )

    return pd.DataFrame(
        {
            "Assumed Pump Pressure Rise (MPa)": dp_mpa,
            "Merlin 1D Estimated Total Pump Power (MW)": np.round(merlin_power, 4),
            "Raptor 3 Estimated Total Pump Power (MW)": np.round(raptor_power, 4),
        }
    )


# ==============================================================================
# 3. POSTER VISUALS & PLOTLY CHART BUILDERS
# ==============================================================================

def _apply_poster_layout(fig: go.Figure, title: str, y_title: str, height: int = 460) -> go.Figure:
    """Apply consistent, poster-ready typography and clean styling to Plotly charts."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=20, color="#1A202C"), x=0.02),
        yaxis_title=y_title,
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Arial, sans-serif", size=13, color="#1A202C"),
        height=height,
        margin=dict(l=65, r=35, t=75, b=60),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E0", linewidth=1.2)
    fig.update_yaxes(gridcolor="#E2E8F0", linecolor="#CBD5E0", linewidth=1.2, zeroline=True, zerolinecolor="#CBD5E0")
    return fig


def create_cycle_schematic() -> go.Figure:
    """
    Create Visual 1: Simplified Conceptual Cycle Schematic comparing
    Merlin 1D (Gas-Generator Cycle) and Raptor 3 (Full-Flow Staged-Combustion).
    """
    fig = go.Figure()

    def add_box(x0: float, y0: float, x1: float, y1: float, text: str, fill: str, border: str, text_color: str = "#1A202C", font_size: int = 11) -> None:
        fig.add_shape(
            type="rect",
            x0=x0, y0=y0, x1=x1, y1=y1,
            fillcolor=fill,
            line=dict(color=border, width=1.8),
            layer="below",
        )
        fig.add_annotation(
            x=(x0 + x1) / 2.0,
            y=(y0 + y1) / 2.0,
            text=text,
            showarrow=False,
            font=dict(size=font_size, color=text_color, family="Arial, sans-serif"),
            align="center",
        )

    def add_arrow(x_start: float, y_start: float, x_end: float, y_end: float, color: str = "#2D3748", width: float = 2.0) -> None:
        fig.add_annotation(
            x=x_end,
            y=y_end,
            ax=x_start,
            ay=y_start,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1.1,
            arrowwidth=width,
            arrowcolor=color,
        )

    # Panel backgrounds & divider
    fig.add_shape(type="rect", x0=1, y0=6, x1=48.5, y1=95, fillcolor="#F7FAFC", line=dict(color="#CBD5E0", width=1.2), layer="below")
    fig.add_shape(type="rect", x0=51.5, y0=6, x1=99, y1=95, fillcolor="#FFFBF5", line=dict(color="#E2D5C5", width=1.2), layer="below")

    # Section Titles
    fig.add_annotation(
        x=24.75, y=91.5,
        text="<b>MERLIN 1D — GAS-GENERATOR CYCLE</b><br><span style='font-size:10px;color:#4A5568'>Open Cycle (Turbine exhaust routed overboard)</span>",
        showarrow=False, font=dict(size=13, color=COLOR_MERLIN), align="center",
    )
    fig.add_annotation(
        x=75.25, y=91.5,
        text="<b>RAPTOR 3 — FULL-FLOW STAGED-COMBUSTION</b><br><span style='font-size:10px;color:#4A5568'>Closed Cycle (All propellant feeds main chamber)</span>",
        showarrow=False, font=dict(size=13, color=COLOR_RAPTOR), align="center",
    )

    # ------------------------------------------------------------------
    # LEFT SIDE: MERLIN 1D (GAS-GENERATOR CYCLE)
    # Propellant Tanks -> Pumps -> Gas Generator -> Turbine
    #                         \-> Main Combustion Chamber -> Nozzle
    # ------------------------------------------------------------------
    add_box(8, 76, 30, 84, "<b>Propellant Tanks</b><br>RP-1 & LOX", "#EBF4FF", COLOR_MERLIN)
    add_box(8, 60, 30, 68, "<b>Propellant Pumps</b><br>Fuel & LOX Pumps", "#D6E8FA", COLOR_MERLIN)
    add_box(32, 60, 47, 68, "<b>Gas Generator</b><br>(Small Propellant Bleed)", "#FED7D7", "#9B2C2C", font_size=10)
    add_box(32, 43, 47, 51, "<b>Turbine</b><br>(Drives Pumps)", "#FEEBC8", "#9C4221", font_size=10)
    add_box(8, 30, 30, 39, "<b>Main Combustion<br>Chamber</b>", "#C3DAFE", COLOR_MERLIN)
    add_box(8, 12, 30, 21, "<b>Nozzle</b><br>Main Thrust Exhaust", "#1F4E78", COLOR_MERLIN, text_color="white")

    # Main propellant path (Tanks -> Pumps -> Main Chamber -> Nozzle)
    add_arrow(19, 76, 19, 68, COLOR_MERLIN)
    add_arrow(19, 60, 19, 39, COLOR_MERLIN)
    add_arrow(19, 30, 19, 21, COLOR_MERLIN)

    # Gas Generator branch (Pumps -> Gas Generator -> Turbine -> Exhaust)
    add_arrow(30, 64, 32, 64, "#9B2C2C")
    add_arrow(39.5, 60, 39.5, 51, "#9B2C2C")
    add_arrow(39.5, 43, 39.5, 32, "#9C4221")
    fig.add_annotation(
        x=39.5, y=27.5,
        text="<b>Turbine Exhaust</b><br>(Not sent to main<br>chamber)",
        showarrow=False,
        font=dict(size=10, color="#9C4221"),
        align="center",
    )

    # Mechanical shaft dashed link: Turbine -> Pumps
    fig.add_shape(type="line", x0=32, y0=47, x1=26, y1=60, line=dict(color="#4A5568", width=1.6, dash="dot"))
    fig.add_annotation(x=26.5, y=52.5, text="<i>Shaft power</i>", showarrow=False, font=dict(size=9, color="#4A5568"))

    # ------------------------------------------------------------------
    # RIGHT SIDE: RAPTOR 3 (FULL-FLOW STAGED-COMBUSTION)
    # Fuel Tank -> Fuel Pump -> Fuel-rich Preburner \
    #                                                -> Turbines -> Main Chamber -> Nozzle
    # LOX Tank  -> Ox Pump   -> Ox-rich Preburner   /
    # ------------------------------------------------------------------
    add_box(53.5, 76, 73.5, 84, "<b>Fuel Tank</b><br>CH4 (Methane)", "#EBF8FF", "#2B6CB0", font_size=10)
    add_box(76.5, 76, 96.5, 84, "<b>LOX Tank</b><br>Liquid Oxygen", "#EBF8FF", "#2B6CB0", font_size=10)

    add_box(53.5, 62, 73.5, 70, "<b>Fuel Pump</b>", "#FEEBC8", COLOR_RAPTOR, font_size=10)
    add_box(76.5, 62, 96.5, 70, "<b>Oxidizer Pump</b>", "#FEEBC8", COLOR_RAPTOR, font_size=10)

    add_box(53.5, 48, 73.5, 56, "<b>Fuel-Rich<br>Preburner</b>", "#FBD38D", COLOR_RAPTOR, font_size=10)
    add_box(76.5, 48, 96.5, 56, "<b>Oxidizer-Rich<br>Preburner</b>", "#FBD38D", COLOR_RAPTOR, font_size=10)

    add_box(56, 35, 94, 42, "<b>Fuel & Oxidizer Turbines</b><br>(Drive respective pumps; full propellant flow passes through)", "#F6AD55", "#7B341E", font_size=10)
    add_box(60, 22, 90, 30, "<b>Main Combustion Chamber</b><br>(Both gas streams react)", "#ED8936", "#7B341E", text_color="white", font_size=10)
    add_box(60, 10, 90, 18, "<b>Nozzle</b><br>Main Thrust Exhaust", COLOR_RAPTOR, COLOR_RAPTOR, text_color="white", font_size=10)

    # Arrows on FFSC side
    add_arrow(63.5, 76, 63.5, 70, COLOR_RAPTOR)
    add_arrow(86.5, 76, 86.5, 70, COLOR_RAPTOR)

    add_arrow(63.5, 62, 63.5, 56, COLOR_RAPTOR)
    add_arrow(86.5, 62, 86.5, 56, COLOR_RAPTOR)

    add_arrow(63.5, 48, 63.5, 42, COLOR_RAPTOR)
    add_arrow(86.5, 48, 86.5, 42, COLOR_RAPTOR)

    add_arrow(75, 35, 75, 30, "#7B341E")
    add_arrow(75, 22, 75, 18, "#7B341E")

    # Footer disclaimer inside schematic
    fig.add_annotation(
        x=50, y=2.5,
        text="Simplified Conceptual Cycle Schematic — Educational flow representation, not a detailed SpaceX plumbing diagram.",
        showarrow=False,
        font=dict(size=11, color="#4A5568"),
    )

    fig.update_layout(
        title=dict(text="Simplified Conceptual Cycle Schematic", font=dict(size=20, color="#1A202C"), x=0.02),
        xaxis=dict(range=[0, 100], visible=False, fixedrange=True),
        yaxis=dict(range=[0, 98], visible=False, fixedrange=True),
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=560,
        margin=dict(l=15, r=15, t=55, b=15),
    )
    return fig


def create_isp_chart(merlin: Dict[str, object], raptor: Dict[str, object]) -> go.Figure:
    """Create Visual 2: Specific Impulse Comparison bar chart."""
    engines = ["Merlin 1D", "Raptor 3"]
    isp_vals = [float(merlin["isp_s"]), float(raptor["isp_s"])]

    fig = go.Figure(
        data=[
            go.Bar(
                x=engines,
                y=isp_vals,
                marker_color=[COLOR_MERLIN, COLOR_RAPTOR],
                text=[f"{val:.1f} s" for val in isp_vals],
                textposition="outside",
                textfont=dict(size=14, color="#1A202C"),
                width=0.45,
            )
        ]
    )
    _apply_poster_layout(fig, "Specific Impulse Comparison", "Specific Impulse, Isp (s)")
    fig.update_yaxes(range=[0, max(isp_vals) * 1.2])
    return fig


def create_pump_power_chart(merlin: Dict[str, object], raptor: Dict[str, object]) -> go.Figure:
    """Create Visual 3: Stacked bar chart of Estimated Propellant Pump Shaft Power."""
    engines = ["Merlin 1D", "Raptor 3"]
    fuel_powers = [float(merlin["p_fuel_mw"]), float(raptor["p_fuel_mw"])]
    ox_powers = [float(merlin["p_ox_mw"]), float(raptor["p_ox_mw"])]
    total_powers = [float(merlin["p_total_mw"]), float(raptor["p_total_mw"])]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Fuel Pump Power",
            x=engines,
            y=fuel_powers,
            marker_color=COLOR_FUEL_PUMP,
            text=[f"{val:.2f}" for val in fuel_powers],
            textposition="inside",
            textfont=dict(color="white", size=12),
            width=0.45,
        )
    )
    fig.add_trace(
        go.Bar(
            name="Oxidizer Pump Power",
            x=engines,
            y=ox_powers,
            marker_color=COLOR_OX_PUMP,
            text=[f"{val:.2f}" for val in ox_powers],
            textposition="inside",
            textfont=dict(color="white", size=12),
            width=0.45,
        )
    )

    # Display total estimated pump shaft power above each stacked bar
    for engine_name, total_val in zip(engines, total_powers):
        fig.add_annotation(
            x=engine_name,
            y=total_val,
            text=f"<b>Total: {total_val:.2f} MW</b>",
            showarrow=False,
            yshift=14,
            font=dict(size=13, color="#1A202C"),
        )

    fig.update_layout(barmode="stack")
    _apply_poster_layout(fig, "Estimated Propellant Pump Shaft Power", "Estimated Pump Shaft Power (MW)")
    fig.update_yaxes(range=[0, max(total_powers) * 1.25])
    return fig


def create_ve_chart(merlin: Dict[str, object], raptor: Dict[str, object]) -> go.Figure:
    """Create Visual 4: Effective Exhaust Velocity Comparison bar chart."""
    engines = ["Merlin 1D", "Raptor 3"]
    ve_vals = [float(merlin["ve_m_s"]), float(raptor["ve_m_s"])]

    fig = go.Figure(
        data=[
            go.Bar(
                x=engines,
                y=ve_vals,
                marker_color=[COLOR_MERLIN, COLOR_RAPTOR],
                text=[f"{val:,.2f} m/s" for val in ve_vals],
                textposition="outside",
                textfont=dict(size=14, color="#1A202C"),
                width=0.45,
            )
        ]
    )
    _apply_poster_layout(fig, "Effective Exhaust Velocity Comparison", "Effective Exhaust Velocity (m/s)")
    fig.update_yaxes(range=[0, max(ve_vals) * 1.2])
    return fig


def create_mass_flow_chart(merlin: Dict[str, object], raptor: Dict[str, object]) -> go.Figure:
    """Create grouped bar chart for Fuel, Oxidizer, and Total Propellant Mass Flow."""
    engines = ["Merlin 1D", "Raptor 3"]
    fuel_flows = [float(merlin["m_dot_fuel"]), float(raptor["m_dot_fuel"])]
    ox_flows = [float(merlin["m_dot_ox"]), float(raptor["m_dot_ox"])]
    total_flows = [float(merlin["m_dot_total"]), float(raptor["m_dot_total"])]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Fuel Mass Flow",
            x=engines,
            y=fuel_flows,
            marker_color="#4A5568",
            text=[f"{v:.1f}" for v in fuel_flows],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Oxidizer Mass Flow",
            x=engines,
            y=ox_flows,
            marker_color=COLOR_OX_PUMP,
            text=[f"{v:.1f}" for v in ox_flows],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Total Mass Flow",
            x=engines,
            y=total_flows,
            marker_color=COLOR_RAPTOR,
            text=[f"{v:.1f}" for v in total_flows],
            textposition="outside",
        )
    )

    fig.update_layout(barmode="group")
    _apply_poster_layout(fig, "Propellant Mass-Flow Rate Comparison (Model Output)", "Mass Flow Rate (kg/s)")
    fig.update_yaxes(range=[0, max(total_flows) * 1.2])
    return fig


def create_efficiency_sensitivity(df_eff: pd.DataFrame) -> go.Figure:
    """Create Pump Efficiency Sensitivity line chart (50% to 95%)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df_eff["Pump Efficiency (%)"],
            y=df_eff["Merlin 1D Estimated Total Pump Power (MW)"],
            mode="lines",
            name="Merlin 1D (Model Estimate)",
            line=dict(color=COLOR_MERLIN, width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df_eff["Pump Efficiency (%)"],
            y=df_eff["Raptor 3 Estimated Total Pump Power (MW)"],
            mode="lines",
            name="Raptor 3 (Model Estimate)",
            line=dict(color=COLOR_RAPTOR, width=3),
        )
    )

    _apply_poster_layout(
        fig,
        "Pump Efficiency Sensitivity Study (P ∝ 1 / η)",
        "Estimated Total Pump Shaft Power (MW)",
    )
    fig.update_xaxes(title_text="Pump Efficiency (%)", showgrid=True, gridcolor="#E2E8F0")
    return fig


def create_pressure_sensitivity(df_dp: pd.DataFrame) -> go.Figure:
    """Create Pump Pressure-Rise Sensitivity line chart (10 MPa to 60 MPa)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df_dp["Assumed Pump Pressure Rise (MPa)"],
            y=df_dp["Merlin 1D Estimated Total Pump Power (MW)"],
            mode="lines",
            name="Merlin 1D (Model Estimate)",
            line=dict(color=COLOR_MERLIN, width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df_dp["Assumed Pump Pressure Rise (MPa)"],
            y=df_dp["Raptor 3 Estimated Total Pump Power (MW)"],
            mode="lines",
            name="Raptor 3 (Model Estimate)",
            line=dict(color=COLOR_RAPTOR, width=3),
        )
    )

    _apply_poster_layout(
        fig,
        "Pump Pressure-Rise Sensitivity Study (Illustrative Model Sweep)",
        "Estimated Total Pump Shaft Power (MW)",
    )
    fig.update_xaxes(title_text="Assumed Pump Pressure Rise (MPa)", showgrid=True, gridcolor="#E2E8F0")
    return fig


# ==============================================================================
# 4. PNG EXPORT & TABLE HELPERS
# ==============================================================================

def fig_to_png(fig: go.Figure, width: int = 1400, height: int = 850, scale: int = 2) -> Tuple[Optional[bytes], Optional[str]]:
    """
    Convert a Plotly figure to high-resolution PNG bytes using Kaleido.
    Returns (png_bytes, error_message) so environment issues never crash the app.
    """
    try:
        png_bytes = fig.to_image(format="png", width=width, height=height, scale=scale)
        return png_bytes, None
    except Exception as exc:
        return None, f"PNG export unavailable in this environment ({exc})."


def build_comparison_table(merlin: Dict[str, object], raptor: Dict[str, object]) -> pd.DataFrame:
    """Create a structured Pandas comparison table separating public specs, inputs, and outputs."""
    rows = [
        ("Public Specification", "Thrust (kN)", f"{float(raptor['thrust_kN']):.3f}", f"{float(merlin['thrust_kN']):.3f}"),
        ("Illustrative Model Input", "Specific Impulse (s)", f"{float(raptor['isp_s']):.2f}", f"{float(merlin['isp_s']):.2f}"),
        ("Illustrative Model Input", "Mixture Ratio O/F", f"{float(raptor['of_ratio']):.2f}", f"{float(merlin['of_ratio']):.2f}"),
        ("Illustrative Model Input", "Fuel Type", str(raptor["fuel_name"]), str(merlin["fuel_name"])),
        ("Illustrative Model Input", "Fuel Density (kg/m^3)", f"{float(raptor['fuel_density_kg_m3']):.1f}", f"{float(merlin['fuel_density_kg_m3']):.1f}"),
        ("Illustrative Model Input", "LOX Density (kg/m^3)", f"{float(raptor['ox_density_kg_m3']):.1f}", f"{float(merlin['ox_density_kg_m3']):.1f}"),
        ("Illustrative Model Input", "Fuel Pump Pressure Rise (MPa)", f"{float(raptor['fuel_dp_mpa']):.2f}", f"{float(merlin['fuel_dp_mpa']):.2f}"),
        ("Illustrative Model Input", "Oxidizer Pump Pressure Rise (MPa)", f"{float(raptor['ox_dp_mpa']):.2f}", f"{float(merlin['ox_dp_mpa']):.2f}"),
        ("Illustrative Model Input", "Pump Efficiency (%)", f"{float(raptor['pump_efficiency_pct']):.1f}", f"{float(merlin['pump_efficiency_pct']):.1f}"),
        ("Illustrative Model Input", "Cycle Type", str(raptor["cycle"]), str(merlin["cycle"])),
        ("Calculated Model Output", "Total Propellant Flow (kg/s)", f"{float(raptor['m_dot_total']):.2f}", f"{float(merlin['m_dot_total']):.2f}"),
        ("Calculated Model Output", "Fuel Flow (kg/s)", f"{float(raptor['m_dot_fuel']):.2f}", f"{float(merlin['m_dot_fuel']):.2f}"),
        ("Calculated Model Output", "Oxidizer Flow (kg/s)", f"{float(raptor['m_dot_ox']):.2f}", f"{float(merlin['m_dot_ox']):.2f}"),
        ("Calculated Model Output", "Estimated Fuel Pump Power (MW)", f"{float(raptor['p_fuel_mw']):.3f}", f"{float(merlin['p_fuel_mw']):.3f}"),
        ("Calculated Model Output", "Estimated Oxidizer Pump Power (MW)", f"{float(raptor['p_ox_mw']):.3f}", f"{float(merlin['p_ox_mw']):.3f}"),
        ("Calculated Model Output", "Estimated Total Pump Power (MW)", f"{float(raptor['p_total_mw']):.3f}", f"{float(merlin['p_total_mw']):.3f}"),
        ("Calculated Model Output", "Effective Exhaust Velocity (m/s)", f"{float(raptor['ve_m_s']):.2f}", f"{float(merlin['ve_m_s']):.2f}"),
    ]
    return pd.DataFrame(rows, columns=["Data Classification", "Parameter", "Raptor 3", "Merlin 1D"])


# ==============================================================================
# 5. SESSION STATE & SIDEBAR CONTROLS
# ==============================================================================

WIDGET_DEFAULTS = {
    "raptor_isp": float(BASELINE_ENGINES["Raptor 3"]["isp_s"]),
    "raptor_of": float(BASELINE_ENGINES["Raptor 3"]["of_ratio"]),
    "raptor_eff": float(BASELINE_ENGINES["Raptor 3"]["pump_efficiency_pct"]),
    "raptor_dp_fuel": float(BASELINE_ENGINES["Raptor 3"]["fuel_dp_mpa"]),
    "raptor_dp_ox": float(BASELINE_ENGINES["Raptor 3"]["ox_dp_mpa"]),
    "merlin_isp": float(BASELINE_ENGINES["Merlin 1D"]["isp_s"]),
    "merlin_of": float(BASELINE_ENGINES["Merlin 1D"]["of_ratio"]),
    "merlin_eff": float(BASELINE_ENGINES["Merlin 1D"]["pump_efficiency_pct"]),
    "merlin_dp_fuel": float(BASELINE_ENGINES["Merlin 1D"]["fuel_dp_mpa"]),
    "merlin_dp_ox": float(BASELINE_ENGINES["Merlin 1D"]["ox_dp_mpa"]),
}


def init_session_state() -> None:
    """Initialize sidebar slider keys in Streamlit session state."""
    for key, default_val in WIDGET_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = default_val


def reset_to_baseline() -> None:
    """Callback to restore all sidebar sliders to baseline values."""
    for key, default_val in WIDGET_DEFAULTS.items():
        st.session_state[key] = default_val


def render_sidebar() -> Tuple[Dict[str, object], Dict[str, object]]:
    """Render sidebar sliders and return current parameter dictionaries for both engines."""
    st.sidebar.header("Engine Model Controls")
    st.sidebar.caption("Adjust illustrative model assumptions independently. Thrust remains fixed at the public specification.")

    st.sidebar.button(
        "Reset to Baseline",
        on_click=reset_to_baseline,
        use_container_width=True,
    )

    with st.sidebar.expander("Raptor 3 (CH4 / LOX — FFSC)", expanded=True):
        st.slider("Specific Impulse, Isp (s)", 200.0, 400.0, step=1.0, key="raptor_isp")
        st.slider("Oxidizer-to-Fuel Ratio (O/F)", 1.5, 5.0, step=0.1, key="raptor_of")
        st.slider("Pump Efficiency (%)", 50.0, 95.0, step=1.0, key="raptor_eff")
        st.slider("Fuel Pump Pressure Rise (MPa)", 10.0, 60.0, step=0.5, key="raptor_dp_fuel")
        st.slider("Oxidizer Pump Pressure Rise (MPa)", 10.0, 60.0, step=0.5, key="raptor_dp_ox")

    with st.sidebar.expander("Merlin 1D (RP-1 / LOX — Gas Generator)", expanded=True):
        st.slider("Specific Impulse, Isp (s)", 200.0, 400.0, step=1.0, key="merlin_isp")
        st.slider("Oxidizer-to-Fuel Ratio (O/F)", 1.5, 5.0, step=0.1, key="merlin_of")
        st.slider("Pump Efficiency (%)", 50.0, 95.0, step=1.0, key="merlin_eff")
        st.slider("Fuel Pump Pressure Rise (MPa)", 10.0, 60.0, step=0.5, key="merlin_dp_fuel")
        st.slider("Oxidizer Pump Pressure Rise (MPa)", 10.0, 60.0, step=0.5, key="merlin_dp_ox")

    raptor_params = dict(BASELINE_ENGINES["Raptor 3"])
    raptor_params.update(
        {
            "isp_s": st.session_state["raptor_isp"],
            "of_ratio": st.session_state["raptor_of"],
            "pump_efficiency_pct": st.session_state["raptor_eff"],
            "fuel_dp_mpa": st.session_state["raptor_dp_fuel"],
            "ox_dp_mpa": st.session_state["raptor_dp_ox"],
        }
    )

    merlin_params = dict(BASELINE_ENGINES["Merlin 1D"])
    merlin_params.update(
        {
            "isp_s": st.session_state["merlin_isp"],
            "of_ratio": st.session_state["merlin_of"],
            "pump_efficiency_pct": st.session_state["merlin_eff"],
            "fuel_dp_mpa": st.session_state["merlin_dp_fuel"],
            "ox_dp_mpa": st.session_state["merlin_dp_ox"],
        }
    )

    return merlin_params, raptor_params


# ==============================================================================
# 6. MAIN DASHBOARD APPLICATION
# ==============================================================================

def main() -> None:
    st.set_page_config(
        page_title="PBL-CAS-03 | Raptor 3 vs Merlin 1D",
        page_icon="🚀",
        layout="wide",
    )

    init_session_state()
    merlin_params, raptor_params = render_sidebar()

    merlin = calculate_engine(merlin_params)
    raptor = calculate_engine(raptor_params)
    df_comparison = build_comparison_table(merlin, raptor)
    df_eff_sens = compute_efficiency_sensitivity(merlin, raptor)
    df_dp_sens = compute_pressure_sensitivity(merlin, raptor)

    # ------------------------------------------------------------------
    # TITLE & SCIENTIFIC DISCLAIMER
    # ------------------------------------------------------------------
    st.title("🚀 PBL-CAS-03 | Raptor 3 vs Merlin 1D")
    st.subheader("Thermodynamic Cycle & Propellant Pump Analysis")
    st.caption("B.Tech Aerospace Engineering Thermodynamics PBL — Full-Flow Staged-Combustion Cycle vs Gas-Generator Cycle")

    st.warning(
        "**Important Scientific Disclaimer:** Thrust values shown in this model represent **public engine specifications**. "
        "All other numerical inputs (specific impulse, O/F mixture ratio, propellant densities, pump pressure rises, and pump efficiency) "
        "are **illustrative engineering assumptions used for this academic model**, not verified SpaceX internal telemetry or hardware measurements. "
        "All pump power results represent **Estimated Pump Shaft Power** computed from simplified incompressible pumping equations."
    )

    # ------------------------------------------------------------------
    # BASELINE / CURRENT INPUTS SUMMARY
    # ------------------------------------------------------------------
    with st.expander("Current Model Inputs (Public Specification vs Illustrative Assumptions)", expanded=False):
        input_cols = st.columns(2)
        with input_cols[0]:
            st.markdown("**Raptor 3 (Current Inputs)**")
            st.write(
                f"- **Public Specification — Thrust:** {float(raptor['thrust_kN']):,.3f} kN ({float(raptor['thrust_N']):,.1f} N)\n"
                f"- **Illustrative Input — Isp:** {float(raptor['isp_s']):.1f} s | **O/F:** {float(raptor['of_ratio']):.2f}\n"
                f"- **Illustrative Input — Fuel:** {raptor['fuel_name']} ({float(raptor['fuel_density_kg_m3']):.0f} kg/m³) | **LOX:** {float(raptor['ox_density_kg_m3']):.0f} kg/m³\n"
                f"- **Illustrative Input — Pump ΔP:** Fuel {float(raptor['fuel_dp_mpa']):.1f} MPa, LOX {float(raptor['ox_dp_mpa']):.1f} MPa | **η:** {float(raptor['pump_efficiency_pct']):.0f}%"
            )
        with input_cols[1]:
            st.markdown("**Merlin 1D (Current Inputs)**")
            st.write(
                f"- **Public Specification — Thrust:** {float(merlin['thrust_kN']):,.2f} kN ({float(merlin['thrust_N']):,.1f} N)\n"
                f"- **Illustrative Input — Isp:** {float(merlin['isp_s']):.1f} s | **O/F:** {float(merlin['of_ratio']):.2f}\n"
                f"- **Illustrative Input — Fuel:** {merlin['fuel_name']} ({float(merlin['fuel_density_kg_m3']):.0f} kg/m³) | **LOX:** {float(merlin['ox_density_kg_m3']):.0f} kg/m³\n"
                f"- **Illustrative Input — Pump ΔP:** Fuel {float(merlin['fuel_dp_mpa']):.1f} MPa, LOX {float(merlin['ox_dp_mpa']):.1f} MPa | **η:** {float(merlin['pump_efficiency_pct']):.0f}%"
            )

    # ------------------------------------------------------------------
    # KEY PERFORMANCE METRICS
    # ------------------------------------------------------------------
    st.markdown("### Key Performance Metrics")

    st.markdown("**Raptor 3 — Full-Flow Staged Combustion (FFSC)**")
    r_cols = st.columns(5)
    r_cols[0].metric("Thrust (Public Spec)", f"{float(raptor['thrust_kN']):,.1f} kN")
    r_cols[1].metric("Specific Impulse (Assumed)", f"{float(raptor['isp_s']):.1f} s")
    r_cols[2].metric("Total Mass Flow", f"{float(raptor['m_dot_total']):.2f} kg/s")
    r_cols[3].metric("Est. Total Pump Power", f"{float(raptor['p_total_mw']):.2f} MW")
    r_cols[4].metric("Effective Exhaust Velocity", f"{float(raptor['ve_m_s']):,.1f} m/s")

    st.markdown("**Merlin 1D — Gas-Generator Cycle**")
    m_cols = st.columns(5)
    m_cols[0].metric("Thrust (Public Spec)", f"{float(merlin['thrust_kN']):,.1f} kN")
    m_cols[1].metric("Specific Impulse (Assumed)", f"{float(merlin['isp_s']):.1f} s")
    m_cols[2].metric("Total Mass Flow", f"{float(merlin['m_dot_total']):.2f} kg/s")
    m_cols[3].metric("Est. Total Pump Power", f"{float(merlin['p_total_mw']):.2f} MW")
    m_cols[4].metric("Effective Exhaust Velocity", f"{float(merlin['ve_m_s']):,.1f} m/s")

    st.divider()

    # ------------------------------------------------------------------
    # FOUR MAIN POSTER-READY VISUALS
    # ------------------------------------------------------------------
    st.header("Poster-Ready Visuals")
    st.caption("High-contrast, publication-style charts formatted for direct inclusion on the PBL project poster.")

    # Visual 1: Cycle Schematic (full width)
    fig_schematic = create_cycle_schematic()
    st.plotly_chart(fig_schematic, use_container_width=True)

    # Visual 2 & Visual 3 side by side
    v_col1, v_col2 = st.columns(2)
    with v_col1:
        fig_isp = create_isp_chart(merlin, raptor)
        st.plotly_chart(fig_isp, use_container_width=True)
        st.caption("Higher specific impulse corresponds to greater effective exhaust velocity for the same g0.")

    with v_col2:
        fig_pump = create_pump_power_chart(merlin, raptor)
        st.plotly_chart(fig_pump, use_container_width=True)
        st.caption(
            "Engineering estimate based on assumed pressure rise, propellant density and pump efficiency. "
            "These values are not published SpaceX pump measurements."
        )

    # Visual 4: Effective Exhaust Velocity Comparison
    fig_ve = create_ve_chart(merlin, raptor)
    st.plotly_chart(fig_ve, use_container_width=True)
    st.caption("Effective exhaust velocity computed directly from Ve = Isp × g0 (not thermal or overall engine efficiency).")

    st.divider()

    # ------------------------------------------------------------------
    # COMPARISON TABLE
    # ------------------------------------------------------------------
    st.header("Engine Comparison Table")
    st.dataframe(df_comparison, use_container_width=True, hide_index=True)

    st.divider()

    # ------------------------------------------------------------------
    # ADDITIONAL ENGINEERING SENSITIVITY ANALYSIS
    # ------------------------------------------------------------------
    st.header("Engineering Sensitivity Analysis")
    st.caption("Supporting parametric analysis based on the current model inputs (not actual engine test telemetry).")

    fig_mass_flow = create_mass_flow_chart(merlin, raptor)
    st.plotly_chart(fig_mass_flow, use_container_width=True)

    s_col1, s_col2 = st.columns(2)
    with s_col1:
        fig_eff = create_efficiency_sensitivity(df_eff_sens)
        st.plotly_chart(fig_eff, use_container_width=True)
        st.caption("Demonstrates the inverse relationship between estimated pump shaft power and pump efficiency (P ∝ 1/η) at fixed pressure rise and mass flow.")

    with s_col2:
        fig_dp = create_pressure_sensitivity(df_dp_sens)
        st.plotly_chart(fig_dp, use_container_width=True)
        st.caption("Sensitivity study varying fuel and oxidizer pump pressure rises together from 10 to 60 MPa — not actual engine operating data.")

    st.divider()

    # ------------------------------------------------------------------
    # EDUCATIONAL CYCLE EXPLANATION
    # ------------------------------------------------------------------
    with st.expander("How the Two Engine Cycles Differ", expanded=False):
        st.markdown(
            """
            #### Merlin 1D — Gas-Generator Cycle
            - A small fraction of the fuel and oxidizer is routed into a separate **gas generator** and burned to produce hot gas.
            - This hot gas expands through a **turbine** that mechanically drives the fuel and oxidizer turbopumps.
            - Because it is an **open-cycle** architecture, the turbine exhaust is dumped overboard rather than routed into the main combustion chamber.
            - Gas-generator engines are generally mechanically simpler and easier to develop, though venting turbine exhaust reduces overall propellant utilization relative to closed cycles.

            #### Raptor 3 — Full-Flow Staged-Combustion (FFSC) Cycle
            - Instead of venting turbine drive gas, **all propellant streams** pass through preburners and turbines before entering the **main combustion chamber**.
            - One preburner runs **fuel-rich** (excess methane) to drive the fuel turbopump, while a second preburner runs **oxidizer-rich** (excess LOX) to drive the oxidizer turbopump.
            - Both preburner exhaust streams enter the main combustion chamber in gas phase, where complete combustion occurs.
            - Conceptually, routing the full mass flow through the turbines provides high turbine mass flow at lower turbine temperatures, enabling very high chamber/pump pressures compared to a traditional gas-generator cycle.
            """
        )

    # ------------------------------------------------------------------
    # EQUATIONS USED
    # ------------------------------------------------------------------
    with st.expander("Equations Used in This Model", expanded=False):
        st.latex(r"\dot{m}_{\text{total}} = \frac{F}{I_{sp} \cdot g_0}")
        st.latex(r"\dot{m}_{\text{fuel}} = \frac{\dot{m}_{\text{total}}}{1 + (O/F)}")
        st.latex(r"\dot{m}_{\text{ox}} = \dot{m}_{\text{total}} - \dot{m}_{\text{fuel}}")
        st.latex(r"P_{\text{pump}} = \frac{\dot{m} \cdot \Delta P}{\rho \cdot \eta_p}")
        st.latex(r"V_e = I_{sp} \cdot g_0")
        st.markdown(
            """
            **Variable Definitions & Units:**
            - $F$: Thrust (N) — public engine specification
            - $I_{sp}$: Specific impulse (s) — illustrative model input
            - $g_0 = 9.80665\\text{ m/s}^2$: Standard gravitational acceleration
            - $V_e$: Effective exhaust velocity (m/s)
            - $\\dot{m}_{\\text{total}}, \\dot{m}_{\\text{fuel}}, \\dot{m}_{\\text{ox}}$: Total, fuel, and oxidizer mass flow rates (kg/s)
            - $O/F$: Oxidizer-to-fuel mass mixture ratio (dimensionless)
            - $\\Delta P$: Assumed pump pressure rise converted from MPa to Pa ($\\Delta P_{\\text{Pa}} = \\Delta P_{\\text{MPa}} \\times 10^6$)
            - $\\rho$: Propellant density ($\\text{kg/m}^3$)
            - $\\eta_p$: Pump efficiency as a decimal ($0.50$ to $0.95$)
            - $P_{\\text{pump}}$: Estimated pump shaft power in Watts (W), divided by $10^6$ for display in Megawatts (MW)
            """
        )

    st.divider()

    # ------------------------------------------------------------------
    # CSV & HIGH-RESOLUTION PNG EXPORTS
    # ------------------------------------------------------------------
    st.header("Downloads (CSV Data & Poster PNGs)")

    csv_col1, csv_col2, csv_col3 = st.columns(3)
    with csv_col1:
        st.download_button(
            label="Download Current Results CSV",
            data=df_comparison.to_csv(index=False).encode("utf-8"),
            file_name="pbl_cas_03_comparison_results.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with csv_col2:
        st.download_button(
            label="Download Efficiency Sensitivity CSV",
            data=df_eff_sens.to_csv(index=False).encode("utf-8"),
            file_name="pbl_cas_03_efficiency_sensitivity.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with csv_col3:
        st.download_button(
            label="Download Pressure Sensitivity CSV",
            data=df_dp_sens.to_csv(index=False).encode("utf-8"),
            file_name="pbl_cas_03_pressure_sensitivity.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.subheader("High-Resolution Poster PNG Exports")
    poster_figures = [
        ("simplified_cycle_schematic.png", "Cycle Schematic PNG", fig_schematic, 1500, 880),
        ("specific_impulse_comparison.png", "Specific Impulse PNG", fig_isp, 1200, 750),
        ("estimated_pump_power_comparison.png", "Estimated Pump Power PNG", fig_pump, 1200, 750),
        ("effective_exhaust_velocity.png", "Effective Exhaust Velocity PNG", fig_ve, 1200, 750),
        ("mass_flow_comparison.png", "Mass Flow Comparison PNG", fig_mass_flow, 1200, 750),
        ("efficiency_sensitivity.png", "Efficiency Sensitivity PNG", fig_eff, 1200, 750),
        ("pressure_sensitivity.png", "Pressure Sensitivity PNG", fig_dp, 1200, 750),
    ]

    png_errors = []
    png_cols = st.columns(4)
    for idx, (filename, label, figure, width, height) in enumerate(poster_figures):
        png_bytes, err = fig_to_png(figure, width=width, height=height, scale=2)
        with png_cols[idx % 4]:
            if png_bytes is not None:
                st.download_button(
                    label=label,
                    data=png_bytes,
                    file_name=filename,
                    mime="image/png",
                    key=f"dl_{filename}",
                    use_container_width=True,
                )
            else:
                png_errors.append(err)
                st.button(
                    label=f"{label} (Unavailable)",
                    disabled=True,
                    key=f"disabled_{filename}",
                    use_container_width=True,
                )

    if png_errors:
        st.info(
            "Static PNG download is currently unavailable because Plotly/Kaleido could not render an image in this runtime "
            f"({png_errors[0]}). Interactive charts remain fully functional, and you can also use each chart's top-right camera icon."
        )
    else:
        if st.button("Save All Poster PNGs to outputs/ Folder"):
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            saved_count = 0
            for filename, _, figure, width, height in poster_figures:
                png_bytes, _ = fig_to_png(figure, width=width, height=height, scale=2)
                if png_bytes is not None:
                    (OUTPUT_DIR / filename).write_bytes(png_bytes)
                    saved_count += 1
            st.success(f"Saved {saved_count} high-resolution PNG files into `{OUTPUT_DIR}`.")

    # ------------------------------------------------------------------
    # DATA CLASSIFICATION & LIMITATIONS
    # ------------------------------------------------------------------
    st.divider()
    st.header("Data Classification & Model Limitations")
    st.markdown(
        """
        - **Public Engine Specifications:** Only the reference thrust values (Raptor 3: `2,451,662.5 N`; Merlin 1D: `845,000 N`) are treated as public specifications.
        - **Illustrative Engineering Assumptions:** Specific impulse, mixture ratio (O/F), propellant densities, pump pressure rises, and pump efficiencies are academic assumptions chosen to demonstrate cycle differences and parametric trends.
        - **Model Simplifications:** Pump power uses a steady-state, incompressible fluid pumping approximation ($P = \\dot{m} \\Delta P / (\\rho \\eta_p)$) and does not capture cryogenic compressibility, preburner gas-generator bleed splits, regenerative cooling pressure drops, or turbine thermal-mechanical losses.
        - **Specific Impulse vs Efficiency:** Specific impulse ($I_{sp}$) and effective exhaust velocity ($V_e = I_{sp} g_0$) measure propellant mass efficiency / impulse per unit propellant weight, **not** thermodynamic cycle thermal efficiency.
        """
    )


if __name__ == "__main__":
    main()
