"""Plotly figures for the notebook entry workbench."""

from __future__ import annotations

from typing import Iterable

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from rfd.trajectory import CorridorCase, Trajectory


def trajectory_dashboard(trajectory: Trajectory) -> go.Figure:
    """Create the standard six-panel exploratory trajectory dashboard."""

    figure = make_subplots(rows=2, cols=3, subplot_titles=(
        "Altitude–velocity", "Altitude–downrange", "Dynamic pressure–Mach",
        "Load factor", "Heat flux", "Cumulative heat load",
    ))
    traces = (
        (trajectory.velocity_m_s, trajectory.altitude_m / 1000.0, "Velocity (m/s)", "Altitude (km)"),
        (trajectory.downrange_m / 1000.0, trajectory.altitude_m / 1000.0, "Downrange (km)", "Altitude (km)"),
        (trajectory.mach, trajectory.dynamic_pressure_pa / 1000.0, "Mach", "q (kPa)"),
        (trajectory.time_s, trajectory.load_factor_g, "Time (s)", "Load factor (g)"),
        (trajectory.time_s, trajectory.heat_flux_w_m2 / 1e6, "Time (s)", "Heat flux (MW/m²)"),
        (trajectory.time_s, trajectory.heat_load_j_m2 / 1e6, "Time (s)", "Heat load (MJ/m²)"),
    )
    for index, (x, y, x_title, y_title) in enumerate(traces):
        row, column = index // 3 + 1, index % 3 + 1
        figure.add_trace(go.Scatter(x=x, y=y, mode="lines", showlegend=False), row=row, col=column)
        figure.update_xaxes(title_text=x_title, row=row, col=column)
        figure.update_yaxes(title_text=y_title, row=row, col=column)
    figure.update_layout(title=f"Illustrative entry — {trajectory.termination}", height=700)
    return figure


def ground_track(trajectory: Trajectory) -> go.Figure:
    figure = go.Figure(go.Scattergeo(lat=trajectory.latitude_deg, lon=trajectory.longitude_deg, mode="lines"))
    figure.update_layout(title="Planar ground-track approximation", geo={"projection_type": "equirectangular"})
    return figure


def corridor_plot(cases: Iterable[CorridorCase]) -> go.Figure:
    """Plot altitude–velocity corridor traces, labelled as illustrative."""

    figure = go.Figure()
    for case in cases:
        label = f"V={case.velocity_m_s:.0f} m/s, γ={case.flight_path_angle_deg:.2f}°, α={case.angle_of_attack_deg:.1f}°"
        figure.add_trace(go.Scatter(x=case.trajectory.velocity_m_s, y=case.trajectory.altitude_m / 1000.0, mode="lines", name=label))
    figure.update_layout(
        title="Illustrative deterministic trajectory corridor — not a validated flight envelope",
        xaxis_title="Velocity (m/s)", yaxis_title="Altitude (km)",
    )
    return figure
