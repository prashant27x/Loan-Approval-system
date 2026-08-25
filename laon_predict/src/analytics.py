"""
User Personal Analytics & Visualization Module
Generates dark-themed Matplotlib visual charts strictly isolated to the logged-in user's prediction history.
"""

from typing import Optional, Tuple
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from src.database import get_user_predictions_dataframe

# UI Palette constants matching modern dark theme
THEME_BG = "#0F172A"        # Slate 900
THEME_PANEL = "#1E293B"     # Slate 800
THEME_TEXT = "#F8FAFC"      # Slate 50
THEME_MUTED = "#94A3B8"     # Slate 400
THEME_GREEN = "#10B981"     # Emerald 500
THEME_RED = "#EF4444"       # Rose 500
THEME_BLUE = "#3B82F6"      # Blue 500
THEME_PURPLE = "#8B5CF6"    # Purple 500
THEME_AMBER = "#F59E0B"     # Amber 500
THEME_GRID = "#334155"      # Slate 700


def set_plot_styling(ax, title: str = "", xlabel: str = "", ylabel: str = ""):
    """Apply consistent dark styling to a Matplotlib axis."""
    ax.set_facecolor(THEME_PANEL)
    ax.tick_params(colors=THEME_MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(THEME_GRID)
        spine.set_linewidth(1.0)
    if title:
        ax.set_title(title, color=THEME_TEXT, fontsize=11, fontweight="bold", pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, color=THEME_MUTED, fontsize=9, labelpad=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=THEME_MUTED, fontsize=9, labelpad=8)
    ax.grid(True, linestyle="--", alpha=0.3, color=THEME_GRID)


def create_empty_state_figure(message: str = "No Prediction Data Available Yet") -> Figure:
    """Render a clean placeholder figure when user has 0 predictions."""
    fig = Figure(figsize=(8, 4.8), dpi=100, facecolor=THEME_PANEL)
    ax = fig.add_subplot(111)
    ax.set_facecolor(THEME_PANEL)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    
    ax.text(
        0.5, 0.55,
        message,
        ha="center", va="center",
        color=THEME_TEXT,
        fontsize=14,
        fontweight="bold",
        transform=ax.transAxes
    )
    ax.text(
        0.5, 0.42,
        "Perform loan predictions in the 'Predict Loan' section to generate your personal analytics.",
        ha="center", va="center",
        color=THEME_MUTED,
        fontsize=10,
        transform=ax.transAxes
    )
    fig.tight_layout()
    return fig


def generate_user_chart(user_id: str, chart_type: str = "status") -> Figure:
    """
    Generate an individual chart figure for the logged-in user.
    chart_type: 'status', 'loan_amount', 'credit_score', 'income', 'trend'
    """
    df = get_user_predictions_dataframe(user_id=user_id)
    if df.empty or len(df) == 0:
        return create_empty_state_figure()

    fig = Figure(figsize=(8.2, 4.8), dpi=100, facecolor=THEME_PANEL)
    ax = fig.add_subplot(111)

    if chart_type == "status":
        # 1. Approved vs Rejected Donut Chart
        approved_count = int(df["prediction_result"].str.contains("Approve", case=False, na=False).sum() - 
                             df["prediction_result"].str.contains("Not", case=False, na=False).sum())
        approved_count = max(0, approved_count)
        rejected_count = max(0, len(df) - approved_count)

        counts = [approved_count, rejected_count]
        labels = ["Approved", "Rejected"]
        colors = [THEME_GREEN, THEME_RED]
        
        # Remove zero entries for clean rendering
        non_zeros = [(c, l, col) for c, l, col in zip(counts, labels, colors) if c > 0]
        if non_zeros:
            plot_counts = [x[0] for x in non_zeros]
            plot_labels = [f"{x[1]} ({x[0]})" for x in non_zeros]
            plot_colors = [x[2] for x in non_zeros]
            
            wedges, texts, autotexts = ax.pie(
                plot_counts,
                labels=plot_labels,
                autopct="%1.1f%%",
                startangle=140,
                colors=plot_colors,
                textprops=dict(color=THEME_TEXT, fontsize=10, fontweight="bold"),
                wedgeprops=dict(width=0.45, edgecolor=THEME_BG, linewidth=2)
            )
            for at in autotexts:
                at.set_color("#FFFFFF")
                at.set_fontsize(10)
        else:
            ax.text(0.5, 0.5, "No Data", ha="center", va="center", color=THEME_TEXT)

        ax.set_title("My Portfolio: Approved vs Rejected Predictions", color=THEME_TEXT, fontsize=12, fontweight="bold", pad=15)

    elif chart_type == "loan_amount":
        # 2. Requested Loan Amount Distribution
        loan_amounts = df["loan_amount_requested"].dropna() / 100000.0  # In Lakhs
        set_plot_styling(ax, title="Requested Loan Amount Distribution (₹ Lakhs)", xlabel="Loan Amount (₹ Lakhs)", ylabel="Number of Applications")
        
        bins = min(max(5, len(df)), 15)
        n, bins_out, patches = ax.hist(loan_amounts, bins=bins, color=THEME_BLUE, edgecolor=THEME_BG, alpha=0.85, rwidth=0.88)
        
        # Add average line
        mean_val = float(loan_amounts.mean())
        ax.axvline(mean_val, color=THEME_AMBER, linestyle="--", linewidth=2, label=f"Average: ₹{mean_val:.2f}L")
        ax.legend(facecolor=THEME_PANEL, edgecolor=THEME_GRID, labelcolor=THEME_TEXT)

    elif chart_type == "credit_score":
        # 3. Credit Score Distribution
        scores = df["credit_score"].dropna()
        set_plot_styling(ax, title="Applicant Credit Score Distribution", xlabel="Credit Score (300 - 850)", ylabel="Frequency")
        
        bins = min(max(5, len(df)), 12)
        ax.hist(scores, bins=bins, color=THEME_PURPLE, edgecolor=THEME_BG, alpha=0.85, rwidth=0.88)
        
        # Benchmark regulatory cutoff line at 650
        ax.axvline(650, color=THEME_RED, linestyle="--", linewidth=2, label="Benchmark Cutoff (650)")
        mean_score = float(scores.mean())
        ax.axvline(mean_score, color=THEME_GREEN, linestyle="-.", linewidth=2, label=f"My Average: {mean_score:.0f}")
        ax.set_xlim(300, 850)
        ax.legend(facecolor=THEME_PANEL, edgecolor=THEME_GRID, labelcolor=THEME_TEXT)

    elif chart_type == "income":
        # 4. Monthly Income Distribution
        incomes = df["monthly_income"].dropna() / 1000.0  # In Thousands
        set_plot_styling(ax, title="Applicant Monthly Income Distribution (₹ Thousands)", xlabel="Monthly Income (₹ '000)", ylabel="Count")
        
        bins = min(max(5, len(df)), 15)
        ax.hist(incomes, bins=bins, color=THEME_AMBER, edgecolor=THEME_BG, alpha=0.85, rwidth=0.88)
        
        median_inc = float(incomes.median())
        ax.axvline(median_inc, color=THEME_BLUE, linestyle="--", linewidth=2, label=f"Median: ₹{median_inc:.1f}k")
        ax.legend(facecolor=THEME_PANEL, edgecolor=THEME_GRID, labelcolor=THEME_TEXT)

    elif chart_type == "trend":
        # 5. Prediction Activity Trend
        set_plot_styling(ax, title="Prediction Activity Timeline & Cumulative Volume", xlabel="Record Index (Chronological)", ylabel="Cumulative Applications")
        
        df_sorted = df.sort_values(by="prediction_date").reset_index(drop=True)
        x_indices = list(range(1, len(df_sorted) + 1))
        
        # Cumulative approved and rejected
        is_approved = df_sorted["prediction_result"].apply(
            lambda x: 1 if "approve" in str(x).lower() and "not" not in str(x).lower() else 0
        )
        cum_approved = np.cumsum(is_approved)
        cum_total = np.array(x_indices)
        cum_rejected = cum_total - cum_approved

        ax.plot(x_indices, cum_total, marker="o", color=THEME_BLUE, linewidth=2.2, label="Total Predictions")
        ax.plot(x_indices, cum_approved, marker="s", color=THEME_GREEN, linewidth=2.0, label="Cumulative Approved")
        ax.plot(x_indices, cum_rejected, marker="^", color=THEME_RED, linewidth=2.0, label="Cumulative Rejected")
        
        ax.legend(facecolor=THEME_PANEL, edgecolor=THEME_GRID, labelcolor=THEME_TEXT)

    fig.tight_layout()
    return fig
