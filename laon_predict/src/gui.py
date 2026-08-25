"""
Modern Multi-User GUI Desktop Application - Tkinter & TTK
Features:
- Welcome Screen
- User Registration & Validation
- User Login & Session Handling
- Personal User Dashboard with KPI Cards
- 15-Field Categorized Loan Prediction Form with Auto-EMI and Demo Presets
- Professional Explainable Prediction Result View
- My Prediction History with Treeview, Live Search, Filter & CSV Export
- Personal User Analytics with Embedded Dark Matplotlib Visuals
- ML Model Information & Live Background Retraining
- Educational About Project Screen
- Strict per-user data isolation
"""

import os
import sys
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from typing import Optional, Dict, Any, List
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from config import APP_TITLE, APP_SUBTITLE, APP_VERSION, MIN_PASSWORD_LENGTH
from src.database import get_user_statistics, get_user_predictions
from src.authentication import SessionManager, authenticate_user, logout_user
from src.user_registration import register_user
from src.prediction import predict_loan_approval, PredictionEngine
from src.data_generator import calculate_emi
from src.analytics import generate_user_chart
from src.reports import export_user_history_to_csv
from src.model_training import train_and_evaluate_models

# Color Palette (Modern Dark Financial Theme)
BG_DARK = "#0B0F19"         # Slate 950
PANEL_BG = "#1E293B"        # Slate 800
CARD_BG = "#162032"         # Slate 850
SIDEBAR_BG = "#0F172A"      # Slate 900
INPUT_BG = "#0B1120"        # Deep Slate
BORDER_COLOR = "#334155"    # Slate 700
TEXT_MAIN = "#F8FAFC"       # Slate 50
TEXT_MUTED = "#94A3B8"      # Slate 400
TEXT_DIM = "#64748B"        # Slate 500

ACCENT_BLUE = "#3B82F6"     # Blue 500
ACCENT_HOVER = "#2563EB"    # Blue 600
ACCENT_GREEN = "#10B981"    # Emerald 500
ACCENT_RED = "#EF4444"      # Rose 500
ACCENT_AMBER = "#F59E0B"    # Amber 500
ACCENT_PURPLE = "#8B5CF6"   # Purple 500


class LoanAppGUI(tk.Tk):
    """Main Application Controller managing screens, navigation, and state."""

    def __init__(self):
        super().__init__()
        self.title(f"{APP_TITLE} v{APP_VERSION}")
        self.geometry("1220 rival" if False else "1220x780")
        self.minsize(1080, 680)
        self.configure(bg=BG_DARK)

        # Center window on screen
        self.update_idletasks()
        width = 1220
        height = 780
        x = (self.winfo_screenwidth() // 2) - (width // 2)
        y = (self.winfo_screenheight() // 2) - (height // 2)
        self.geometry(f"{width}x{height}+{max(0, x)}+{max(0, y)}")

        self.setup_ttk_styles()

        # State storage
        self.active_frame: Optional[tk.Frame] = None
        self.active_sidebar_btn: Optional[tk.Button] = None
        self.cached_prediction_result: Optional[Dict[str, Any]] = None
        self.analytics_current_type = "status"

        # Show initial screen (Welcome)
        self.show_welcome_screen()

    def setup_ttk_styles(self):
        """Configure sleek dark ttk styles for Treeviews and Comboboxes."""
        style = ttk.Style(self)
        style.theme_use("clam")

        # Treeview styling
        style.configure(
            "Custom.Treeview",
            background=CARD_BG,
            foreground=TEXT_MAIN,
            fieldbackground=CARD_BG,
            bordercolor=BORDER_COLOR,
            rowheight=32,
            font=("Segoe UI", 10)
        )
        style.map(
            "Custom.Treeview",
            background=[("selected", ACCENT_BLUE)],
            foreground=[("selected", "#FFFFFF")]
        )
        style.configure(
            "Custom.Treeview.Heading",
            background=PANEL_BG,
            foreground=TEXT_MAIN,
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padding=6
        )

        # Combobox styling
        style.configure(
            "Custom.TCombobox",
            background=INPUT_BG,
            fieldbackground=INPUT_BG,
            foreground=TEXT_MAIN,
            arrowcolor=TEXT_MAIN,
            bordercolor=BORDER_COLOR,
            padding=5
        )
        style.map(
            "Custom.TCombobox",
            fieldbackground=[("readonly", INPUT_BG)],
            selectbackground=[("readonly", ACCENT_BLUE)],
            selectforeground=[("readonly", "#FFFFFF")]
        )

    def clear_screen(self):
        """Clear current main frame content."""
        if self.active_frame is not None:
            self.active_frame.destroy()
            self.active_frame = None

    # =========================================================================
    # 1. WELCOME SCREEN
    # =========================================================================
    def show_welcome_screen(self):
        """Render the modern Welcome / Landing page."""
        self.clear_screen()

        container = tk.Frame(self, bg=BG_DARK)
        container.pack(fill="both", expand=True)
        self.active_frame = container

        # Centered Welcome Card
        center_wrapper = tk.Frame(container, bg=BG_DARK)
        center_wrapper.place(relx=0.5, rely=0.5, anchor="center")

        card = tk.Frame(center_wrapper, bg=PANEL_BG, bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
        card.pack(padx=20, pady=20, ipadx=40, ipady=35)

        # Badge
        badge = tk.Label(
            card,
            text="✨ SECURE MULTI-USER FINANCIAL INTELLIGENCE",
            bg="#1E3A5F",
            fg="#60A5FA",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=4
        )
        badge.pack(pady=(0, 15))

        # Main Title
        title_lbl = tk.Label(
            card,
            text="AI LOAN APPROVAL\nPREDICTION SYSTEM",
            bg=PANEL_BG,
            fg=TEXT_MAIN,
            font=("Segoe UI", 26, "bold"),
            justify="center"
        )
        title_lbl.pack(pady=(0, 10))

        # Subtitle
        sub_lbl = tk.Label(
            card,
            text="Smart Predictions. Better Financial Decisions.",
            bg=PANEL_BG,
            fg=ACCENT_BLUE,
            font=("Segoe UI", 12, "italic")
        )
        sub_lbl.pack(pady=(0, 25))

        # Feature Highlights Strip
        strip_frame = tk.Frame(card, bg=CARD_BG, highlightbackground=BORDER_COLOR, highlightthickness=1)
        strip_frame.pack(fill="x", padx=10, pady=(0, 30), ipady=10, ipadx=15)

        features = [
            ("🔐", "Multi-User Security", "Isolated personal accounts"),
            ("🤖", "AI Champion ML", "Explainable predictions"),
            ("📊", "Personal Analytics", "Interactive financial insights")
        ]
        for idx, (icon, head, desc) in enumerate(features):
            col = tk.Frame(strip_frame, bg=CARD_BG)
            col.grid(row=0, column=idx, padx=15, pady=5)
            tk.Label(col, text=f"{icon} {head}", bg=CARD_BG, fg=TEXT_MAIN, font=("Segoe UI", 10, "bold")).pack(anchor="w")
            tk.Label(col, text=desc, bg=CARD_BG, fg=TEXT_MUTED, font=("Segoe UI", 8)).pack(anchor="w")

        # Action Buttons
        btn_frame = tk.Frame(card, bg=PANEL_BG)
        btn_frame.pack(fill="x", pady=5)

        login_btn = tk.Button(
            btn_frame,
            text="🔑 Login to Your Account",
            bg=ACCENT_BLUE,
            fg="#FFFFFF",
            activebackground=ACCENT_HOVER,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 12, "bold"),
            bd=0,
            cursor="hand2",
            padx=20,
            pady=10,
            command=self.show_login_screen
        )
        login_btn.pack(fill="x", pady=(0, 10))

        reg_btn = tk.Button(
            btn_frame,
            text="📝 Create New Account",
            bg=CARD_BG,
            fg=TEXT_MAIN,
            activebackground=BORDER_COLOR,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 11, "bold"),
            bd=1,
            relief="solid",
            highlightbackground=ACCENT_BLUE,
            cursor="hand2",
            padx=20,
            pady=8,
            command=self.show_registration_screen
        )
        reg_btn.pack(fill="x", pady=(0, 12))

        exit_btn = tk.Button(
            btn_frame,
            text="Exit Application",
            bg=PANEL_BG,
            fg=TEXT_DIM,
            activebackground=PANEL_BG,
            activeforeground=TEXT_MUTED,
            font=("Segoe UI", 9),
            bd=0,
            cursor="hand2",
            command=self.destroy
        )
        exit_btn.pack()

    # =========================================================================
    # 2. REGISTRATION SCREEN
    # =========================================================================
    def show_registration_screen(self):
        """Render User Registration form."""
        self.clear_screen()

        container = tk.Frame(self, bg=BG_DARK)
        container.pack(fill="both", expand=True)
        self.active_frame = container

        center_wrapper = tk.Frame(container, bg=BG_DARK)
        center_wrapper.place(relx=0.5, rely=0.5, anchor="center")

        card = tk.Frame(center_wrapper, bg=PANEL_BG, bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
        card.pack(padx=20, pady=20, ipadx=30, ipady=25)

        # Header
        tk.Label(card, text="📝 Create New Account", bg=PANEL_BG, fg=TEXT_MAIN, font=("Segoe UI", 20, "bold")).pack(pady=(0, 5))
        tk.Label(card, text="Register to access your personal AI loan prediction suite", bg=PANEL_BG, fg=TEXT_MUTED, font=("Segoe UI", 10)).pack(pady=(0, 20))

        # Form Fields Grid
        form_frame = tk.Frame(card, bg=PANEL_BG)
        form_frame.pack(fill="x", pady=(0, 20))

        entries: Dict[str, tk.Entry] = {}

        fields = [
            ("Full Name *", "full_name", False),
            ("Username *", "username", False),
            ("Email Address *", "email", False),
            ("Phone Number *", "phone", False),
            ("Password *", "password", True),
            ("Confirm Password *", "confirm_password", True)
        ]

        for i, (label_text, key, is_pwd) in enumerate(fields):
            row = i // 2
            col = (i % 2) * 2

            lbl = tk.Label(form_frame, text=label_text, bg=PANEL_BG, fg=TEXT_MAIN, font=("Segoe UI", 10, "bold"))
            lbl.grid(row=row * 2, column=col, sticky="w", padx=12, pady=(6, 2))

            ent = tk.Entry(
                form_frame,
                bg=INPUT_BG,
                fg=TEXT_MAIN,
                insertbackground=TEXT_MAIN,
                font=("Segoe UI", 11),
                bd=1,
                relief="solid",
                highlightbackground=BORDER_COLOR,
                highlightthickness=1,
                width=24,
                show="●" if is_pwd else ""
            )
            ent.grid(row=row * 2 + 1, column=col, sticky="w", padx=12, pady=(0, 8), ipady=5)
            entries[key] = ent

        # Password Hint
        hint_lbl = tk.Label(
            card,
            text=f"ℹ️ Password must be at least {MIN_PASSWORD_LENGTH} characters. Data is encrypted and securely stored in SQLite.",
            bg=PANEL_BG,
            fg=TEXT_DIM,
            font=("Segoe UI", 8)
        )
        hint_lbl.pack(pady=(0, 15))

        # Actions
        btn_box = tk.Frame(card, bg=PANEL_BG)
        btn_box.pack(fill="x", pady=5)

        def handle_register():
            fn = entries["full_name"].get().strip()
            un = entries["username"].get().strip()
            em = entries["email"].get().strip()
            ph = entries["phone"].get().strip()
            pw = entries["password"].get()
            cpw = entries["confirm_password"].get()

            success, msg, user_data = register_user(
                full_name=fn,
                username=un,
                email=em,
                phone=ph,
                password=pw,
                confirm_password=cpw
            )

            if success:
                messagebox.showinfo("Registration Successful", f"Account created successfully for {fn}!\nPlease log in.")
                self.show_login_screen(prefill_user=un)
            else:
                messagebox.showerror("Registration Error", msg)

        def clear_form():
            for ent in entries.values():
                ent.delete(0, tk.END)

        reg_submit_btn = tk.Button(
            btn_box,
            text="✨ Register Account",
            bg=ACCENT_GREEN,
            fg="#FFFFFF",
            activebackground="#059669",
            activeforeground="#FFFFFF",
            font=("Segoe UI", 11, "bold"),
            bd=0,
            cursor="hand2",
            padx=18,
            pady=8,
            command=handle_register
        )
        reg_submit_btn.grid(row=0, column=0, padx=6, pady=4, sticky="ew")

        clear_btn = tk.Button(
            btn_box,
            text="🔄 Clear",
            bg=CARD_BG,
            fg=TEXT_MAIN,
            activebackground=BORDER_COLOR,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 10),
            bd=1,
            relief="solid",
            highlightbackground=BORDER_COLOR,
            cursor="hand2",
            padx=14,
            pady=6,
            command=clear_form
        )
        clear_btn.grid(row=0, column=1, padx=6, pady=4, sticky="ew")

        back_btn = tk.Button(
            btn_box,
            text="⬅️ Back to Login",
            bg=PANEL_BG,
            fg=ACCENT_BLUE,
            activebackground=PANEL_BG,
            activeforeground=ACCENT_HOVER,
            font=("Segoe UI", 10, "bold"),
            bd=0,
            cursor="hand2",
            padx=14,
            pady=6,
            command=self.show_login_screen
        )
        back_btn.grid(row=0, column=2, padx=6, pady=4, sticky="ew")

        btn_box.columnconfigure((0, 1, 2), weight=1)

    # =========================================================================
    # 3. LOGIN SCREEN
    # =========================================================================
    def show_login_screen(self, prefill_user: str = ""):
        """Render User Login page."""
        self.clear_screen()

        container = tk.Frame(self, bg=BG_DARK)
        container.pack(fill="both", expand=True)
        self.active_frame = container

        center_wrapper = tk.Frame(container, bg=BG_DARK)
        center_wrapper.place(relx=0.5, rely=0.5, anchor="center")

        card = tk.Frame(center_wrapper, bg=PANEL_BG, bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
        card.pack(padx=20, pady=20, ipadx=35, ipady=30)

        # Header
        tk.Label(card, text="🔑 Account Login", bg=PANEL_BG, fg=TEXT_MAIN, font=("Segoe UI", 22, "bold")).pack(pady=(0, 4))
        tk.Label(card, text="Enter your credentials to access your dashboard", bg=PANEL_BG, fg=TEXT_MUTED, font=("Segoe UI", 10)).pack(pady=(0, 22))

        # Inputs
        input_frame = tk.Frame(card, bg=PANEL_BG)
        input_frame.pack(fill="x", pady=(0, 15))

        tk.Label(input_frame, text="Username or Email", bg=PANEL_BG, fg=TEXT_MAIN, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 4))
        user_ent = tk.Entry(
            input_frame,
            bg=INPUT_BG,
            fg=TEXT_MAIN,
            insertbackground=TEXT_MAIN,
            font=("Segoe UI", 11),
            bd=1,
            relief="solid",
            highlightbackground=BORDER_COLOR,
            highlightthickness=1,
            width=32
        )
        user_ent.pack(fill="x", pady=(0, 12), ipady=6)
        if prefill_user:
            user_ent.insert(0, prefill_user)

        tk.Label(input_frame, text="Password", bg=PANEL_BG, fg=TEXT_MAIN, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 4))
        pwd_box = tk.Frame(input_frame, bg=PANEL_BG)
        pwd_box.pack(fill="x", pady=(0, 5))

        pwd_ent = tk.Entry(
            pwd_box,
            bg=INPUT_BG,
            fg=TEXT_MAIN,
            insertbackground=TEXT_MAIN,
            font=("Segoe UI", 11),
            bd=1,
            relief="solid",
            highlightbackground=BORDER_COLOR,
            highlightthickness=1,
            show="●",
            width=26
        )
        pwd_ent.pack(side="left", fill="x", expand=True, ipady=6)

        show_pwd_var = tk.BooleanVar(value=False)

        def toggle_password_visibility():
            if show_pwd_var.get():
                pwd_ent.config(show="")
                toggle_btn.config(text="🙈 Hide")
            else:
                pwd_ent.config(show="●")
                toggle_btn.config(text="👁️ Show")

        def on_toggle_click():
            show_pwd_var.set(not show_pwd_var.get())
            toggle_password_visibility()

        toggle_btn = tk.Button(
            pwd_box,
            text="👁️ Show",
            bg=CARD_BG,
            fg=TEXT_MUTED,
            activebackground=BORDER_COLOR,
            activeforeground=TEXT_MAIN,
            font=("Segoe UI", 9),
            bd=1,
            relief="solid",
            highlightbackground=BORDER_COLOR,
            cursor="hand2",
            command=on_toggle_click
        )
        toggle_btn.pack(side="left", padx=(6, 0), ipady=4, ipadx=8)

        def handle_login(event=None):
            ident = user_ent.get().strip()
            pwd = pwd_ent.get()
            success, msg, user_dict = authenticate_user(ident, pwd)
            if success:
                self.show_dashboard_screen()
            else:
                messagebox.showerror("Login Failed", msg)

        # Allow Enter key to trigger login
        user_ent.bind("<Return>", handle_login)
        pwd_ent.bind("<Return>", handle_login)

        # Login Button
        login_submit_btn = tk.Button(
            card,
            text="🚀 Sign In",
            bg=ACCENT_BLUE,
            fg="#FFFFFF",
            activebackground=ACCENT_HOVER,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 11, "bold"),
            bd=0,
            cursor="hand2",
            pady=8,
            command=handle_login
        )
        login_submit_btn.pack(fill="x", pady=(10, 8))

        # Auxiliary buttons
        aux_frame = tk.Frame(card, bg=PANEL_BG)
        aux_frame.pack(fill="x", pady=5)

        new_acc_btn = tk.Button(
            aux_frame,
            text="📝 Create New Account",
            bg=CARD_BG,
            fg=TEXT_MAIN,
            activebackground=BORDER_COLOR,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
            bd=1,
            relief="solid",
            highlightbackground=BORDER_COLOR,
            cursor="hand2",
            pady=5,
            command=self.show_registration_screen
        )
        new_acc_btn.pack(side="left", fill="x", expand=True, padx=(0, 4))

        def clear_login_fields():
            user_ent.delete(0, tk.END)
            pwd_ent.delete(0, tk.END)

        clear_btn = tk.Button(
            aux_frame,
            text="Clear",
            bg=PANEL_BG,
            fg=TEXT_MUTED,
            activebackground=PANEL_BG,
            activeforeground=TEXT_MAIN,
            font=("Segoe UI", 9),
            bd=0,
            cursor="hand2",
            pady=5,
            command=clear_login_fields
        )
        clear_btn.pack(side="left", fill="x", expand=True, padx=(4, 0))

        # Back / Exit link
        back_welcome_btn = tk.Button(
            card,
            text="⬅️ Back to Welcome Screen",
            bg=PANEL_BG,
            fg=TEXT_DIM,
            activebackground=PANEL_BG,
            activeforeground=ACCENT_BLUE,
            font=("Segoe UI", 9),
            bd=0,
            cursor="hand2",
            command=self.show_welcome_screen
        )
        back_welcome_btn.pack(pady=(12, 0))

    # =========================================================================
    # APP MAIN SHELL (Sidebar + Dynamic Content Area)
    # =========================================================================
    def build_authenticated_layout(self, active_tab: str = "dashboard"):
        """Construct the persistent authenticated shell with sidebar and top header."""
        self.clear_screen()
        user = SessionManager.get_user()
        if not user:
            self.show_login_screen()
            return None

        # Main Wrapper
        shell = tk.Frame(self, bg=BG_DARK)
        shell.pack(fill="both", expand=True)
        self.active_frame = shell

        # 1. Left Sidebar
        sidebar = tk.Frame(shell, bg=SIDEBAR_BG, width=240, highlightbackground=BORDER_COLOR, highlightthickness=1)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        # Brand / Logo Header in Sidebar
        brand_frame = tk.Frame(sidebar, bg=SIDEBAR_BG, pady=16, padx=16)
        brand_frame.pack(fill="x")

        tk.Label(brand_frame, text="🏦 AI LOAN SUITE", bg=SIDEBAR_BG, fg=ACCENT_BLUE, font=("Segoe UI", 13, "bold")).pack(anchor="w")
        tk.Label(brand_frame, text="Underwriting Platform", bg=SIDEBAR_BG, fg=TEXT_MUTED, font=("Segoe UI", 8)).pack(anchor="w")

        sep = tk.Frame(sidebar, bg=BORDER_COLOR, height=1)
        sep.pack(fill="x", padx=12, pady=(0, 15))

        # Nav Items
        nav_items = [
            ("dashboard", "🏠  Dashboard", self.show_dashboard_screen),
            ("predict", "📝  Predict Loan", self.show_prediction_form_screen),
            ("history", "📋  My History", self.show_history_screen),
            ("analytics", "📈  User Analytics", self.show_analytics_screen),
            ("model", "🤖  Model Info", self.show_model_info_screen),
            ("about", "ℹ️  About Project", self.show_about_screen)
        ]

        self.sidebar_buttons = {}
        for key, text, cmd in nav_items:
            is_active = (key == active_tab)
            btn = tk.Button(
                sidebar,
                text=text,
                bg=ACCENT_BLUE if is_active else SIDEBAR_BG,
                fg="#FFFFFF" if is_active else TEXT_MAIN,
                activebackground=ACCENT_HOVER if is_active else CARD_BG,
                activeforeground="#FFFFFF",
                font=("Segoe UI", 10, "bold" if is_active else "normal"),
                bd=0,
                cursor="hand2",
                anchor="w",
                padx=16,
                pady=10,
                command=cmd
            )
            btn.pack(fill="x", padx=8, pady=3)
            self.sidebar_buttons[key] = btn

        # Bottom Sidebar User Card & Logout
        bottom_box = tk.Frame(sidebar, bg=CARD_BG, bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
        bottom_box.pack(side="bottom", fill="x", padx=10, pady=12, ipadx=8, ipady=8)

        tk.Label(bottom_box, text=f"👤 {user['full_name'][:18]}", bg=CARD_BG, fg=TEXT_MAIN, font=("Segoe UI", 9, "bold")).pack(anchor="w")
        tk.Label(bottom_box, text=f"@{user['username']}", bg=CARD_BG, fg=TEXT_DIM, font=("Segoe UI", 8)).pack(anchor="w")

        def handle_logout():
            if messagebox.askyesno("Confirm Logout", "Are you sure you want to log out of your session?"):
                logout_user()
                self.show_welcome_screen()

        logout_btn = tk.Button(
            bottom_box,
            text="🚪 Log Out",
            bg="#3F1D24",
            fg=ACCENT_RED,
            activebackground=ACCENT_RED,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
            bd=0,
            cursor="hand2",
            pady=4,
            command=handle_logout
        )
        logout_btn.pack(fill="x", pady=(8, 0))

        # 2. Right Content Area
        content_area = tk.Frame(shell, bg=BG_DARK)
        content_area.pack(side="right", fill="both", expand=True)

        return content_area

    # =========================================================================
    # 4. PERSONAL USER DASHBOARD
    # =========================================================================
    def show_dashboard_screen(self):
        """Render Personal User Dashboard."""
        content = self.build_authenticated_layout(active_tab="dashboard")
        if not content:
            return

        user = SessionManager.get_user()
        stats = get_user_statistics(user_id=user["user_id"])

        # Scrollable container
        canvas = tk.Canvas(content, bg=BG_DARK, highlightthickness=0)
        scrollbar = ttk.Scrollbar(content, orient="vertical", command=canvas.yview)
        scroll_frame = tk.Frame(canvas, bg=BG_DARK)

        scroll_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas_window = canvas.create_window((0, 0), window=scroll_frame, anchor="nw")

        def on_canvas_configure(e):
            canvas.itemconfig(canvas_window, width=e.width)

        canvas.bind("<Configure>", on_canvas_configure)
        canvas.configure(xscrollcommand=scrollbar.set, yscrollcommand=scrollbar.yview)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Dashboard Header
        head_frame = tk.Frame(scroll_frame, bg=BG_DARK, padx=25, pady=20)
        head_frame.pack(fill="x")

        tk.Label(
            head_frame,
            text=f"Welcome, {user['full_name']} 👋",
            bg=BG_DARK,
            fg=TEXT_MAIN,
            font=("Segoe UI", 22, "bold")
        ).pack(anchor="w")

        tk.Label(
            head_frame,
            text=f"Personalized AI Loan Prediction Portfolio | User ID: {user['user_id'][:8]}...",
            bg=BG_DARK,
            fg=TEXT_MUTED,
            font=("Segoe UI", 10)
        ).pack(anchor="w", pady=(2, 0))

        # 4 Live Metric KPI Cards
        cards_frame = tk.Frame(scroll_frame, bg=BG_DARK, padx=25)
        cards_frame.pack(fill="x", pady=(0, 20))

        latest_res = stats.get("latest_result", "N/A")
        latest_badge = "🟢 Approved" if "approve" in latest_res.lower() and "not" not in latest_res.lower() else ("🔴 Rejected" if "not" in latest_res.lower() or "reject" in latest_res.lower() else "N/A")

        kpis = [
            ("TOTAL PREDICTIONS", str(stats["total_predictions"]), "All time evaluated", ACCENT_BLUE, "📊"),
            ("APPROVED LOANS", str(stats["approved_predictions"]), f"{stats['approval_rate']}% Approval Rate", ACCENT_GREEN, "✅"),
            ("REJECTED LOANS", str(stats["rejected_predictions"]), "Risk flags triggered", ACCENT_RED, "⚠️"),
            ("LATEST PREDICTION", latest_badge, stats.get("latest_date", "N/A"), ACCENT_AMBER, "⏱️")
        ]

        for i, (title, val, subtitle, accent_col, icon) in enumerate(kpis):
            card = tk.Frame(cards_frame, bg=PANEL_BG, bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
            card.grid(row=0, column=i, padx=8, pady=5, sticky="nsew")
            cards_frame.columnconfigure(i, weight=1)

            # Top icon + title
            top_box = tk.Frame(card, bg=PANEL_BG)
            top_box.pack(fill="x", padx=14, pady=(12, 4))
            tk.Label(top_box, text=icon, bg=PANEL_BG, font=("Segoe UI", 12)).pack(side="left")
            tk.Label(top_box, text=title, bg=PANEL_BG, fg=TEXT_MUTED, font=("Segoe UI", 8, "bold")).pack(side="left", padx=6)

            # Main Value
            tk.Label(card, text=val, bg=PANEL_BG, fg=accent_col, font=("Segoe UI", 18, "bold")).pack(anchor="w", padx=14, pady=(2, 2))

            # Subtitle
            tk.Label(card, text=subtitle, bg=PANEL_BG, fg=TEXT_DIM, font=("Segoe UI", 8)).pack(anchor="w", padx=14, pady=(0, 12))

        # Quick Actions Strip
        action_section = tk.Frame(scroll_frame, bg=BG_DARK, padx=25)
        action_section.pack(fill="x", pady=(0, 20))

        tk.Label(action_section, text="🚀 Quick Actions", bg=BG_DARK, fg=TEXT_MAIN, font=("Segoe UI", 13, "bold")).pack(anchor="w", pady=(0, 10))

        actions_grid = tk.Frame(action_section, bg=BG_DARK)
        actions_grid.pack(fill="x")

        quick_actions = [
            ("📝 Predict New Loan", "Run 15-field ML assessment for an applicant", self.show_prediction_form_screen, ACCENT_BLUE),
            ("📋 View Prediction History", "Search, filter & export your personal past records", self.show_history_screen, ACCENT_PURPLE),
            ("📈 Interactive Analytics", "Inspect personal credit score & approval distributions", self.show_analytics_screen, ACCENT_GREEN)
        ]

        for i, (act_title, act_desc, act_cmd, border_c) in enumerate(quick_actions):
            act_card = tk.Frame(actions_grid, bg=PANEL_BG, bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
            act_card.grid(row=0, column=i, padx=8, pady=5, sticky="nsew")
            actions_grid.columnconfigure(i, weight=1)

            tk.Label(act_card, text=act_title, bg=PANEL_BG, fg=TEXT_MAIN, font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=15, pady=(12, 4))
            tk.Label(act_card, text=act_desc, bg=PANEL_BG, fg=TEXT_MUTED, font=("Segoe UI", 9)).pack(anchor="w", padx=15, pady=(0, 12))

            act_btn = tk.Button(
                act_card,
                text="Open →",
                bg=CARD_BG,
                fg=TEXT_MAIN,
                activebackground=border_c,
                activeforeground="#FFFFFF",
                font=("Segoe UI", 9, "bold"),
                bd=0,
                cursor="hand2",
                pady=6,
                command=act_cmd
            )
            act_btn.pack(fill="x", padx=15, pady=(0, 12))

        # Recent Activity Table in Dashboard
        recent_section = tk.Frame(scroll_frame, bg=BG_DARK, padx=25)
        recent_section.pack(fill="x", pady=(0, 25))

        rec_header = tk.Frame(recent_section, bg=BG_DARK)
        rec_header.pack(fill="x", pady=(0, 8))
        tk.Label(rec_header, text="🕒 Recent Personal Predictions", bg=BG_DARK, fg=TEXT_MAIN, font=("Segoe UI", 13, "bold")).pack(side="left")
        
        view_all_btn = tk.Button(
            rec_header,
            text="View Full History →",
            bg=BG_DARK,
            fg=ACCENT_BLUE,
            font=("Segoe UI", 9, "bold"),
            bd=0,
            cursor="hand2",
            command=self.show_history_screen
        )
        view_all_btn.pack(side="right")

        table_card = tk.Frame(recent_section, bg=CARD_BG, bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
        table_card.pack(fill="x")

        # Load recent 5 records for logged-in user
        recent_preds = get_user_predictions(user_id=user["user_id"])[:5]

        if not recent_preds:
            no_pred_lbl = tk.Label(
                table_card,
                text="No loan predictions recorded yet. Click 'Predict Loan' to evaluate your first application!",
                bg=CARD_BG,
                fg=TEXT_MUTED,
                font=("Segoe UI", 10, "italic"),
                pady=30
            )
            no_pred_lbl.pack()
        else:
            cols = ("ID", "Applicant", "Loan Requested", "Credit Score", "Result", "Probability", "Date")
            tv = ttk.Treeview(table_card, columns=cols, show="headings", height=min(5, len(recent_preds)), style="Custom.Treeview")
            
            tv.heading("ID", text="Prediction ID")
            tv.heading("Applicant", text="Applicant Name")
            tv.heading("Loan Requested", text="Loan Requested")
            tv.heading("Credit Score", text="Credit Score")
            tv.heading("Result", text="Decision")
            tv.heading("Probability", text="Approval %")
            tv.heading("Date", text="Timestamp")

            tv.column("ID", width=110, anchor="center")
            tv.column("Applicant", width=160, anchor="w")
            tv.column("Loan Requested", width=140, anchor="e")
            tv.column("Credit Score", width=100, anchor="center")
            tv.column("Result", width=120, anchor="center")
            tv.column("Probability", width=100, anchor="center")
            tv.column("Date", width=150, anchor="center")

            for r in recent_preds:
                res_str = r["prediction_result"]
                prob_str = f"{r['approval_probability']:.1f}%"
                loan_str = f"₹{r['loan_amount_requested']:,.0f}"
                tv.insert("", "end", values=(
                    r["prediction_id"],
                    r["applicant_name"],
                    loan_str,
                    r["credit_score"],
                    res_str,
                    prob_str,
                    r["prediction_date"]
                ))
            tv.pack(fill="x", padx=10, pady=10)

    # =========================================================================
    # 5. 15-FIELD LOAN PREDICTION FORM
    # =========================================================================
    def show_prediction_form_screen(self):
        """Render 15-field loan prediction underwriting form."""
        content = self.build_authenticated_layout(active_tab="predict")
        if not content:
            return

        canvas = tk.Canvas(content, bg=BG_DARK, highlightthickness=0)
        scrollbar = ttk.Scrollbar(content, orient="vertical", command=canvas.yview)
        scroll_frame = tk.Frame(canvas, bg=BG_DARK)

        scroll_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas_window = canvas.create_window((0, 0), window=scroll_frame, anchor="nw")

        def on_canvas_configure(e):
            canvas.itemconfig(canvas_window, width=e.width)

        canvas.bind("<Configure>", on_canvas_configure)
        canvas.configure(xscrollcommand=scrollbar.set, yscrollcommand=scrollbar.yview)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Header
        head_frame = tk.Frame(scroll_frame, bg=BG_DARK, padx=25, pady=16)
        head_frame.pack(fill="x")

        tk.Label(head_frame, text="📝 Loan Underwriting Assessment", bg=BG_DARK, fg=TEXT_MAIN, font=("Segoe UI", 20, "bold")).pack(anchor="w")
        tk.Label(head_frame, text="Provide 15 demographic, credit, and financial parameters for instant AI prediction", bg=BG_DARK, fg=TEXT_MUTED, font=("Segoe UI", 10)).pack(anchor="w", pady=(2, 0))

        # Quick Preset Toolbar
        preset_frame = tk.Frame(scroll_frame, bg=PANEL_BG, bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
        preset_frame.pack(fill="x", padx=25, pady=(0, 15), ipadx=10, ipady=8)

        tk.Label(preset_frame, text="⚡ Quick Demo Presets:", bg=PANEL_BG, fg=TEXT_MAIN, font=("Segoe UI", 9, "bold")).pack(side="left", padx=12)

        fields_dict: Dict[str, Any] = {}

        def apply_preset(preset_type: str):
            if preset_type == "low_risk":
                preset_data = {
                    "applicant_name": "Rohan Sharma",
                    "age": "34",
                    "gender": "Male",
                    "marital_status": "Yes",
                    "number_of_dependents": "1",
                    "education": "Graduate",
                    "employment_status": "Salaried",
                    "employment_experience": "7",
                    "monthly_income": "125000",
                    "existing_loan_amount": "50000",
                    "credit_score": "790",
                    "loan_amount_requested": "800000",
                    "loan_term": "60",
                    "monthly_emi": "16400",
                    "property_area": "Urban"
                }
            elif preset_type == "moderate_risk":
                preset_data = {
                    "applicant_name": "Ananya Patel",
                    "age": "28",
                    "gender": "Female",
                    "marital_status": "No",
                    "number_of_dependents": "0",
                    "education": "Graduate",
                    "employment_status": "Self-Employed",
                    "employment_experience": "3",
                    "monthly_income": "55000",
                    "existing_loan_amount": "120000",
                    "credit_score": "675",
                    "loan_amount_requested": "500000",
                    "loan_term": "48",
                    "monthly_emi": "13100",
                    "property_area": "Semiurban"
                }
            else:  # high_risk
                preset_data = {
                    "applicant_name": "Vikas Singh",
                    "age": "24",
                    "gender": "Male",
                    "marital_status": "No",
                    "number_of_dependents": "2",
                    "education": "Not Graduate",
                    "employment_status": "Unemployed",
                    "employment_experience": "0",
                    "monthly_income": "15000",
                    "existing_loan_amount": "250000",
                    "credit_score": "520",
                    "loan_amount_requested": "900000",
                    "loan_term": "36",
                    "monthly_emi": "32000",
                    "property_area": "Rural"
                }

            for k, val in preset_data.items():
                if k in fields_dict:
                    widget = fields_dict[k]
                    if isinstance(widget, ttk.Combobox):
                        widget.set(val)
                    elif isinstance(widget, tk.Entry):
                        widget.delete(0, tk.END)
                        widget.insert(0, str(val))

        p1_btn = tk.Button(preset_frame, text="🟢 Low-Risk Profile", bg="#064E3B", fg="#6EE7B7", font=("Segoe UI", 8, "bold"), bd=0, cursor="hand2", padx=8, pady=3, command=lambda: apply_preset("low_risk"))
        p1_btn.pack(side="left", padx=4)

        p2_btn = tk.Button(preset_frame, text="🟡 Moderate-Risk Profile", bg="#78350F", fg="#FDE68A", font=("Segoe UI", 8, "bold"), bd=0, cursor="hand2", padx=8, pady=3, command=lambda: apply_preset("moderate_risk"))
        p2_btn.pack(side="left", padx=4)

        p3_btn = tk.Button(preset_frame, text="🔴 High-Risk Profile", bg="#7F1D1D", fg="#FCA5A5", font=("Segoe UI", 8, "bold"), bd=0, cursor="hand2", padx=8, pady=3, command=lambda: apply_preset("high_risk"))
        p3_btn.pack(side="left", padx=4)

        # 3 Structured Field Sections (Demographics, Financials, Loan Terms)
        form_wrapper = tk.Frame(scroll_frame, bg=BG_DARK, padx=25)
        form_wrapper.pack(fill="x")

        # --- Section 1: Demographics ---
        sec1 = tk.LabelFrame(form_wrapper, text=" 👤 1. Applicant Demographics ", bg=PANEL_BG, fg=ACCENT_BLUE, font=("Segoe UI", 11, "bold"), bd=1, relief="solid", highlightbackground=BORDER_COLOR)
        sec1.pack(fill="x", pady=(0, 15), ipadx=10, ipady=10)

        demo_fields = [
            ("Applicant Name *", "applicant_name", "entry", "e.g. John Doe"),
            ("Age (Years) *", "age", "entry", "e.g. 35"),
            ("Gender *", "gender", "combo", ["Male", "Female"]),
            ("Marital Status *", "marital_status", "combo", ["No", "Yes"]),
            ("Dependents *", "number_of_dependents", "combo", ["0", "1", "2", "3+"]),
            ("Education Level *", "education", "combo", ["Graduate", "Not Graduate"]),
            ("Property Area *", "property_area", "combo", ["Urban", "Semiurban", "Rural"])
        ]

        for i, (label_t, key, f_type, extra) in enumerate(demo_fields):
            r = i // 4
            c = (i % 4)
            col_box = tk.Frame(sec1, bg=PANEL_BG)
            col_box.grid(row=r, column=c, padx=10, pady=6, sticky="ew")
            sec1.columnconfigure(c, weight=1)

            tk.Label(col_box, text=label_t, bg=PANEL_BG, fg=TEXT_MAIN, font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 3))
            if f_type == "entry":
                ent = tk.Entry(col_box, bg=INPUT_BG, fg=TEXT_MAIN, insertbackground=TEXT_MAIN, font=("Segoe UI", 10), bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
                ent.pack(fill="x", ipady=4)
                fields_dict[key] = ent
            else:
                cb = ttk.Combobox(col_box, values=extra, state="readonly", style="Custom.TCombobox", font=("Segoe UI", 10))
                cb.pack(fill="x", ipady=2)
                cb.set(extra[0])
                fields_dict[key] = cb

        # --- Section 2: Financial & Employment Profile ---
        sec2 = tk.LabelFrame(form_wrapper, text=" 💼 2. Financial Profile & Credit Score ", bg=PANEL_BG, fg=ACCENT_GREEN, font=("Segoe UI", 11, "bold"), bd=1, relief="solid", highlightbackground=BORDER_COLOR)
        sec2.pack(fill="x", pady=(0, 15), ipadx=10, ipady=10)

        fin_fields = [
            ("Employment Status *", "employment_status", "combo", ["Salaried", "Self-Employed", "Business", "Unemployed"]),
            ("Experience (Years) *", "employment_experience", "entry", "e.g. 5.0"),
            ("Monthly Income (₹) *", "monthly_income", "entry", "e.g. 65000"),
            ("Existing Loan Amount (₹) *", "existing_loan_amount", "entry", "e.g. 0"),
            ("Credit Score (300-850) *", "credit_score", "entry", "e.g. 740")
        ]

        for i, (label_t, key, f_type, extra) in enumerate(fin_fields):
            r = i // 3
            c = (i % 3)
            col_box = tk.Frame(sec2, bg=PANEL_BG)
            col_box.grid(row=r, column=c, padx=10, pady=6, sticky="ew")
            sec2.columnconfigure(c, weight=1)

            tk.Label(col_box, text=label_t, bg=PANEL_BG, fg=TEXT_MAIN, font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 3))
            if f_type == "entry":
                ent = tk.Entry(col_box, bg=INPUT_BG, fg=TEXT_MAIN, insertbackground=TEXT_MAIN, font=("Segoe UI", 10), bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
                ent.pack(fill="x", ipady=4)
                fields_dict[key] = ent
            else:
                cb = ttk.Combobox(col_box, values=extra, state="readonly", style="Custom.TCombobox", font=("Segoe UI", 10))
                cb.pack(fill="x", ipady=2)
                cb.set(extra[0])
                fields_dict[key] = cb

        # --- Section 3: Requested Loan Terms & Auto EMI ---
        sec3 = tk.LabelFrame(form_wrapper, text=" 💰 3. Requested Loan Terms & Monthly EMI ", bg=PANEL_BG, fg=ACCENT_AMBER, font=("Segoe UI", 11, "bold"), bd=1, relief="solid", highlightbackground=BORDER_COLOR)
        sec3.pack(fill="x", pady=(0, 15), ipadx=10, ipady=10)

        terms_box = tk.Frame(sec3, bg=PANEL_BG)
        terms_box.pack(fill="x")

        # Loan Amount
        c1 = tk.Frame(terms_box, bg=PANEL_BG)
        c1.grid(row=0, column=0, padx=10, pady=6, sticky="ew")
        terms_box.columnconfigure(0, weight=1)
        tk.Label(c1, text="Loan Amount Requested (₹) *", bg=PANEL_BG, fg=TEXT_MAIN, font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 3))
        loan_amt_ent = tk.Entry(c1, bg=INPUT_BG, fg=TEXT_MAIN, insertbackground=TEXT_MAIN, font=("Segoe UI", 10), bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
        loan_amt_ent.pack(fill="x", ipady=4)
        fields_dict["loan_amount_requested"] = loan_amt_ent

        # Loan Term
        c2 = tk.Frame(terms_box, bg=PANEL_BG)
        c2.grid(row=0, column=1, padx=10, pady=6, sticky="ew")
        terms_box.columnconfigure(1, weight=1)
        tk.Label(c2, text="Loan Term (Months) *", bg=PANEL_BG, fg=TEXT_MAIN, font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 3))
        term_cb = ttk.Combobox(c2, values=["12", "24", "36", "60", "84", "120", "180", "240", "360"], state="readonly", style="Custom.TCombobox", font=("Segoe UI", 10))
        term_cb.pack(fill="x", ipady=2)
        term_cb.set("60")
        fields_dict["loan_term"] = term_cb

        # Monthly EMI with Auto Calculate
        c3 = tk.Frame(terms_box, bg=PANEL_BG)
        c3.grid(row=0, column=2, padx=10, pady=6, sticky="ew")
        terms_box.columnconfigure(2, weight=1)
        tk.Label(c3, text="Monthly EMI (₹) *", bg=PANEL_BG, fg=TEXT_MAIN, font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 3))
        
        emi_input_box = tk.Frame(c3, bg=PANEL_BG)
        emi_input_box.pack(fill="x")

        emi_ent = tk.Entry(emi_input_box, bg=INPUT_BG, fg=TEXT_MAIN, insertbackground=TEXT_MAIN, font=("Segoe UI", 10), bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
        emi_ent.pack(side="left", fill="x", expand=True, ipady=4)
        fields_dict["monthly_emi"] = emi_ent

        def auto_calc_emi_action():
            try:
                amt = float(loan_amt_ent.get().strip())
                term = int(term_cb.get().strip())
                cs_str = fields_dict["credit_score"].get().strip()
                cs = int(cs_str) if cs_str.isdigit() else 700
                rate = 8.5 if cs >= 750 else (10.5 if cs >= 680 else (13.0 if cs >= 600 else 16.5))
                computed = calculate_emi(amt, rate, term)
                emi_ent.delete(0, tk.END)
                emi_ent.insert(0, str(round(computed)))
            except Exception:
                messagebox.showwarning("Calculation Notice", "Please enter valid Requested Loan Amount and Credit Score to compute EMI.")

        calc_emi_btn = tk.Button(
            emi_input_box,
            text="✨ Auto EMI",
            bg="#1E3A5F",
            fg="#60A5FA",
            font=("Segoe UI", 8, "bold"),
            bd=0,
            cursor="hand2",
            padx=8,
            pady=4,
            command=auto_calc_emi_action
        )
        calc_emi_btn.pack(side="left", padx=(4, 0))

        # Bottom Action Buttons
        btn_bar = tk.Frame(scroll_frame, bg=BG_DARK, padx=25, pady=10)
        btn_bar.pack(fill="x", pady=(0, 30))

        def handle_prediction_submission():
            user = SessionManager.get_user()
            if not user:
                self.show_login_screen()
                return

            # Validate input fields
            collected_inputs = {}
            for k, widget in fields_dict.items():
                val = widget.get().strip() if hasattr(widget, "get") else ""
                if not val:
                    messagebox.showerror("Validation Error", f"Please fill out all required fields: '{k.replace('_', ' ').title()}' is missing.")
                    return
                collected_inputs[k] = val

            try:
                # Numeric type validations
                app_name = str(collected_inputs["applicant_name"])
                age = int(float(collected_inputs["age"]))
                exp = float(collected_inputs["employment_experience"])
                income = float(collected_inputs["monthly_income"])
                existing_loan = float(collected_inputs["existing_loan_amount"])
                credit_score = int(float(collected_inputs["credit_score"]))
                loan_req = float(collected_inputs["loan_amount_requested"])
                loan_term = int(collected_inputs["loan_term"])
                emi = float(collected_inputs["monthly_emi"])

                if age < 18 or age > 90:
                    messagebox.showerror("Validation Error", "Applicant Age must be between 18 and 90 years.")
                    return
                if credit_score < 300 or credit_score > 850:
                    messagebox.showerror("Validation Error", "Credit Score must be within the standard range of 300 to 850.")
                    return
                if income <= 0:
                    messagebox.showerror("Validation Error", "Monthly Income must be greater than 0.")
                    return
                if loan_req <= 0:
                    messagebox.showerror("Validation Error", "Requested Loan Amount must be greater than 0.")
                    return
                if emi <= 0:
                    messagebox.showerror("Validation Error", "Monthly EMI must be greater than 0. You can click 'Auto EMI' to calculate.")
                    return

                # Build full clean dictionary
                payload = {
                    "applicant_name": app_name,
                    "age": age,
                    "gender": collected_inputs["gender"],
                    "marital_status": collected_inputs["marital_status"],
                    "number_of_dependents": collected_inputs["number_of_dependents"],
                    "education": collected_inputs["education"],
                    "employment_status": collected_inputs["employment_status"],
                    "employment_experience": exp,
                    "monthly_income": income,
                    "existing_loan_amount": existing_loan,
                    "credit_score": credit_score,
                    "loan_amount_requested": loan_req,
                    "loan_term": loan_term,
                    "monthly_emi": emi,
                    "property_area": collected_inputs["property_area"]
                }

                # Run Prediction and save to SQLite under current user_id
                result_bundle = predict_loan_approval(
                    input_data=payload,
                    user_id=user["user_id"],
                    save_to_db=True
                )

                self.cached_prediction_result = {
                    "input_data": payload,
                    "result_bundle": result_bundle
                }
                self.show_prediction_result_screen()

            except ValueError as ve:
                messagebox.showerror("Input Error", f"Please check your numbers. Invalid numeric value entered: {ve}")
            except Exception as ex:
                messagebox.showerror("Prediction Error", f"An unexpected error occurred during evaluation: {ex}")

        def clear_prediction_form():
            for k, widget in fields_dict.items():
                if isinstance(widget, ttk.Combobox):
                    vals = widget.cget("values")
                    if vals:
                        widget.set(vals[0])
                elif isinstance(widget, tk.Entry):
                    widget.delete(0, tk.END)

        predict_btn = tk.Button(
            btn_bar,
            text="🚀 Predict Loan Approval",
            bg=ACCENT_BLUE,
            fg="#FFFFFF",
            activebackground=ACCENT_HOVER,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 12, "bold"),
            bd=0,
            cursor="hand2",
            padx=25,
            pady=10,
            command=handle_prediction_submission
        )
        predict_btn.pack(side="left", padx=(0, 10))

        clr_form_btn = tk.Button(
            btn_bar,
            text="🔄 Clear Form",
            bg=CARD_BG,
            fg=TEXT_MAIN,
            activebackground=BORDER_COLOR,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
            bd=1,
            relief="solid",
            highlightbackground=BORDER_COLOR,
            cursor="hand2",
            padx=16,
            pady=10,
            command=clear_prediction_form
        )
        clr_form_btn.pack(side="left", padx=(0, 10))

        back_dash_btn = tk.Button(
            btn_bar,
            text="⬅️ Back to Dashboard",
            bg=PANEL_BG,
            fg=TEXT_MUTED,
            activebackground=PANEL_BG,
            activeforeground=TEXT_MAIN,
            font=("Segoe UI", 10),
            bd=0,
            cursor="hand2",
            padx=14,
            pady=10,
            command=self.show_dashboard_screen
        )
        back_dash_btn.pack(side="left")

        # Apply low risk preset by default so form is pleasantly pre-populated
        apply_preset("low_risk")

    # =========================================================================
    # 6. LOAN PREDICTION RESULT SCREEN
    # =========================================================================
    def show_prediction_result_screen(self):
        """Render detailed explainable result banner and breakdown."""
        if not self.cached_prediction_result:
            self.show_prediction_form_screen()
            return

        content = self.build_authenticated_layout(active_tab="predict")
        if not content:
            return

        bundle = self.cached_prediction_result["result_bundle"]
        input_data = self.cached_prediction_result["input_data"]
        is_approved = (bundle["prediction_result"] == "Approved")
        factors = bundle["factors"]

        canvas = tk.Canvas(content, bg=BG_DARK, highlightthickness=0)
        scrollbar = ttk.Scrollbar(content, orient="vertical", command=canvas.yview)
        scroll_frame = tk.Frame(canvas, bg=BG_DARK)

        scroll_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas_window = canvas.create_window((0, 0), window=scroll_frame, anchor="nw")

        def on_canvas_configure(e):
            canvas.itemconfig(canvas_window, width=e.width)

        canvas.bind("<Configure>", on_canvas_configure)
        canvas.configure(xscrollcommand=scrollbar.set, yscrollcommand=scrollbar.yview)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Result Container
        result_box = tk.Frame(scroll_frame, bg=BG_DARK, padx=25, pady=20)
        result_box.pack(fill="x")

        # Hero Banner
        banner_bg = "#064E3B" if is_approved else "#7F1D1D"
        banner_fg = "#6EE7B7" if is_approved else "#FCA5A5"
        headline = "✅ LOAN APPROVED" if is_approved else "⚠️ LOAN NOT APPROVED"
        subheadline = (
            f"High Approval Confidence ({bundle['approval_probability']}%) — Application satisfies standard underwriting criteria."
            if is_approved else
            f"Underwriting Risk Triggered (Rejection Confidence: {bundle['rejection_probability']}%) — Key risk indicators identified."
        )

        hero = tk.Frame(result_box, bg=banner_bg, bd=1, relief="solid", highlightbackground=banner_fg, highlightthickness=1)
        hero.pack(fill="x", pady=(0, 20), ipadx=20, ipady=18)

        tk.Label(hero, text=headline, bg=banner_bg, fg="#FFFFFF", font=("Segoe UI", 24, "bold")).pack(anchor="w")
        tk.Label(hero, text=subheadline, bg=banner_bg, fg=banner_fg, font=("Segoe UI", 11)).pack(anchor="w", pady=(4, 0))
        
        pred_id_txt = f"Reference ID: {bundle.get('prediction_id', 'N/A')} | AI Model: {bundle.get('model_used', 'Champion Pipeline')}"
        tk.Label(hero, text=pred_id_txt, bg=banner_bg, fg="#D1D5DB", font=("Segoe UI", 8)).pack(anchor="w", pady=(8, 0))

        # Financial Summary Cards
        summary_frame = tk.Frame(result_box, bg=BG_DARK)
        summary_frame.pack(fill="x", pady=(0, 20))

        metrics = [
            ("Applicant Name", input_data["applicant_name"], TEXT_MAIN),
            ("Monthly Income", f"₹{input_data['monthly_income']:,.0f}", TEXT_MAIN),
            ("Requested Amount", f"₹{input_data['loan_amount_requested']:,.0f}", ACCENT_BLUE),
            ("Credit Score", f"{input_data['credit_score']}", ACCENT_GREEN if input_data['credit_score'] >= 700 else ACCENT_AMBER),
            ("Debt-to-Income (DTI)", f"{factors['dti_percentage']}%", ACCENT_GREEN if factors['dti_percentage'] <= 40 else ACCENT_RED),
            ("Loan-to-Income", f"{factors['loan_to_income_ratio']}x", ACCENT_GREEN if factors['loan_to_income_ratio'] <= 3.5 else ACCENT_RED)
        ]

        for i, (m_title, m_val, m_col) in enumerate(metrics):
            card = tk.Frame(summary_frame, bg=PANEL_BG, bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
            card.grid(row=i // 3, column=i % 3, padx=6, pady=6, sticky="nsew")
            summary_frame.columnconfigure(i % 3, weight=1)

            tk.Label(card, text=m_title, bg=PANEL_BG, fg=TEXT_MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=12, pady=(10, 2))
            tk.Label(card, text=m_val, bg=PANEL_BG, fg=m_col, font=("Segoe UI", 13, "bold")).pack(anchor="w", padx=12, pady=(0, 10))

        # Breakdown Sections: Strengths / Risks / Recommendations
        factors_frame = tk.Frame(result_box, bg=BG_DARK)
        factors_frame.pack(fill="x", pady=(0, 20))

        # Positive Factors Box
        pos_box = tk.LabelFrame(factors_frame, text=" 🌟 Positive Assessment Factors ", bg=PANEL_BG, fg=ACCENT_GREEN, font=("Segoe UI", 11, "bold"), bd=1, relief="solid", highlightbackground=BORDER_COLOR)
        pos_box.pack(fill="x", pady=(0, 12), ipadx=12, ipady=8)

        for pf in factors.get("positive_factors", []):
            tk.Label(pos_box, text=f"•  {pf}", bg=PANEL_BG, fg=TEXT_MAIN, font=("Segoe UI", 10), justify="left", wraplength=850).pack(anchor="w", padx=10, pady=3)

        # Risk Factors Box
        if not is_approved or factors.get("risk_factors"):
            risk_box = tk.LabelFrame(factors_frame, text=" ⚠️ Identified Underwriting Risk Factors ", bg=PANEL_BG, fg=ACCENT_RED, font=("Segoe UI", 11, "bold"), bd=1, relief="solid", highlightbackground=BORDER_COLOR)
            risk_box.pack(fill="x", pady=(0, 12), ipadx=12, ipady=8)

            for rf in factors.get("risk_factors", []):
                tk.Label(risk_box, text=f"•  {rf}", bg=PANEL_BG, fg=TEXT_MAIN, font=("Segoe UI", 10), justify="left", wraplength=850).pack(anchor="w", padx=10, pady=3)

        # Actionable Recommendations Box
        rec_box = tk.LabelFrame(factors_frame, text=" 💡 Financial Guidance & Recommendations ", bg=PANEL_BG, fg=ACCENT_AMBER, font=("Segoe UI", 11, "bold"), bd=1, relief="solid", highlightbackground=BORDER_COLOR)
        rec_box.pack(fill="x", pady=(0, 12), ipadx=12, ipady=8)

        for rec in factors.get("recommendations", []):
            tk.Label(rec_box, text=f"•  {rec}", bg=PANEL_BG, fg=TEXT_MAIN, font=("Segoe UI", 10), justify="left", wraplength=850).pack(anchor="w", padx=10, pady=3)

        # Bottom Navigation Actions
        res_actions = tk.Frame(result_box, bg=BG_DARK)
        res_actions.pack(fill="x", pady=10)

        predict_again_btn = tk.Button(
            res_actions,
            text="📝 Predict Another Loan",
            bg=ACCENT_BLUE,
            fg="#FFFFFF",
            activebackground=ACCENT_HOVER,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 11, "bold"),
            bd=0,
            cursor="hand2",
            padx=18,
            pady=8,
            command=self.show_prediction_form_screen
        )
        predict_again_btn.pack(side="left", padx=(0, 10))

        history_btn = tk.Button(
            res_actions,
            text="📋 View My History",
            bg=CARD_BG,
            fg=TEXT_MAIN,
            activebackground=BORDER_COLOR,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
            bd=1,
            relief="solid",
            highlightbackground=BORDER_COLOR,
            cursor="hand2",
            padx=16,
            pady=8,
            command=self.show_history_screen
        )
        history_btn.pack(side="left", padx=(0, 10))

        dash_btn = tk.Button(
            res_actions,
            text="⬅️ Back to Dashboard",
            bg=PANEL_BG,
            fg=TEXT_MUTED,
            activebackground=PANEL_BG,
            activeforeground=TEXT_MAIN,
            font=("Segoe UI", 10),
            bd=0,
            cursor="hand2",
            padx=14,
            pady=8,
            command=self.show_dashboard_screen
        )
        dash_btn.pack(side="left")

    # =========================================================================
    # 7. MY PREDICTION HISTORY SCREEN
    # =========================================================================
    def show_history_screen(self):
        """Render personal prediction history table with search, filter, and CSV export."""
        content = self.build_authenticated_layout(active_tab="history")
        if not content:
            return

        user = SessionManager.get_user()

        container = tk.Frame(content, bg=BG_DARK, padx=25, pady=20)
        container.pack(fill="both", expand=True)

        # Header
        head_frame = tk.Frame(container, bg=BG_DARK)
        head_frame.pack(fill="x", pady=(0, 15))

        tk.Label(head_frame, text="📋 My Prediction History", bg=BG_DARK, fg=TEXT_MAIN, font=("Segoe UI", 20, "bold")).pack(anchor="w")
        tk.Label(head_frame, text=f"Showing private prediction records belonging strictly to @{user['username']}", bg=BG_DARK, fg=TEXT_MUTED, font=("Segoe UI", 10)).pack(anchor="w", pady=(2, 0))

        # Filter & Search Toolbar
        toolbar = tk.Frame(container, bg=PANEL_BG, bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
        toolbar.pack(fill="x", pady=(0, 15), ipadx=10, ipady=10)

        # Search Box
        tk.Label(toolbar, text="🔍 Search:", bg=PANEL_BG, fg=TEXT_MAIN, font=("Segoe UI", 9, "bold")).pack(side="left", padx=(12, 4))
        search_ent = tk.Entry(toolbar, bg=INPUT_BG, fg=TEXT_MAIN, insertbackground=TEXT_MAIN, font=("Segoe UI", 10), bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1, width=22)
        search_ent.pack(side="left", padx=(0, 15), ipady=3)

        # Status Filter
        tk.Label(toolbar, text="Status Filter:", bg=PANEL_BG, fg=TEXT_MAIN, font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 4))
        filter_cb = ttk.Combobox(toolbar, values=["All", "Approved", "Not Approved"], state="readonly", style="Custom.TCombobox", font=("Segoe UI", 9), width=14)
        filter_cb.pack(side="left", padx=(0, 15), ipady=2)
        filter_cb.set("All")

        # Treeview definition
        cols = ("ID", "Applicant", "Loan Amount", "Credit Score", "Result", "Probability", "Date")
        table_frame = tk.Frame(container, bg=CARD_BG, bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
        table_frame.pack(fill="both", expand=True)

        tree_scroll_y = ttk.Scrollbar(table_frame, orient="vertical")
        tree_scroll_x = ttk.Scrollbar(table_frame, orient="horizontal")

        tree = ttk.Treeview(
            table_frame,
            columns=cols,
            show="headings",
            style="Custom.Treeview",
            yscrollcommand=tree_scroll_y.set,
            xscrollcommand=tree_scroll_x.set
        )
        tree_scroll_y.config(command=tree.yview)
        tree_scroll_x.config(command=tree.xview)

        tree.heading("ID", text="Prediction ID")
        tree.heading("Applicant", text="Applicant Name")
        tree.heading("Loan Amount", text="Requested Loan (₹)")
        tree.heading("Credit Score", text="Credit Score")
        tree.heading("Result", text="Prediction Result")
        tree.heading("Probability", text="Approval Probability")
        tree.heading("Date", text="Timestamp")

        tree.column("ID", width=120, anchor="center")
        tree.column("Applicant", width=180, anchor="w")
        tree.column("Loan Amount", width=150, anchor="e")
        tree.column("Credit Score", width=110, anchor="center")
        tree.column("Result", width=130, anchor="center")
        tree.column("Probability", width=140, anchor="center")
        tree.column("Date", width=160, anchor="center")

        tree_scroll_y.pack(side="right", fill="y")
        tree_scroll_x.pack(side="bottom", fill="x")
        tree.pack(fill="both", expand=True)

        # Status count label at bottom
        count_lbl = tk.Label(container, text="Loading records...", bg=BG_DARK, fg=TEXT_MUTED, font=("Segoe UI", 9))
        count_lbl.pack(anchor="w", pady=(8, 0))

        def load_history_data():
            query = search_ent.get().strip()
            status = filter_cb.get().strip()

            # Query database strictly with logged-in user's user_id
            records = get_user_predictions(
                user_id=user["user_id"],
                search_query=query,
                status_filter=status
            )

            # Clear Treeview
            for item in tree.get_children():
                tree.delete(item)

            for r in records:
                tree.insert("", "end", values=(
                    r["prediction_id"],
                    r["applicant_name"],
                    f"₹{r['loan_amount_requested']:,.0f}",
                    r["credit_score"],
                    r["prediction_result"],
                    f"{r['approval_probability']:.1f}%",
                    r["prediction_date"]
                ))

            count_lbl.config(text=f"Showing {len(records)} prediction record(s) for @{user['username']}.")

        # Bind search and filter triggers
        search_ent.bind("<KeyRelease>", lambda e: load_history_data())
        filter_cb.bind("<<ComboboxSelected>>", lambda e: load_history_data())

        def handle_refresh():
            search_ent.delete(0, tk.END)
            filter_cb.set("All")
            load_history_data()

        refresh_btn = tk.Button(
            toolbar,
            text="🔄 Refresh",
            bg=CARD_BG,
            fg=TEXT_MAIN,
            activebackground=BORDER_COLOR,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 9),
            bd=1,
            relief="solid",
            highlightbackground=BORDER_COLOR,
            cursor="hand2",
            padx=10,
            pady=3,
            command=handle_refresh
        )
        refresh_btn.pack(side="left", padx=4)

        def handle_export_csv():
            dest_path = filedialog.asksaveasfilename(
                defaultextension=".csv",
                filetypes=[("CSV Spreadsheet", "*.csv"), ("All Files", "*.*")],
                title="Export My Loan Prediction History",
                initialfile=f"my_loan_history_{user['username']}.csv"
            )
            if dest_path:
                success, msg, count = export_user_history_to_csv(
                    user_id=user["user_id"],
                    username=user["username"],
                    destination_path=dest_path
                )
                if success:
                    messagebox.showinfo("Export Success", msg)
                else:
                    messagebox.showerror("Export Failed", msg)

        export_btn = tk.Button(
            toolbar,
            text="📥 Export History to CSV",
            bg=ACCENT_GREEN,
            fg="#FFFFFF",
            activebackground="#059669",
            activeforeground="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
            bd=0,
            cursor="hand2",
            padx=12,
            pady=4,
            command=handle_export_csv
        )
        export_btn.pack(side="right", padx=12)

        # Initial data load
        load_history_data()

    # =========================================================================
    # 8. USER ANALYTICS SCREEN
    # =========================================================================
    def show_analytics_screen(self):
        """Render user-specific personal analytics with embedded Matplotlib chart canvas."""
        content = self.build_authenticated_layout(active_tab="analytics")
        if not content:
            return

        user = SessionManager.get_user()

        container = tk.Frame(content, bg=BG_DARK, padx=25, pady=18)
        container.pack(fill="both", expand=True)

        # Header
        head_frame = tk.Frame(container, bg=BG_DARK)
        head_frame.pack(fill="x", pady=(0, 12))

        tk.Label(head_frame, text="📈 Personal Financial Analytics", bg=BG_DARK, fg=TEXT_MAIN, font=("Segoe UI", 20, "bold")).pack(anchor="w")
        tk.Label(head_frame, text=f"Data visualizer computed solely from @{user['username']}'s prediction records", bg=BG_DARK, fg=TEXT_MUTED, font=("Segoe UI", 10)).pack(anchor="w", pady=(2, 0))

        # Chart Switcher Toolbar
        switcher = tk.Frame(container, bg=PANEL_BG, bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
        switcher.pack(fill="x", pady=(0, 15), ipadx=8, ipady=6)

        chart_buttons = {}
        chart_types = [
            ("status", "🍩 Portfolio Ratio"),
            ("loan_amount", "💰 Loan Amount"),
            ("credit_score", "📊 Credit Scores"),
            ("income", "💵 Monthly Income"),
            ("trend", "📈 Prediction Timeline")
        ]

        chart_canvas_holder = tk.Frame(container, bg=CARD_BG, bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
        chart_canvas_holder.pack(fill="both", expand=True)

        current_canvas = [None]

        def render_selected_chart(c_type: str):
            self.analytics_current_type = c_type
            
            # Update button highlights
            for k, b in chart_buttons.items():
                if k == c_type:
                    b.config(bg=ACCENT_BLUE, fg="#FFFFFF")
                else:
                    b.config(bg=CARD_BG, fg=TEXT_MUTED)

            # Destroy existing canvas
            if current_canvas[0] is not None:
                current_canvas[0].get_tk_widget().destroy()
                current_canvas[0] = None

            # Generate chart figure
            fig = generate_user_chart(user_id=user["user_id"], chart_type=c_type)
            
            canvas = FigureCanvasTkAgg(fig, master=chart_canvas_holder)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)
            current_canvas[0] = canvas

        for c_key, c_label in chart_types:
            btn = tk.Button(
                switcher,
                text=c_label,
                bg=CARD_BG,
                fg=TEXT_MUTED,
                activebackground=ACCENT_HOVER,
                activeforeground="#FFFFFF",
                font=("Segoe UI", 9, "bold"),
                bd=0,
                cursor="hand2",
                padx=12,
                pady=6,
                command=lambda k=c_key: render_selected_chart(k)
            )
            btn.pack(side="left", padx=4)
            chart_buttons[c_key] = btn

        # Refresh button on right
        refresh_chart_btn = tk.Button(
            switcher,
            text="🔄 Refresh Charts",
            bg=PANEL_BG,
            fg=TEXT_MAIN,
            activebackground=BORDER_COLOR,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 9),
            bd=0,
            cursor="hand2",
            padx=10,
            pady=4,
            command=lambda: render_selected_chart(self.analytics_current_type)
        )
        refresh_chart_btn.pack(side="right", padx=10)

        # Initial render
        render_selected_chart(self.analytics_current_type)

    # =========================================================================
    # 9. MODEL INFORMATION SCREEN
    # =========================================================================
    def show_model_info_screen(self):
        """Render Machine Learning Model benchmarks and Live Retrain feature."""
        content = self.build_authenticated_layout(active_tab="model")
        if not content:
            return

        pipeline, metadata = PredictionEngine.get_model()

        canvas = tk.Canvas(content, bg=BG_DARK, highlightthickness=0)
        scrollbar = ttk.Scrollbar(content, orient="vertical", command=canvas.yview)
        scroll_frame = tk.Frame(canvas, bg=BG_DARK)

        scroll_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas_window = canvas.create_window((0, 0), window=scroll_frame, anchor="nw")

        def on_canvas_configure(e):
            canvas.itemconfig(canvas_window, width=e.width)

        canvas.bind("<Configure>", on_canvas_configure)
        canvas.configure(xscrollcommand=scrollbar.set, yscrollcommand=scrollbar.yview)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Header
        head_frame = tk.Frame(scroll_frame, bg=BG_DARK, padx=25, pady=20)
        head_frame.pack(fill="x")

        tk.Label(head_frame, text="🤖 Machine Learning Architecture & Benchmark", bg=BG_DARK, fg=TEXT_MAIN, font=("Segoe UI", 20, "bold")).pack(anchor="w")
        tk.Label(head_frame, text="Scikit-Learn classification algorithms evaluated across stratified train/test underwriting splits", bg=BG_DARK, fg=TEXT_MUTED, font=("Segoe UI", 10)).pack(anchor="w", pady=(2, 0))

        # Champion Model Card
        champ_frame = tk.Frame(scroll_frame, bg=PANEL_BG, bd=1, relief="solid", highlightbackground=ACCENT_BLUE, highlightthickness=1)
        champ_frame.pack(fill="x", padx=25, pady=(0, 20), ipadx=18, ipady=15)

        tk.Label(champ_frame, text="🏆 ACTIVE CHAMPION CLASSIFIER", bg=PANEL_BG, fg=ACCENT_BLUE, font=("Segoe UI", 9, "bold")).pack(anchor="w")
        tk.Label(champ_frame, text=metadata.get("best_model_name", "Random Forest Classifier"), bg=PANEL_BG, fg=TEXT_MAIN, font=("Segoe UI", 20, "bold")).pack(anchor="w", pady=(2, 10))

        # Metric Badges Grid
        kpi_grid = tk.Frame(champ_frame, bg=PANEL_BG)
        kpi_grid.pack(fill="x", pady=5)

        m_list = [
            ("Accuracy", f"{metadata.get('best_accuracy', 0.94)*100:.2f}%", ACCENT_GREEN),
            ("Precision", f"{metadata.get('best_precision', 0.95)*100:.2f}%", ACCENT_BLUE),
            ("Recall", f"{metadata.get('best_recall', 0.95)*100:.2f}%", ACCENT_PURPLE),
            ("F1-Score", f"{metadata.get('best_f1_score', 0.95)*100:.2f}%", ACCENT_AMBER),
            ("ROC-AUC", f"{metadata.get('best_roc_auc', 0.98):.4f}", "#38BDF8")
        ]

        for i, (m_name, m_val, m_col) in enumerate(m_list):
            m_box = tk.Frame(kpi_grid, bg=CARD_BG, bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
            m_box.grid(row=0, column=i, padx=5, pady=4, sticky="nsew")
            kpi_grid.columnconfigure(i, weight=1)

            tk.Label(m_box, text=m_name, bg=CARD_BG, fg=TEXT_MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=10, pady=(8, 2))
            tk.Label(m_box, text=m_val, bg=CARD_BG, fg=m_col, font=("Segoe UI", 14, "bold")).pack(anchor="w", padx=10, pady=(0, 8))

        # Model Benchmark Comparison Table
        table_section = tk.Frame(scroll_frame, bg=BG_DARK, padx=25)
        table_section.pack(fill="x", pady=(0, 20))

        tk.Label(table_section, text="📊 Algorithm Performance Comparison", bg=BG_DARK, fg=TEXT_MAIN, font=("Segoe UI", 13, "bold")).pack(anchor="w", pady=(0, 8))

        b_card = tk.Frame(table_section, bg=CARD_BG, bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
        b_card.pack(fill="x")

        cols = ("Algorithm", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "Status")
        bench_tree = ttk.Treeview(b_card, columns=cols, show="headings", height=4, style="Custom.Treeview")

        for col in cols:
            bench_tree.heading(col, text=col)
            bench_tree.column(col, anchor="center" if col != "Algorithm" else "w", width=130 if col != "Algorithm" else 200)

        benchmarks = metadata.get("benchmark_comparison", {})
        best_name = metadata.get("best_model_name", "")

        for alg_name, metrics_dict in benchmarks.items():
            is_champ = (alg_name == best_name)
            bench_tree.insert("", "end", values=(
                alg_name,
                f"{metrics_dict['accuracy']*100:.2f}%",
                f"{metrics_dict['precision']*100:.2f}%",
                f"{metrics_dict['recall']*100:.2f}%",
                f"{metrics_dict['f1_score']*100:.2f}%",
                f"{metrics_dict['roc_auc']:.4f}",
                "🏆 Champion" if is_champ else "Evaluated"
            ))
        bench_tree.pack(fill="x", padx=10, pady=10)

        # Retrain Section
        retrain_card = tk.Frame(scroll_frame, bg=PANEL_BG, bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
        retrain_card.pack(fill="x", padx=25, pady=(0, 30), ipadx=15, ipady=15)

        tk.Label(retrain_card, text="⚡ Live Asynchronous Model Retraining", bg=PANEL_BG, fg=TEXT_MAIN, font=("Segoe UI", 12, "bold")).pack(anchor="w")
        tk.Label(retrain_card, text=f"Total Dataset Records: {metadata.get('total_records', 2000)} | Last Trained: {metadata.get('training_date', 'N/A')}", bg=PANEL_BG, fg=TEXT_MUTED, font=("Segoe UI", 9)).pack(anchor="w", pady=(2, 12))

        status_lbl = tk.Label(retrain_card, text="Status: Ready", bg=PANEL_BG, fg=ACCENT_GREEN, font=("Segoe UI", 9, "bold"))
        status_lbl.pack(anchor="w", pady=(0, 10))

        def execute_retraining_thread():
            retrain_btn.config(state="disabled")
            status_lbl.config(text="Status: Retraining in progress... Reloading dataset & tuning models...", fg=ACCENT_AMBER)

            def task():
                try:
                    new_pipeline, new_meta = train_and_evaluate_models()
                    PredictionEngine.reload_model()
                    self.after(0, lambda: on_retrain_complete(True, new_meta))
                except Exception as ex:
                    self.after(0, lambda: on_retrain_complete(False, str(ex)))

            threading.Thread(target=task, daemon=True).start()

        def on_retrain_complete(success: bool, info: Any):
            retrain_btn.config(state="normal")
            if success:
                status_lbl.config(text=f"Status: Retrained successfully! Champion: {info.get('best_model_name')} (Accuracy: {info.get('best_accuracy')*100:.2f}%)", fg=ACCENT_GREEN)
                messagebox.showinfo("Retraining Complete", f"Models successfully evaluated and updated!\nNew Champion: {info.get('best_model_name')}\nAccuracy: {info.get('best_accuracy')*100:.2f}%")
                self.show_model_info_screen()
            else:
                status_lbl.config(text=f"Status: Retraining failed: {info}", fg=ACCENT_RED)
                messagebox.showerror("Retraining Error", f"Model training failed: {info}")

        retrain_btn = tk.Button(
            retrain_card,
            text="⚡ Retrain All ML Models Now",
            bg=ACCENT_BLUE,
            fg="#FFFFFF",
            activebackground=ACCENT_HOVER,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
            bd=0,
            cursor="hand2",
            padx=16,
            pady=8,
            command=execute_retraining_thread
        )
        retrain_btn.pack(anchor="w")

    # =========================================================================
    # 10. ABOUT PROJECT SCREEN
    # =========================================================================
    def show_about_screen(self):
        """Render System architecture, technologies, and educational disclaimer."""
        content = self.build_authenticated_layout(active_tab="about")
        if not content:
            return

        canvas = tk.Canvas(content, bg=BG_DARK, highlightthickness=0)
        scrollbar = ttk.Scrollbar(content, orient="vertical", command=canvas.yview)
        scroll_frame = tk.Frame(canvas, bg=BG_DARK)

        scroll_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas_window = canvas.create_window((0, 0), window=scroll_frame, anchor="nw")

        def on_canvas_configure(e):
            canvas.itemconfig(canvas_window, width=e.width)

        canvas.bind("<Configure>", on_canvas_configure)
        canvas.configure(xscrollcommand=scrollbar.set, yscrollcommand=scrollbar.yview)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        container = tk.Frame(scroll_frame, bg=BG_DARK, padx=25, pady=20)
        container.pack(fill="x")

        # Header
        tk.Label(container, text="ℹ️ About AI Loan Prediction System", bg=BG_DARK, fg=TEXT_MAIN, font=("Segoe UI", 20, "bold")).pack(anchor="w")
        tk.Label(container, text="Production-grade desktop financial underwriting intelligence", bg=BG_DARK, fg=TEXT_MUTED, font=("Segoe UI", 10)).pack(anchor="w", pady=(2, 18))

        # Architecture Card
        card = tk.Frame(container, bg=PANEL_BG, bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightthickness=1)
        card.pack(fill="x", pady=(0, 15), ipadx=20, ipady=18)

        sections = [
            ("🔐 Multi-User Security & Isolation", "Every registered applicant is assigned a unique UUID in SQLite (`loan_prediction.db`). All prediction records, analytics, and history queries strictly enforce foreign key isolation so users only ever see their own personal data."),
            ("🤖 Machine Learning Engine", "Built on Scikit-Learn pipelines combining numeric scaling and categorical one-hot encoding. Automatically benchmarks Random Forest Classifier, Logistic Regression, and Decision Tree to select the champion model."),
            ("📊 Transparent & Explainable Underwriting", "Predictions output an approval probability alongside rule-based explainability factors (Credit Score benchmarking, DTI ratios, Loan-to-Income multiples, and employment stability)."),
            ("🛠️ Technologies & Stack", "Python 3.10+, Tkinter & TTK GUI, SQLite3, Scikit-Learn, Pandas, NumPy, Matplotlib, Joblib, Hashlib.")
        ]

        for title, body in sections:
            tk.Label(card, text=title, bg=PANEL_BG, fg=ACCENT_BLUE, font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(6, 2))
            tk.Label(card, text=body, bg=PANEL_BG, fg=TEXT_MAIN, font=("Segoe UI", 10), justify="left", wraplength=850).pack(anchor="w", pady=(0, 10))

        # Disclaimer Box
        disc_box = tk.Frame(container, bg="#3F1D24", bd=1, relief="solid", highlightbackground=ACCENT_RED, highlightthickness=1)
        disc_box.pack(fill="x", pady=(0, 25), ipadx=15, ipady=12)

        tk.Label(disc_box, text="⚠️ Financial & Regulatory Disclaimer", bg="#3F1D24", fg=ACCENT_RED, font=("Segoe UI", 10, "bold")).pack(anchor="w")
        tk.Label(
            disc_box,
            text="This software is developed for educational, demonstration, and analytical decision-support purposes. Actual lending decisions by licensed banking institutions depend on comprehensive credit bureau checks, regulatory policies, physical verification, and internal underwriting rules.",
            bg="#3F1D24",
            fg="#FECDD3",
            font=("Segoe UI", 9),
            justify="left",
            wraplength=850
        ).pack(anchor="w", pady=(4, 0))


def start_gui():
    """Application launcher function."""
    app = LoanAppGUI()
    app.mainloop()


if __name__ == "__main__":
    start_gui()
