"""Rich Tkinter demonstration GUI for the Final Integrated Intelligent Campus Assistant.

The interface is intentionally more than a one-click demo: every engine exposes
its important inputs, constraints, model assumptions, and intermediate outputs
so the application is useful for experimentation and viva defence.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
from typing import Dict, Mapping, Optional, Sequence, Tuple

from campus_ai.models import UserProfile
from campus_scheduler.campus_timetable import COURSES, GROUPS, INSTRUCTORS, ROOMS
from campus_scheduler.models import PERIODS
from trust_aware_campus.scenario import BN_VARIABLE_LABELS, RewardProfile

from .core import IntegratedCampusAssistant


BG = "#f3f6f9"
PANEL = "#ffffff"
INK = "#17212b"
MUTED = "#5e6b78"
ACCENT = "#1769aa"
ACCENT_DARK = "#0f4f82"
GOOD = "#1f7a4d"
WARN = "#b26a00"
DANGER = "#b33a3a"
LINE = "#d7dee6"
SOFT = "#eaf2f8"

OPTIONAL_CONSTRAINTS = (
    "walking",
    "accessibility",
    "policy",
    "spread",
    "continuity",
    "lab_order",
    "workload",
)

# Human-readable GUI choices.  The values on the right are the compact codes
# consumed by the AI engines; users see the descriptive text on the left.
NAV_ALGORITHM_CHOICES = {
    "Automatic (recommended) — choose strategy automatically": "auto",
    "A* (campus-landmark heuristic) — informed search": "landmark",
    "A* (Euclidean heuristic) — geometric estimate": "euclidean",
    "Uniform Cost Search (UCS) — optimal path cost; no heuristic": "ucs",
    "Breadth-First Search (BFS) — fewest links; ignores weights": "bfs",
    "Depth-First Search (DFS) — baseline; not optimal": "dfs",
}

NAV_PRESET_CHOICES = {
    "Student — standard walking profile": "student",
    "Wheelchair student — step-free links required": "wheelchair",
    "Emergency responder — fast + emergency-only links allowed": "emergency",
    "Custom — edit role, speed and permissions below": "custom",
}

NAV_ROLE_CHOICES = {
    "Student — normal public access": "student",
    "Staff — staff-authorized areas": "staff",
    "Security — security-authorized areas": "security",
    "Emergency — highest authorization for emergency response": "emergency",
}

DAY_CHOICES = {
    "Monday": "Mon",
    "Tuesday": "Tue",
    "Wednesday": "Wed",
    "Thursday": "Thu",
    "Friday": "Fri",
}

PERIOD_CHOICES = {
    f"{period} — {clock}": index
    for index, (period, clock) in enumerate(PERIODS, start=1)
}

TRUST_PERIOD_CHOICES = {
    f"{period} — {clock}": period
    for period, clock in PERIODS
}

CSP_VARIABLE_ORDER_CHOICES = {
    "Minimum Remaining Values (MRV) — most constrained session first": "mrv",
    "Static variable order — original order (baseline)": "static",
}

CSP_VALUE_ORDER_CHOICES = {
    "Least Constraining Value (LCV) — preserve future options": "lcv",
    "Static value order — original order (baseline)": "static",
}

CSP_INFERENCE_CHOICES = {
    "Forward Checking (FC) — light pruning after each assignment": "fc",
    "Maintaining Arc Consistency (MAC) — stronger AC-3 after each assignment": "mac",
    "None — plain backtracking; no extra propagation (baseline)": "none",
}

OPTIONAL_CONSTRAINT_LABELS = {
    "walking": "Walking-time feasibility — cohorts must be able to reach the next room in time",
    "accessibility": "Accessibility — step-free groups must receive accessible rooms/routes",
    "policy": "Department policies — enforce protected periods, lab timing and capstone rules",
    "spread": "Weekly spread — place repeated course sessions on different days",
    "continuity": "Teaching continuity — keep lecture instructor assignments consistent",
    "lab_order": "Lab ordering — schedule the laboratory after the first lecture",
    "workload": "Instructor workload ceiling — do not exceed teaching-load limits",
}

EVIDENCE_CHOICES = {
    "Unknown — do not observe; let the model infer it": "unknown",
    "FALSE — observed evidence says condition is absent": "false",
    "TRUE — observed evidence says condition is present": "true",
}

CONTEXT_EVIDENCE_CHOICES = {
    "Automatic — derive from timetable context": "context",
    "Unknown — leave this variable unobserved": "unknown",
    "Force FALSE for this experiment": "false",
    "Force TRUE for this experiment": "true",
}

HMM_OBSERVATION_CHOICES = {
    "Quiet — low activity": "Quiet",
    "Busy — elevated activity": "Busy",
    "Overloaded — very high activity": "Overloaded",
}

REWARD_PROFILE_CHOICES = {
    "Balanced — trade off disruption risk and intervention cost": "balanced",
    "Safety-first — stronger disruption penalty; favor intervention": "safety_first",
    "Budget-constrained — interventions cost more": "budget_constrained",
    "Custom — use reward values entered below": "custom",
}

MDP_ACTION_LABELS = {
    "MONITOR": "MONITOR — continue observing; no active intervention",
    "VERIFY": "VERIFY — validate the sensor/evidence before acting",
    "ROUTE_ADVISORY": "ROUTE ADVISORY — issue congestion / route guidance",
    "DEPLOY_SHUTTLE": "DEPLOY SHUTTLE — add transport capacity",
    "REASSIGN_ROOM": "REASSIGN ROOM — move activity to reduce disruption",
}


class ScrollableFrame(ttk.Frame):
    """A vertically scrollable frame that behaves well on smaller screens."""

    def __init__(self, master, width: int = 360, **kwargs):
        super().__init__(master, **kwargs)
        self.canvas = tk.Canvas(self, bg=PANEL, highlightthickness=0, width=width)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas, style="Panel.TFrame", padding=(2, 2, 8, 2))
        self.window = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")
        self.inner.bind("<Configure>", self._sync_scrollregion)
        self.canvas.bind("<Configure>", self._sync_width)
        self.canvas.bind_all("<MouseWheel>", self._mousewheel, add="+")

    def _sync_scrollregion(self, _event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _sync_width(self, event):
        self.canvas.itemconfigure(self.window, width=event.width)

    def _mousewheel(self, event):
        widget = self.winfo_containing(event.x_root, event.y_root)
        if widget is None:
            return
        current = widget
        while current is not None:
            if current == self or current == self.canvas or current == self.inner:
                self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
                return "break"
            try:
                current = current.master
            except Exception:
                break


class CampusMapCanvas(tk.Canvas):
    """Map renderer using the real Assignment 1 graph and live scenario state."""

    def __init__(self, master, ica: IntegratedCampusAssistant, **kwargs):
        super().__init__(master, background="#fbfcfd", highlightthickness=1, highlightbackground=LINE, **kwargs)
        self.ica = ica
        self.path: Tuple[str, ...] = tuple()
        self.blocked_nodes: set[str] = set()
        self.blocked_edges: set[Tuple[str, str]] = set()
        self.congestion: Dict[Tuple[str, str], float] = {}
        self.bind("<Configure>", lambda _e: self.redraw())

    def show_route(
        self,
        path: Sequence[str],
        *,
        blocked_nodes: Sequence[str] = (),
        blocked_edges: Sequence[Tuple[str, str]] = (),
        congestion: Mapping[Tuple[str, str], float] | None = None,
    ) -> None:
        self.path = tuple(path)
        self.blocked_nodes = set(blocked_nodes)
        self.blocked_edges = set(blocked_edges)
        self.congestion = dict(congestion or {})
        self.redraw()

    def _xy(self, name: str) -> Tuple[float, float]:
        loc = self.ica.graph.locations[name]
        w = max(self.winfo_width(), 200)
        h = max(self.winfo_height(), 200)
        margin = 30
        x = margin + (loc.x - 80) / (920 - 80) * (w - 2 * margin)
        y = h - (margin + (loc.y - 30) / (880 - 30) * (h - 2 * margin))
        return x, y

    def redraw(self) -> None:
        self.delete("all")
        if self.winfo_width() < 50:
            return
        path_edges = set(zip(self.path, self.path[1:]))
        for edge in self.ica.graph.connections.values():
            key = (edge.source, edge.target)
            x1, y1 = self._xy(edge.source)
            x2, y2 = self._xy(edge.target)
            if key in self.blocked_edges:
                self.create_line(x1, y1, x2, y2, fill=DANGER, width=2, dash=(5, 4), arrow=tk.LAST, arrowshape=(7, 9, 3))
            elif key in path_edges:
                self.create_line(x1, y1, x2, y2, fill=ACCENT, width=4, arrow=tk.LAST, arrowshape=(8, 10, 4))
            elif key in self.congestion and self.congestion[key] > 1.0:
                self.create_line(x1, y1, x2, y2, fill=WARN, width=min(4, 1 + self.congestion[key]), arrow=tk.LAST, arrowshape=(6, 8, 3))
            else:
                self.create_line(x1, y1, x2, y2, fill="#dce3e9", width=1)

        key_names = {
            "Main Gate", "North Gate", "South Gate", "Central Plaza", "Central Library",
            "Engineering Block", "Innovation Hub", "Lecture Hall A", "Lecture Hall B",
            "Auditorium", "Medical Center", "Stadium", "AI Lab", "Robotics Lab",
        }
        for name in self.ica.graph.locations:
            x, y = self._xy(name)
            in_path = name in self.path
            blocked = name in self.blocked_nodes
            r = 6 if in_path or blocked else 3
            fill = DANGER if blocked else ACCENT if in_path else "#798897"
            self.create_oval(x-r, y-r, x+r, y+r, fill=fill, outline="")
            if in_path or blocked or name in key_names:
                self.create_text(
                    x + 7,
                    y - 7,
                    text=name,
                    anchor="w",
                    font=("Segoe UI", 8, "bold" if (in_path or blocked) else "normal"),
                    fill=INK,
                )

        self.create_rectangle(8, 8, 260, 34, fill="#ffffff", outline=LINE)
        self.create_text(16, 21, anchor="w", text="Blue route   Red blocked   Amber congested", fill=MUTED, font=("Segoe UI", 8))


class ProbabilityBars(tk.Canvas):
    def __init__(self, master, **kwargs):
        super().__init__(master, background=PANEL, highlightthickness=0, height=210, **kwargs)
        self.values: Dict[str, float] = {}
        self.bind("<Configure>", lambda _e: self.redraw())

    def set_values(self, values: Mapping[str, float]) -> None:
        self.values = dict(values)
        self.configure(height=max(180, 36 * len(self.values) + 20))
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        if not self.values:
            self.create_text(12, 15, anchor="nw", text="Run reasoning to see posterior probabilities.", fill=MUTED, font=("Segoe UI", 10))
            return
        w = max(self.winfo_width(), 300)
        left, top, row_h = 145, 14, 34
        usable = max(100, w - left - 70)
        for i, (label, value) in enumerate(self.values.items()):
            y = top + i * row_h
            self.create_text(10, y + 10, anchor="w", text=label, fill=INK, font=("Segoe UI", 9, "bold"))
            self.create_rectangle(left, y, left + usable, y + 20, fill="#edf1f4", outline="")
            self.create_rectangle(left, y, left + usable * max(0, min(1, float(value))), y + 20, fill=ACCENT, outline="")
            self.create_text(left + usable + 8, y + 10, anchor="w", text=f"{float(value):.1%}", fill=INK, font=("Segoe UI", 9))


class ICAApp(tk.Tk):
    def __init__(self, ica: Optional[IntegratedCampusAssistant] = None):
        super().__init__()
        self.ica = ica or IntegratedCampusAssistant()
        self.title("Intelligent Campus Assistant - Final Integrated Project")
        self.geometry("1440x900")
        self.minsize(1160, 740)
        self.configure(bg=BG)

        self.nav_blocked_edges: set[Tuple[str, str]] = set()
        self.nav_congestion: Dict[Tuple[str, str], float] = {}
        self.sch_closures: list[Tuple[str, str, int]] = []
        self.sch_overrides: Dict[str, Dict[str, object]] = {}

        self._configure_styles()
        self._build_header()
        self._build_tabs()
        self._build_status()

    # ------------------------------------------------------------------
    # Generic UI helpers
    # ------------------------------------------------------------------
    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=INK, font=("Segoe UI", 10))
        style.configure("Panel.TLabel", background=PANEL, foreground=INK, font=("Segoe UI", 10))
        style.configure("Title.TLabel", background=BG, foreground=INK, font=("Segoe UI", 20, "bold"))
        style.configure("Sub.TLabel", background=BG, foreground=MUTED, font=("Segoe UI", 10))
        style.configure("CardTitle.TLabel", background=PANEL, foreground=INK, font=("Segoe UI", 12, "bold"))
        style.configure("Section.TLabel", background=PANEL, foreground=ACCENT_DARK, font=("Segoe UI", 10, "bold"))
        style.configure("Metric.TLabel", background=PANEL, foreground=ACCENT_DARK, font=("Segoe UI", 18, "bold"))
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"), padding=(14, 8), background=ACCENT, foreground="white")
        style.map("Accent.TButton", background=[("active", ACCENT_DARK)])
        style.configure("TButton", font=("Segoe UI", 9), padding=(10, 6))
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", font=("Segoe UI", 10, "bold"), padding=(14, 8))
        style.configure("Treeview", font=("Segoe UI", 9), rowheight=25)
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))
        style.configure("TLabelframe", background=PANEL, foreground=INK)
        style.configure("TLabelframe.Label", background=PANEL, foreground=ACCENT_DARK, font=("Segoe UI", 10, "bold"))
        style.configure("TCheckbutton", background=PANEL, foreground=INK)
        style.configure("TRadiobutton", background=PANEL, foreground=INK)

    def _build_header(self) -> None:
        header = ttk.Frame(self, padding=(20, 16, 20, 8))
        header.pack(fill="x")
        left = ttk.Frame(header)
        left.pack(side="left", fill="x", expand=True)
        ttk.Label(left, text="Intelligent Campus Assistant", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            left,
            text="Interactive AI laboratory with plain-English controls for search, scheduling, uncertainty and decision support",
            style="Sub.TLabel",
        ).pack(anchor="w", pady=(2, 0))
        badge = tk.Label(header, text="FINAL INTEGRATED DEMO", bg="#dbeaf5", fg=ACCENT_DARK, font=("Segoe UI", 9, "bold"), padx=12, pady=7)
        badge.pack(side="right")

    def _build_tabs(self) -> None:
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=18, pady=(0, 10))
        self.dashboard = ttk.Frame(self.notebook, padding=14)
        self.navigation = ttk.Frame(self.notebook, padding=14)
        self.scheduler = ttk.Frame(self.notebook, padding=14)
        self.reasoning = ttk.Frame(self.notebook, padding=14)
        self.demo = ttk.Frame(self.notebook, padding=14)
        self.notebook.add(self.dashboard, text="Dashboard")
        self.notebook.add(self.navigation, text="1 · Navigation & Route Planning")
        self.notebook.add(self.scheduler, text="2 · Resources & Scheduling (CSP)")
        self.notebook.add(self.reasoning, text="3 · Trust, Uncertainty & Decisions")
        self.notebook.add(self.demo, text="4 · Integrated Viva Demo")
        self._build_dashboard()
        self._build_navigation()
        self._build_scheduler()
        self._build_reasoning()
        self._build_demo()

    def _panel(self, parent, **grid):
        frame = ttk.Frame(parent, style="Panel.TFrame", padding=16)
        frame.grid(**grid, sticky="nsew", padx=6, pady=6)
        return frame

    @staticmethod
    def _labeled_combo(parent, label, variable, values, width=28, state="readonly"):
        ttk.Label(parent, text=label, style="Panel.TLabel").pack(anchor="w", pady=(8, 3))
        combo = ttk.Combobox(parent, textvariable=variable, values=values, state=state, width=width)
        combo.pack(fill="x")
        return combo

    @staticmethod
    def _labeled_entry(parent, label, variable, width=28):
        ttk.Label(parent, text=label, style="Panel.TLabel").pack(anchor="w", pady=(8, 3))
        entry = ttk.Entry(parent, textvariable=variable, width=width)
        entry.pack(fill="x")
        return entry

    @staticmethod
    def _section(parent, title):
        box = ttk.LabelFrame(parent, text=title, padding=10)
        box.pack(fill="x", pady=(0, 10))
        return box

    @staticmethod
    def _hint(parent, text: str, *, wraplength: int = 330):
        label = tk.Label(
            parent,
            text=text,
            bg=PANEL,
            fg=MUTED,
            justify="left",
            anchor="w",
            wraplength=wraplength,
            font=("Segoe UI", 8),
        )
        label.pack(fill="x", pady=(3, 2))
        return label

    @staticmethod
    def _info_card(parent, title: str, text: str, *, wraplength: int = 330):
        frame = tk.Frame(parent, bg="#eef5fb", highlightthickness=1, highlightbackground="#c8deef", padx=10, pady=8)
        frame.pack(fill="x", pady=(0, 10))
        tk.Label(frame, text=title, bg="#eef5fb", fg=ACCENT_DARK, font=("Segoe UI", 9, "bold"), anchor="w").pack(fill="x")
        tk.Label(frame, text=text, bg="#eef5fb", fg=MUTED, font=("Segoe UI", 8), justify="left", anchor="w", wraplength=wraplength).pack(fill="x", pady=(2, 0))
        return frame

    @staticmethod
    def _choice_code(display_value: str, mapping: Mapping[str, str], field: str) -> str:
        if display_value in mapping:
            return mapping[display_value]
        if display_value in mapping.values():
            return display_value
        raise ValueError(f"Select a valid {field} from the dropdown.")

    @staticmethod
    def _display_choice(mapping: Mapping[str, str], code: str) -> str:
        for label, value in mapping.items():
            if value == code:
                return label
        return code

    def _build_status(self) -> None:
        self.status = tk.StringVar(value="Ready - configure any engine or run one of the required end-to-end scenarios.")
        bar = tk.Label(self, textvariable=self.status, bg="#e9eef3", fg=MUTED, anchor="w", font=("Segoe UI", 9), padx=18, pady=7)
        bar.pack(fill="x", side="bottom")

    def _set_status(self, text: str):
        self.status.set(text)
        self.update_idletasks()

    # ------------------------------------------------------------------
    # Dashboard
    # ------------------------------------------------------------------
    def _build_dashboard(self) -> None:
        d = self.dashboard
        d.columnconfigure((0, 1, 2, 3), weight=1)
        d.rowconfigure(1, weight=1)
        metrics = [
            ("Campus locations", str(len(self.ica.graph.locations))),
            ("Directed links", str(len(self.ica.graph.connections))),
            ("Timetable sessions", str(len(self.ica.context.rows))),
            ("Probabilistic variables", "12"),
        ]
        for i, (label, value) in enumerate(metrics):
            card = self._panel(d, row=0, column=i)
            ttk.Label(card, text=value, style="Metric.TLabel").pack(anchor="w")
            ttk.Label(card, text=label, style="Panel.TLabel").pack(anchor="w", pady=(2, 0))

        overview = self._panel(d, row=1, column=0, columnspan=2)
        ttk.Label(overview, text="System architecture", style="CardTitle.TLabel").pack(anchor="w")
        arch = (
            "1. Navigation Engine - BFS, DFS, UCS and two A* heuristics; custom user role/speed, accessibility, closures and per-edge congestion.\n\n"
            "2. Resource Management - configurable CSP repair with multi-room closures, room what-if overrides, MRV/LCV/FC/MAC/AC-3 and switchable constraints.\n\n"
            "3. Probabilistic Reasoning - 12-variable Bayesian Network with editable evidence/priors plus a four-state HMM with adjustable sensor quality and initial belief.\n\n"
            "4. Decision Support - Value Iteration with selectable or custom reward profiles and visible policy/Q-values.\n\n"
            "5. Integration Layer - shared campus graph, timetable context, uncertainty estimates, actions and explanations."
        )
        tk.Label(overview, text=arch, bg=PANEL, fg=INK, justify="left", anchor="nw", font=("Segoe UI", 10), wraplength=540).pack(fill="both", expand=True, pady=(12, 0))

        quick = self._panel(d, row=1, column=2, columnspan=2)
        ttk.Label(quick, text="Required end-to-end scenarios", style="CardTitle.TLabel").pack(anchor="w")
        for title, desc, cmd in [
            ("1. Dynamic Route Planning", "Rain + closure -> probabilistic impact estimate -> alternative route", self._dashboard_route),
            ("2. Resource Conflict Resolution", "Room unavailable -> CSP repair -> violation-free timetable", self._dashboard_conflict),
            ("3. Decision Under Uncertainty", "Conflicting sensor evidence -> BN/HMM fusion -> MDP action", self._dashboard_decision),
        ]:
            box = tk.Frame(quick, bg="#f7f9fb", highlightthickness=1, highlightbackground=LINE, padx=12, pady=10)
            box.pack(fill="x", pady=6)
            tk.Label(box, text=title, bg="#f7f9fb", fg=INK, font=("Segoe UI", 10, "bold")).pack(anchor="w")
            tk.Label(box, text=desc, bg="#f7f9fb", fg=MUTED, font=("Segoe UI", 9), wraplength=520, justify="left").pack(anchor="w", pady=(2, 6))
            ttk.Button(box, text="Run scenario", command=cmd).pack(anchor="e")

        glossary = self._panel(d, row=2, column=0, columnspan=4)
        ttk.Label(glossary, text="AI acronym glossary", style="CardTitle.TLabel").pack(anchor="w")
        tk.Label(
            glossary,
            text=(
                "A* = informed shortest-path search  •  UCS = Uniform Cost Search  •  CSP = Constraint Satisfaction Problem  •  "
                "MRV = Minimum Remaining Values  •  LCV = Least Constraining Value  •  AC-3 = Arc Consistency Algorithm #3  •  "
                "FC = Forward Checking  •  MAC = Maintaining Arc Consistency  •  BN = Bayesian Network  •  "
                "HMM = Hidden Markov Model  •  MDP = Markov Decision Process"
            ),
            bg=PANEL, fg=MUTED, justify="left", anchor="w", wraplength=1280, font=("Segoe UI", 9),
        ).pack(fill="x", pady=(6, 0))

    # ------------------------------------------------------------------
    # Navigation lab
    # ------------------------------------------------------------------
    def _build_navigation(self) -> None:
        n = self.navigation
        n.columnconfigure(0, weight=0)
        n.columnconfigure(1, weight=1)
        n.rowconfigure(0, weight=1)

        left_panel = self._panel(n, row=0, column=0)
        left_panel.configure(width=470)
        controls = ScrollableFrame(left_panel, width=440)
        self.nav_controls = controls
        controls.pack(fill="both", expand=True)
        c = controls.inner

        self._info_card(
            c,
            "How to use this tab",
            "Choose start/destination, then select a search method or leave it on Automatic. "
            "Optional closures and congestion modify the same campus graph used by the AI engine.",
            wraplength=340,
        )

        basic = self._section(c, "1 · Route request")
        locations = sorted(self.ica.graph.locations)
        self.nav_start = tk.StringVar(value="Main Gate")
        self.nav_goal = tk.StringVar(value="Innovation Hub")
        self.nav_algorithm = tk.StringVar(value=self._display_choice(NAV_ALGORITHM_CHOICES, "auto"))
        self.nav_preset = tk.StringVar(value=self._display_choice(NAV_PRESET_CHOICES, "student"))
        self._labeled_combo(basic, "Start location", self.nav_start, locations)
        self._labeled_combo(basic, "Destination location", self.nav_goal, locations)
        self._labeled_combo(basic, "Search algorithm", self.nav_algorithm, list(NAV_ALGORITHM_CHOICES), width=54)
        self._hint(basic, "A* uses a heuristic estimate; UCS uses true path cost only; BFS/DFS are useful baselines for comparison.")
        preset_combo = self._labeled_combo(basic, "User profile preset", self.nav_preset, list(NAV_PRESET_CHOICES), width=54)
        preset_combo.bind("<<ComboboxSelected>>", lambda _e: self._apply_nav_preset())

        profile = self._section(c, "2 · User access and movement")
        self.nav_role = tk.StringVar(value=self._display_choice(NAV_ROLE_CHOICES, "student"))
        self.nav_speed = tk.DoubleVar(value=1.40)
        self.nav_accessible = tk.BooleanVar(value=False)
        self.nav_emergency = tk.BooleanVar(value=False)
        self._labeled_combo(profile, "Authorization level", self.nav_role, list(NAV_ROLE_CHOICES), width=54)
        self._labeled_entry(profile, "Walking / movement speed in metres per second", self.nav_speed)
        self._hint(profile, "Typical examples: 1.05 m/s careful or wheelchair travel, 1.40 m/s average walking, 2.20 m/s emergency response.")
        ttk.Checkbutton(profile, text="Accessibility requirement — use step-free / accessible links only", variable=self.nav_accessible).pack(anchor="w", pady=(8, 2))
        ttk.Checkbutton(profile, text="Emergency permission — allow emergency-only routes", variable=self.nav_emergency).pack(anchor="w")

        nodes = self._section(c, "3 · Closed locations (select any number)")
        node_frame = tk.Frame(nodes, bg=PANEL)
        node_frame.pack(fill="x")
        self.nav_node_list = tk.Listbox(node_frame, selectmode="extended", exportselection=False, height=7, font=("Segoe UI", 9), relief="solid", bd=1)
        node_scroll = ttk.Scrollbar(node_frame, orient="vertical", command=self.nav_node_list.yview)
        self.nav_node_list.configure(yscrollcommand=node_scroll.set)
        for name in locations:
            self.nav_node_list.insert("end", name)
        self.nav_node_list.pack(side="left", fill="both", expand=True)
        node_scroll.pack(side="right", fill="y")
        ttk.Button(nodes, text="Clear closed locations", command=lambda: self.nav_node_list.selection_clear(0, "end")).pack(fill="x", pady=(6, 0))

        edges = self._section(c, "4 · Link closures and congestion")
        edge_values = [f"{a} -> {b}" for a, b in sorted(self.ica.graph.connections)]
        self.nav_edge = tk.StringVar(value=edge_values[0])
        self.nav_edge_factor = tk.DoubleVar(value=1.50)
        self.nav_bidirectional = tk.BooleanVar(value=False)
        self._labeled_combo(edges, "Campus link (direction matters)", self.nav_edge, edge_values, width=46)
        self._labeled_entry(edges, "Travel-time multiplier (1.0 = normal, 2.0 = twice as slow)", self.nav_edge_factor)
        self._hint(edges, "Examples: 1.25 = light delay, 1.50 = moderate, 2.00 = heavy, 3.00 = severe congestion.")
        ttk.Checkbutton(edges, text="Apply to reverse link too (if it exists)", variable=self.nav_bidirectional).pack(anchor="w", pady=(6, 4))
        buttons = ttk.Frame(edges, style="Panel.TFrame")
        buttons.pack(fill="x", pady=(4, 4))
        ttk.Button(buttons, text="Block", command=self._nav_add_block).pack(side="left", expand=True, fill="x", padx=(0, 3))
        ttk.Button(buttons, text="Set congestion", command=self._nav_add_congestion).pack(side="left", expand=True, fill="x", padx=(3, 0))
        self.nav_condition_tree = ttk.Treeview(edges, columns=("type", "edge", "value"), show="headings", height=5)
        for col, label, width in [("type", "Type", 75), ("edge", "Link", 210), ("value", "Value", 65)]:
            self.nav_condition_tree.heading(col, text=label)
            self.nav_condition_tree.column(col, width=width, anchor="w")
        self.nav_condition_tree.pack(fill="x", pady=(5, 4))
        ttk.Button(edges, text="Remove selected condition", command=self._nav_remove_condition).pack(fill="x")

        actions = self._section(c, "5 · Run the navigation engine")
        ttk.Button(actions, text="Find best route with these settings", style="Accent.TButton", command=self._run_nav).pack(fill="x", pady=(0, 6))
        ttk.Button(actions, text="Load required dynamic-weather demo", command=self._run_dynamic_nav).pack(fill="x", pady=(0, 6))
        ttk.Button(actions, text="Reset navigation settings", command=self._reset_nav).pack(fill="x")

        right = self._panel(n, row=0, column=1)
        ttk.Label(right, text="Campus route map", style="CardTitle.TLabel").pack(anchor="w", pady=(0, 8))
        self.map_canvas = CampusMapCanvas(right, self.ica, height=440)
        self.map_canvas.pack(fill="both", expand=True)

        details = ttk.Notebook(right)
        details.pack(fill="x", pady=(10, 0))
        summary_tab = ttk.Frame(details, style="Panel.TFrame", padding=6)
        segment_tab = ttk.Frame(details, style="Panel.TFrame", padding=6)
        details.add(summary_tab, text="Route explanation")
        details.add(segment_tab, text="Route segments")
        self.nav_summary = tk.Text(summary_tab, height=9, wrap="word", bg="#f7f9fb", fg=INK, relief="flat", font=("Segoe UI", 9), padx=10, pady=8)
        self.nav_summary.pack(fill="both", expand=True)
        cols = ("source", "target", "distance", "mode", "factor", "accessible", "congestion")
        self.nav_segment_tree = ttk.Treeview(segment_tab, columns=cols, show="headings", height=7)
        for col, label, width in [
            ("source", "From", 150), ("target", "To", 150), ("distance", "m", 55),
            ("mode", "Mode", 90), ("factor", "Time factor", 75), ("accessible", "Step-free", 70), ("congestion", "Cong.", 60),
        ]:
            self.nav_segment_tree.heading(col, text=label)
            self.nav_segment_tree.column(col, width=width, anchor="w")
        self.nav_segment_tree.pack(fill="both", expand=True)

    def _apply_nav_preset(self):
        preset = self._choice_code(self.nav_preset.get(), NAV_PRESET_CHOICES, "navigation profile preset")
        if preset == "student":
            self.nav_role.set(self._display_choice(NAV_ROLE_CHOICES, "student")); self.nav_speed.set(1.40); self.nav_accessible.set(False); self.nav_emergency.set(False)
        elif preset == "wheelchair":
            self.nav_role.set(self._display_choice(NAV_ROLE_CHOICES, "student")); self.nav_speed.set(1.05); self.nav_accessible.set(True); self.nav_emergency.set(False)
        elif preset == "emergency":
            self.nav_role.set(self._display_choice(NAV_ROLE_CHOICES, "emergency")); self.nav_speed.set(2.20); self.nav_accessible.set(False); self.nav_emergency.set(True)

    def _selected_nav_edge(self) -> Tuple[str, str]:
        text = self.nav_edge.get()
        if " -> " not in text:
            raise ValueError("Select a directed campus link.")
        source, target = text.split(" -> ", 1)
        edge = (source, target)
        if edge not in self.ica.graph.connections:
            raise ValueError(f"Unknown campus link: {text}")
        return edge

    def _edge_variants(self, edge: Tuple[str, str]) -> list[Tuple[str, str]]:
        variants = [edge]
        reverse = (edge[1], edge[0])
        if self.nav_bidirectional.get() and reverse in self.ica.graph.connections and reverse != edge:
            variants.append(reverse)
        return variants

    def _nav_add_block(self):
        try:
            for edge in self._edge_variants(self._selected_nav_edge()):
                self.nav_blocked_edges.add(edge)
                self.nav_congestion.pop(edge, None)
            self._refresh_nav_conditions()
        except Exception as exc:
            messagebox.showerror("Navigation condition", str(exc))

    def _nav_add_congestion(self):
        try:
            factor = float(self.nav_edge_factor.get())
            if factor < 1.0:
                raise ValueError("Congestion multiplier must be at least 1.0.")
            for edge in self._edge_variants(self._selected_nav_edge()):
                self.nav_congestion[edge] = factor
                self.nav_blocked_edges.discard(edge)
            self._refresh_nav_conditions()
        except Exception as exc:
            messagebox.showerror("Navigation condition", str(exc))

    def _refresh_nav_conditions(self):
        for item in self.nav_condition_tree.get_children():
            self.nav_condition_tree.delete(item)
        for edge in sorted(self.nav_blocked_edges):
            self.nav_condition_tree.insert("", "end", values=("BLOCK", f"{edge[0]} -> {edge[1]}", "closed"), tags=("block",))
        for edge, factor in sorted(self.nav_congestion.items()):
            self.nav_condition_tree.insert("", "end", values=("CONGEST", f"{edge[0]} -> {edge[1]}", f"{factor:.2f}x"), tags=("congestion",))

    def _nav_remove_condition(self):
        for item in self.nav_condition_tree.selection():
            values = self.nav_condition_tree.item(item, "values")
            if len(values) < 2:
                continue
            edge_text = values[1]
            source, target = edge_text.split(" -> ", 1)
            edge = (source, target)
            self.nav_blocked_edges.discard(edge)
            self.nav_congestion.pop(edge, None)
        self._refresh_nav_conditions()

    def _nav_blocked_nodes(self) -> Tuple[str, ...]:
        return tuple(self.nav_node_list.get(i) for i in self.nav_node_list.curselection())

    def _nav_profile_obj(self) -> UserProfile:
        speed = float(self.nav_speed.get())
        if speed <= 0:
            raise ValueError("Walking speed must be positive.")
        role = self._choice_code(self.nav_role.get(), NAV_ROLE_CHOICES, "authorization level")
        return UserProfile(
            name=f"Interactive {role} profile",
            role=role,
            speed_mps=speed,
            requires_accessible=bool(self.nav_accessible.get()),
            can_use_emergency_routes=bool(self.nav_emergency.get()),
        )

    def _run_nav(self):
        try:
            profile = self._nav_profile_obj()
            blocked_nodes = self._nav_blocked_nodes()
            out = self.ica.navigate(
                self.nav_start.get(),
                self.nav_goal.get(),
                profile=profile,
                algorithm=self._choice_code(self.nav_algorithm.get(), NAV_ALGORITHM_CHOICES, "search algorithm"),
                blocked_nodes=blocked_nodes,
                blocked_edges=self.nav_blocked_edges,
                congestion=self.nav_congestion,
                description="Interactive GUI route with editable constraints",
            )
            self.map_canvas.show_route(out.path, blocked_nodes=blocked_nodes, blocked_edges=self.nav_blocked_edges, congestion=self.nav_congestion)
            self.nav_summary.delete("1.0", "end")
            route = " -> ".join(out.path) if out.path else "No feasible route"
            self.nav_summary.insert(
                "end",
                f"{out.algorithm}\n\nRoute: {route}\n\nCost: {out.cost_minutes:.2f} min\n"
                f"Nodes expanded: {out.nodes_expanded}\nFrontier peak: {out.max_frontier}\n"
                f"Role: {profile.role}; speed={profile.speed_mps:.2f} m/s; accessible={profile.requires_accessible}; emergency={profile.can_use_emergency_routes}\n"
                f"Closed locations: {len(blocked_nodes)}; closed links: {len(self.nav_blocked_edges)}; congested links: {len(self.nav_congestion)}\n\n"
                f"{out.explanation}",
            )
            self._fill_nav_segments(out.path, profile)
            self._set_status("Navigation query completed with the editable scenario settings.")
        except Exception as exc:
            messagebox.showerror("Navigation error", str(exc))

    def _fill_nav_segments(self, path: Sequence[str], profile: UserProfile):
        for item in self.nav_segment_tree.get_children():
            self.nav_segment_tree.delete(item)
        for source, target in zip(path, path[1:]):
            edge = self.ica.graph.connections[(source, target)]
            factor = self.nav_congestion.get((source, target), 1.0)
            self.nav_segment_tree.insert(
                "", "end",
                values=(source, target, f"{edge.distance_m:.0f}", edge.mode, f"{edge.time_factor:.2f}", "yes" if edge.accessible else "no", f"{factor:.2f}x"),
            )

    def _run_dynamic_nav(self):
        self._set_status("Running probabilistic impact estimate and route replanning...")
        try:
            out = self.ica.run_dynamic_route_scenario()
            self.map_canvas.show_route(out.replanned.path, blocked_edges=out.closure)
            self.nav_summary.delete("1.0", "end")
            self.nav_summary.insert(
                "end",
                f"DYNAMIC WEATHER REPLAN\n\nBaseline: {out.baseline.cost_minutes:.2f} min\n"
                f"Replanned: {out.replanned.cost_minutes:.2f} min\nP(congestion): {out.p_congestion:.1%}\n"
                f"HMM high/critical: {out.hmm_high_risk:.1%}\nCongestion multiplier: {out.congestion_multiplier:.2f}x\n\n"
                f"Route: {' -> '.join(out.replanned.path)}\n\n{out.explanation}",
            )
            self._fill_nav_segments(out.replanned.path, self._nav_profile_obj())
            self._set_status("Dynamic route scenario completed.")
        except Exception as exc:
            messagebox.showerror("Dynamic navigation error", str(exc))

    def _reset_nav(self):
        self.nav_start.set("Main Gate"); self.nav_goal.set("Innovation Hub"); self.nav_algorithm.set(self._display_choice(NAV_ALGORITHM_CHOICES, "auto"))
        self.nav_preset.set(self._display_choice(NAV_PRESET_CHOICES, "student")); self._apply_nav_preset()
        self.nav_node_list.selection_clear(0, "end")
        self.nav_blocked_edges.clear(); self.nav_congestion.clear(); self._refresh_nav_conditions()
        self.map_canvas.show_route(())
        self.nav_summary.delete("1.0", "end")
        self._fill_nav_segments((), self._nav_profile_obj())

    # ------------------------------------------------------------------
    # Resource manager
    # ------------------------------------------------------------------
    def _build_scheduler(self) -> None:
        s = self.scheduler
        s.columnconfigure(0, weight=0)
        s.columnconfigure(1, weight=1)
        s.rowconfigure(0, weight=1)

        left_panel = self._panel(s, row=0, column=0)
        left_panel.configure(width=520)
        controls = ScrollableFrame(left_panel, width=490)
        self.sch_controls = controls
        controls.pack(fill="both", expand=True)
        c = controls.inner

        self._info_card(
            c,
            "How to use this tab",
            "Create one or more room closures or room-capacity/accessibility changes, then choose how the Constraint Satisfaction Problem (CSP) solver should search. "
            "Every technical acronym is written out in full below.",
            wraplength=355,
        )

        scenario = self._section(c, "1 · Resource availability changes")
        self.sch_room = tk.StringVar(value="LHA")
        self.sch_day = tk.StringVar(value=self._display_choice(DAY_CHOICES, "Mon"))
        self.sch_period = tk.StringVar(value=self._display_choice(PERIOD_CHOICES, 2))
        room_values = [f"{r.code} - {r.name}" for r in ROOMS]
        self.sch_room_combo = self._labeled_combo(scenario, "Room / resource", self.sch_room, room_values, width=42)
        self.sch_room_combo.set("LHA - Lecture Hall A")
        self._labeled_combo(scenario, "Day", self.sch_day, list(DAY_CHOICES), width=42)
        self._labeled_combo(scenario, "Teaching period", self.sch_period, list(PERIOD_CHOICES), width=42)
        self._hint(scenario, "A closure removes the selected room from that teaching period. ‘Close all day’ adds closures for all five periods.")
        row = ttk.Frame(scenario, style="Panel.TFrame")
        row.pack(fill="x", pady=(8, 4))
        ttk.Button(row, text="Add closure", command=self._sch_add_closure).pack(side="left", expand=True, fill="x", padx=(0, 3))
        ttk.Button(row, text="Close all day", command=self._sch_close_all_day).pack(side="left", expand=True, fill="x", padx=(3, 0))
        self.sch_closure_tree = ttk.Treeview(scenario, columns=("room", "day", "period"), show="headings", height=4)
        for col, label, width in [("room", "Room", 75), ("day", "Day", 55), ("period", "Period", 60)]:
            self.sch_closure_tree.heading(col, text=label); self.sch_closure_tree.column(col, width=width, anchor="w")
        self.sch_closure_tree.pack(fill="x", pady=(5, 4))
        ttk.Button(scenario, text="Remove selected closure", command=self._sch_remove_closure).pack(fill="x")

        override = self._section(c, "2 · Room what-if overrides")
        self.sch_override_room = tk.StringVar(value="LHA - Lecture Hall A")
        self.sch_capacity = tk.IntVar(value=100)
        self.sch_accessibility = tk.StringVar(value="unchanged")
        combo = self._labeled_combo(override, "Room to modify", self.sch_override_room, room_values, width=32)
        combo.bind("<<ComboboxSelected>>", lambda _e: self._load_room_defaults())
        self._labeled_entry(override, "Temporary room capacity (number of students)", self.sch_capacity)
        self._labeled_combo(override, "Step-free accessibility override", self.sch_accessibility, ["unchanged", "accessible", "not accessible"])
        self._hint(override, "Use this to simulate a smaller usable capacity or a temporary accessibility change without editing the source dataset.")
        ttk.Button(override, text="Apply / update room override", command=self._sch_apply_override).pack(fill="x", pady=(8, 4))
        self.sch_override_tree = ttk.Treeview(override, columns=("room", "capacity", "accessible"), show="headings", height=4)
        for col, label, width in [("room", "Room", 75), ("capacity", "Capacity", 75), ("accessible", "Accessible", 85)]:
            self.sch_override_tree.heading(col, text=label); self.sch_override_tree.column(col, width=width, anchor="w")
        self.sch_override_tree.pack(fill="x", pady=(4, 4))
        ttk.Button(override, text="Remove selected override", command=self._sch_remove_override).pack(fill="x")

        solver = self._section(c, "3 · CSP solver strategy")
        self.sch_var_order = tk.StringVar(value=self._display_choice(CSP_VARIABLE_ORDER_CHOICES, "mrv"))
        self.sch_value_order = tk.StringVar(value=self._display_choice(CSP_VALUE_ORDER_CHOICES, "static"))
        self.sch_inference = tk.StringVar(value=self._display_choice(CSP_INFERENCE_CHOICES, "fc"))
        self.sch_degree = tk.BooleanVar(value=True)
        self.sch_ac3 = tk.BooleanVar(value=False)
        self.sch_node_limit = tk.IntVar(value=25000)
        self.sch_time_limit = tk.DoubleVar(value=15.0)
        self._labeled_combo(solver, "Which session should be assigned next?", self.sch_var_order, list(CSP_VARIABLE_ORDER_CHOICES), width=68)
        ttk.Checkbutton(solver, text="MRV tie-break: use the Degree heuristic (prefer the session constraining the most others)", variable=self.sch_degree).pack(anchor="w", pady=(6, 0))
        self._labeled_combo(solver, "Which assignment should be tried first?", self.sch_value_order, list(CSP_VALUE_ORDER_CHOICES), width=68)
        self._labeled_combo(solver, "Constraint propagation during search", self.sch_inference, list(CSP_INFERENCE_CHOICES), width=68)
        self._hint(solver, "FC = Forward Checking (lighter). MAC = Maintaining Arc Consistency (stronger AC-3 propagation after each assignment). None = baseline backtracking.", wraplength=355)
        ttk.Checkbutton(solver, text="Before search: run AC-3 once to remove arc-inconsistent domain values", variable=self.sch_ac3).pack(anchor="w", pady=(6, 0))
        self._labeled_entry(solver, "Maximum search nodes before stopping", self.sch_node_limit)
        self._labeled_entry(solver, "Maximum runtime in seconds", self.sch_time_limit)

        constraints = self._section(c, "4 · Optional domain constraints")
        self._hint(constraints, "Uncheck a rule only for experiments. Core hard constraints such as room clashes, instructor clashes, room type, capacity and qualification remain enforced.", wraplength=355)
        self.sch_constraint_vars: Dict[str, tk.BooleanVar] = {}
        for name in OPTIONAL_CONSTRAINTS:
            var = tk.BooleanVar(value=True)
            self.sch_constraint_vars[name] = var
            tk.Checkbutton(constraints, text=OPTIONAL_CONSTRAINT_LABELS[name], variable=var, bg=PANEL, fg=INK, activebackground=PANEL, anchor="w", justify="left", wraplength=340, font=("Segoe UI", 8)).pack(fill="x", anchor="w", pady=2)

        actions = self._section(c, "5 · Solve / compare")
        ttk.Button(actions, text="Repair timetable with these CSP settings", style="Accent.TButton", command=self._run_conflict).pack(fill="x", pady=(0, 6))
        ttk.Button(actions, text="Use required demo conflict", command=self._load_required_conflict).pack(fill="x", pady=(0, 6))
        ttk.Button(actions, text="Reset resource settings", command=self._reset_scheduler).pack(fill="x")

        right = self._panel(s, row=0, column=1)
        top = tk.Frame(right, bg=PANEL)
        top.pack(fill="x")
        ttk.Label(top, text="Resource management workspace", style="CardTitle.TLabel").pack(side="left")
        self.sch_stats = tk.Label(top, text="Published timetable loaded", bg=PANEL, fg=MUTED, font=("Segoe UI", 9), justify="right")
        self.sch_stats.pack(side="right")

        book = ttk.Notebook(right)
        book.pack(fill="both", expand=True, pady=(10, 0))
        changes_tab = ttk.Frame(book, style="Panel.TFrame", padding=8)
        timetable_tab = ttk.Frame(book, style="Panel.TFrame", padding=8)
        rooms_tab = ttk.Frame(book, style="Panel.TFrame", padding=8)
        faculty_tab = ttk.Frame(book, style="Panel.TFrame", padding=8)
        book.add(changes_tab, text="Repair changes")
        book.add(timetable_tab, text="Full timetable")
        book.add(rooms_tab, text="Room inventory")
        book.add(faculty_tab, text="Courses & faculty")

        cols = ("session", "old", "new", "instructor")
        self.sch_tree = ttk.Treeview(changes_tab, columns=cols, show="headings", height=13)
        for col, label, width in [("session", "Session", 145), ("old", "Previous assignment", 220), ("new", "Repaired assignment", 220), ("instructor", "Instructor", 160)]:
            self.sch_tree.heading(col, text=label); self.sch_tree.column(col, width=width, anchor="w")
        self.sch_tree.pack(fill="both", expand=True)
        self.sch_explain = tk.Text(changes_tab, height=7, wrap="word", bg="#f7f9fb", fg=INK, relief="flat", font=("Segoe UI", 9), padx=10, pady=8)
        self.sch_explain.pack(fill="x", pady=(8, 0))

        tt_cols = ("session", "day", "period", "room", "instructor", "size")
        self.sch_timetable_tree = ttk.Treeview(timetable_tab, columns=tt_cols, show="headings")
        for col, label, width in [
            ("session", "Session", 150), ("day", "Day", 55), ("period", "Period", 60),
            ("room", "Room", 190), ("instructor", "Instructor", 170), ("size", "Size", 50),
        ]:
            self.sch_timetable_tree.heading(col, text=label); self.sch_timetable_tree.column(col, width=width, anchor="w")
        self.sch_timetable_tree.pack(fill="both", expand=True)
        self._fill_timetable(self.ica.baseline_timetable_rows())

        room_cols = ("code", "name", "location", "capacity", "type", "accessible", "reserved")
        self.sch_room_tree = ttk.Treeview(rooms_tab, columns=room_cols, show="headings")
        for col, label, width in [
            ("code", "Code", 55), ("name", "Room", 180), ("location", "Campus node", 160),
            ("capacity", "Cap.", 55), ("type", "Type", 110), ("accessible", "Step-free", 70), ("reserved", "Reserved slots", 150),
        ]:
            self.sch_room_tree.heading(col, text=label); self.sch_room_tree.column(col, width=width, anchor="w")
        self.sch_room_tree.pack(fill="both", expand=True)
        self._fill_room_inventory()

        faculty_book = ttk.Notebook(faculty_tab)
        faculty_book.pack(fill="both", expand=True)
        inst_tab = ttk.Frame(faculty_book, style="Panel.TFrame", padding=6)
        course_tab = ttk.Frame(faculty_book, style="Panel.TFrame", padding=6)
        group_tab = ttk.Frame(faculty_book, style="Panel.TFrame", padding=6)
        faculty_book.add(inst_tab, text="Instructors")
        faculty_book.add(course_tab, text="Courses")
        faculty_book.add(group_tab, text="Student groups")
        self._build_resource_catalogs(inst_tab, course_tab, group_tab)
        self._load_room_defaults()

    def _room_code_from_text(self, text: str) -> str:
        return text.split(" - ", 1)[0].strip()

    def _room_code(self) -> str:
        return self._room_code_from_text(self.sch_room_combo.get())

    def _sch_add_closure(self):
        try:
            closure = (self._room_code(), self._choice_code(self.sch_day.get(), DAY_CHOICES, "day"), int(self._choice_code(self.sch_period.get(), PERIOD_CHOICES, "teaching period")))
            if closure not in self.sch_closures:
                self.sch_closures.append(closure)
            self._refresh_sch_closures()
        except Exception as exc:
            messagebox.showerror("Resource closure", str(exc))

    def _sch_close_all_day(self):
        try:
            code = self._room_code()
            day = self._choice_code(self.sch_day.get(), DAY_CHOICES, "day")
            for period in range(1, 6):
                closure = (code, day, period)
                if closure not in self.sch_closures:
                    self.sch_closures.append(closure)
            self._refresh_sch_closures()
        except Exception as exc:
            messagebox.showerror("Resource closure", str(exc))

    def _refresh_sch_closures(self):
        for item in self.sch_closure_tree.get_children():
            self.sch_closure_tree.delete(item)
        for code, day, period in sorted(self.sch_closures):
            self.sch_closure_tree.insert("", "end", values=(code, day, f"P{period}"))

    def _sch_remove_closure(self):
        selected = []
        for item in self.sch_closure_tree.selection():
            values = self.sch_closure_tree.item(item, "values")
            if len(values) == 3:
                selected.append((values[0], values[1], int(str(values[2]).lstrip("P"))))
        self.sch_closures = [x for x in self.sch_closures if x not in selected]
        self._refresh_sch_closures()

    def _load_room_defaults(self):
        code = self._room_code_from_text(self.sch_override_room.get())
        room = next((r for r in ROOMS if r.code == code), None)
        if room:
            existing = self.sch_overrides.get(code, {})
            self.sch_capacity.set(int(existing.get("capacity", room.capacity)))
            if "accessible" not in existing:
                self.sch_accessibility.set("unchanged")
            else:
                self.sch_accessibility.set("accessible" if existing["accessible"] else "not accessible")

    def _sch_apply_override(self):
        try:
            code = self._room_code_from_text(self.sch_override_room.get())
            room = next(r for r in ROOMS if r.code == code)
            capacity = int(self.sch_capacity.get())
            if capacity <= 0:
                raise ValueError("Capacity must be positive.")
            values: Dict[str, object] = {"capacity": capacity}
            access_mode = self.sch_accessibility.get()
            if access_mode == "accessible":
                values["accessible"] = True
            elif access_mode == "not accessible":
                values["accessible"] = False
            elif access_mode == "unchanged" and capacity == room.capacity:
                self.sch_overrides.pop(code, None)
                self._refresh_sch_overrides(); return
            self.sch_overrides[code] = values
            self._refresh_sch_overrides()
        except Exception as exc:
            messagebox.showerror("Room override", str(exc))

    def _refresh_sch_overrides(self):
        for item in self.sch_override_tree.get_children():
            self.sch_override_tree.delete(item)
        room_map = {r.code: r for r in ROOMS}
        for code, values in sorted(self.sch_overrides.items()):
            room = room_map[code]
            cap = values.get("capacity", room.capacity)
            acc = values.get("accessible", room.accessible)
            self.sch_override_tree.insert("", "end", values=(code, cap, "yes" if acc else "no"))
        self._fill_room_inventory()

    def _sch_remove_override(self):
        for item in self.sch_override_tree.selection():
            values = self.sch_override_tree.item(item, "values")
            if values:
                self.sch_overrides.pop(values[0], None)
        self._refresh_sch_overrides()
        self._load_room_defaults()

    def _fill_timetable(self, rows: Sequence[Mapping[str, str]]):
        for item in self.sch_timetable_tree.get_children():
            self.sch_timetable_tree.delete(item)
        for row in rows:
            self.sch_timetable_tree.insert(
                "", "end",
                values=(row.get("session", ""), row.get("day", ""), row.get("period", ""), row.get("room", ""), row.get("instructor", ""), row.get("size", "")),
            )

    def _fill_room_inventory(self):
        if not hasattr(self, "sch_room_tree"):
            return
        for item in self.sch_room_tree.get_children():
            self.sch_room_tree.delete(item)
        for room in ROOMS:
            override = self.sch_overrides.get(room.code, {})
            cap = int(override.get("capacity", room.capacity))
            acc = bool(override.get("accessible", room.accessible))
            reserved = ", ".join(str(x) for x in sorted(room.reserved_slots)) or "-"
            self.sch_room_tree.insert("", "end", values=(room.code, room.name, room.campus_location, cap, room.room_type, "yes" if acc else "no", reserved))

    def _build_resource_catalogs(self, inst_tab, course_tab, group_tab):
        inst = ttk.Treeview(inst_tab, columns=("code", "name", "dept", "courses", "max", "office"), show="headings")
        for col, label, width in [("code", "Code", 55), ("name", "Instructor", 170), ("dept", "Department", 100), ("courses", "Qualified courses", 220), ("max", "Max", 45), ("office", "Office", 130)]:
            inst.heading(col, text=label); inst.column(col, width=width, anchor="w")
        for x in INSTRUCTORS:
            inst.insert("", "end", values=(x.code, x.name, x.department, ", ".join(sorted(x.qualified_courses)), x.max_sessions, x.office_location))
        inst.pack(fill="both", expand=True)

        courses = ttk.Treeview(course_tab, columns=("code", "title", "dept", "lectures", "labs", "labtype", "groups"), show="headings")
        for col, label, width in [("code", "Code", 70), ("title", "Title", 180), ("dept", "Dept", 90), ("lectures", "Lec", 45), ("labs", "Lab", 45), ("labtype", "Lab type", 110), ("groups", "Groups", 160)]:
            courses.heading(col, text=label); courses.column(col, width=width, anchor="w")
        for x in COURSES:
            courses.insert("", "end", values=(x.code, x.title, x.department, x.lecture_sessions, x.lab_sessions, x.lab_type or "-", ", ".join(x.groups)))
        courses.pack(fill="both", expand=True)

        groups = ttk.Treeview(group_tab, columns=("code", "name", "size", "accessible", "year"), show="headings")
        for col, label, width in [("code", "Code", 65), ("name", "Group", 260), ("size", "Size", 55), ("accessible", "Accessibility need", 120), ("year", "Year", 50)]:
            groups.heading(col, text=label); groups.column(col, width=width, anchor="w")
        for x in GROUPS:
            groups.insert("", "end", values=(x.code, x.name, x.size, "yes" if x.requires_accessible else "no", x.year))
        groups.pack(fill="both", expand=True)

    def _run_conflict(self):
        self._set_status("Repairing timetable with the configured CSP strategy...")
        try:
            enabled = [name for name, var in self.sch_constraint_vars.items() if var.get()]
            out = self.ica.repair_resource_conflicts(
                tuple(self.sch_closures),
                room_overrides=self.sch_overrides,
                variable_order=self._choice_code(self.sch_var_order.get(), CSP_VARIABLE_ORDER_CHOICES, "variable-ordering strategy"),
                degree_tiebreak=self.sch_degree.get(),
                value_order=self._choice_code(self.sch_value_order.get(), CSP_VALUE_ORDER_CHOICES, "value-ordering strategy"),
                inference=self._choice_code(self.sch_inference.get(), CSP_INFERENCE_CHOICES, "constraint-propagation strategy"),
                ac3_preprocess=self.sch_ac3.get(),
                enabled_constraints=enabled,
                node_limit=int(self.sch_node_limit.get()),
                time_limit_s=float(self.sch_time_limit.get()),
                export_path=self.ica.project_root / "results" / "gui_repaired_timetable.csv",
            )
            for item in self.sch_tree.get_children():
                self.sch_tree.delete(item)
            for ch in out.changed_sessions:
                self.sch_tree.insert("", "end", values=(ch.session, f"{ch.old_slot} / {ch.old_room}", f"{ch.new_slot} / {ch.new_room}", ch.instructor))
            quality = "n/a" if out.quality_score != out.quality_score else f"{out.quality_score:.1f}"
            self.sch_stats.configure(
                text=f"Solved: {out.solved}   Runtime: {out.runtime_ms:.1f} ms   Nodes: {out.nodes_explored}\n"
                     f"Violations: {out.hard_violations}   Changed: {len(out.changed_sessions)}   Quality: {quality}"
            )
            self.sch_explain.delete("1.0", "end")
            self.sch_explain.insert(
                "end",
                f"Scenario: {out.conflict}\nSolver: {out.solver_config}\nEnabled constraints: {', '.join(out.enabled_constraints)}\n"
                f"Directly affected sessions: {', '.join(out.affected_sessions) if out.affected_sessions else 'none'}\n\n{out.explanation}",
            )
            self._fill_timetable(out.timetable_rows)
            self._set_status("Resource scenario solved." if out.solved else "No schedule found within the selected budgets.")
        except Exception as exc:
            messagebox.showerror("Scheduling error", str(exc))
            self._set_status("Resource manager error - check the scenario and solver settings.")

    def _load_required_conflict(self):
        self.sch_closures = [("LHA", "Mon", 2)]
        self.sch_overrides.clear()
        self.sch_room_combo.set("LHA - Lecture Hall A"); self.sch_day.set(self._display_choice(DAY_CHOICES, "Mon")); self.sch_period.set(self._display_choice(PERIOD_CHOICES, 2))
        self.sch_var_order.set(self._display_choice(CSP_VARIABLE_ORDER_CHOICES, "mrv")); self.sch_value_order.set(self._display_choice(CSP_VALUE_ORDER_CHOICES, "static")); self.sch_inference.set(self._display_choice(CSP_INFERENCE_CHOICES, "fc")); self.sch_degree.set(True); self.sch_ac3.set(False)
        for var in self.sch_constraint_vars.values(): var.set(True)
        self._refresh_sch_closures(); self._refresh_sch_overrides(); self._run_conflict()

    def _reset_scheduler(self):
        self.sch_closures.clear(); self.sch_overrides.clear(); self._refresh_sch_closures(); self._refresh_sch_overrides()
        self.sch_room_combo.set("LHA - Lecture Hall A"); self.sch_day.set(self._display_choice(DAY_CHOICES, "Mon")); self.sch_period.set(self._display_choice(PERIOD_CHOICES, 2))
        self.sch_var_order.set(self._display_choice(CSP_VARIABLE_ORDER_CHOICES, "mrv")); self.sch_value_order.set(self._display_choice(CSP_VALUE_ORDER_CHOICES, "static")); self.sch_inference.set(self._display_choice(CSP_INFERENCE_CHOICES, "fc")); self.sch_degree.set(True); self.sch_ac3.set(False)
        self.sch_node_limit.set(25000); self.sch_time_limit.set(15.0)
        for var in self.sch_constraint_vars.values(): var.set(True)
        self._fill_timetable(self.ica.baseline_timetable_rows())
        for item in self.sch_tree.get_children(): self.sch_tree.delete(item)
        self.sch_explain.delete("1.0", "end")
        self.sch_stats.configure(text="Published timetable loaded")
        self._load_room_defaults()

    # ------------------------------------------------------------------
    # Trust + decision laboratory
    # ------------------------------------------------------------------
    def _build_reasoning(self) -> None:
        r = self.reasoning
        r.columnconfigure(0, weight=0)
        r.columnconfigure(1, weight=1)
        r.rowconfigure(0, weight=1)

        left_panel = self._panel(r, row=0, column=0)
        left_panel.configure(width=540)
        controls = ScrollableFrame(left_panel, width=510)
        self.dec_controls = controls
        controls.pack(fill="both", expand=True)
        c = controls.inner

        self._info_card(
            c,
            "How to use this tab",
            "Set what is known, unknown or automatically derived from the timetable. The Bayesian Network estimates uncertain conditions, the HMM tracks hidden occupancy over time, and the MDP recommends the long-term action.",
            wraplength=365,
        )

        context = self._section(c, "1 · Timetable context and Bayesian evidence")
        self.dec_day = tk.StringVar(value=self._display_choice(DAY_CHOICES, "Tue"))
        self.dec_period = tk.StringVar(value=self._display_choice(TRUST_PERIOD_CHOICES, "P1"))
        self.dec_rain = tk.StringVar(value=self._display_choice(EVIDENCE_CHOICES, "false"))
        self.dec_reading = tk.StringVar(value=self._display_choice(EVIDENCE_CHOICES, "true"))
        self.dec_sensor = tk.StringVar(value=self._display_choice(EVIDENCE_CHOICES, "true"))
        self.dec_network = tk.StringVar(value=self._display_choice(EVIDENCE_CHOICES, "false"))
        self.dec_peak = tk.StringVar(value=self._display_choice(CONTEXT_EVIDENCE_CHOICES, "context"))
        self.dec_load = tk.StringVar(value=self._display_choice(CONTEXT_EVIDENCE_CHOICES, "context"))
        self._labeled_combo(context, "Day", self.dec_day, list(DAY_CHOICES), width=58)
        self._labeled_combo(context, "Teaching period", self.dec_period, list(TRUST_PERIOD_CHOICES), width=58)
        self._hint(context, "For evidence controls: Unknown means the variable is not forced; TRUE/FALSE means the model conditions on that observation.", wraplength=365)
        self._labeled_combo(context, "Weather evidence — rain / severe weather", self.dec_rain, list(EVIDENCE_CHOICES), width=72)
        self._labeled_combo(context, "Occupancy sensor evidence — high reading", self.dec_reading, list(EVIDENCE_CHOICES), width=72)
        self._labeled_combo(context, "Sensor-health evidence — sensor fault", self.dec_sensor, list(EVIDENCE_CHOICES), width=72)
        self._labeled_combo(context, "Network-health evidence — network degraded", self.dec_network, list(EVIDENCE_CHOICES), width=72)
        self._labeled_combo(context, "Peak-period variable", self.dec_peak, list(CONTEXT_EVIDENCE_CHOICES), width=72)
        self._labeled_combo(context, "Scheduled-load variable", self.dec_load, list(CONTEXT_EVIDENCE_CHOICES), width=72)

        priors = self._section(c, "2 · Bayesian Network prior probabilities")
        self.dec_prior_rain = tk.DoubleVar(value=0.20)
        self.dec_prior_peak = tk.DoubleVar(value=0.32)
        self.dec_prior_load = tk.DoubleVar(value=0.28)
        self.dec_prior_fault = tk.DoubleVar(value=0.09)
        self._labeled_entry(priors, "Prior P(Rain = TRUE)  [0 to 1]", self.dec_prior_rain)
        self._labeled_entry(priors, "Prior P(Peak period = TRUE)  [0 to 1]", self.dec_prior_peak)
        self._labeled_entry(priors, "Prior P(High scheduled load = TRUE)  [0 to 1]", self.dec_prior_load)
        self._labeled_entry(priors, "Prior P(Sensor fault = TRUE)  [0 to 1]", self.dec_prior_fault)
        self._hint(priors, "These are baseline beliefs used only when the corresponding root variable is not supplied as evidence.", wraplength=365)

        hmm = self._section(c, "3 · Hidden Markov Model (HMM) occupancy tracking")
        self.dec_sensor_quality = tk.DoubleVar(value=0.90)
        self.dec_use_context_initial = tk.BooleanVar(value=True)
        self.dec_init_low = tk.DoubleVar(value=0.25)
        self.dec_init_moderate = tk.DoubleVar(value=0.38)
        self.dec_init_high = tk.DoubleVar(value=0.27)
        self.dec_init_critical = tk.DoubleVar(value=0.10)
        self.dec_obs = tk.StringVar(value="Quiet, Quiet, Busy")
        self.dec_obs_symbol = tk.StringVar(value=self._display_choice(HMM_OBSERVATION_CHOICES, "Busy"))
        self._labeled_entry(hmm, "Observation / sensor quality  [0 = uninformative, 1 = calibrated model]", self.dec_sensor_quality)
        self._hint(hmm, "Lower quality blends the HMM emission model toward an uninformative sensor; higher quality trusts the calibrated observation model more.", wraplength=365)
        ttk.Checkbutton(hmm, text="Initial occupancy belief: derive automatically from timetable context", variable=self.dec_use_context_initial, command=self._toggle_hmm_initial_fields).pack(anchor="w", pady=(7, 2))
        ttk.Label(hmm, text="Manual initial belief weights (used only when automatic context is OFF)", style="Section.TLabel").pack(anchor="w", pady=(8, 0))
        self.hmm_initial_entries = []
        for label, var in [("Low occupancy weight", self.dec_init_low), ("Moderate occupancy weight", self.dec_init_moderate), ("High occupancy weight", self.dec_init_high), ("Critical occupancy weight", self.dec_init_critical)]:
            self.hmm_initial_entries.append(self._labeled_entry(hmm, label, var))
        self._labeled_entry(hmm, "Observation sequence (comma-separated model symbols)", self.dec_obs)
        self._hint(hmm, "Quiet = low activity; Busy = elevated activity; Overloaded = very high activity. Add observations in time order.", wraplength=365)
        self._labeled_combo(hmm, "Observation to append", self.dec_obs_symbol, list(HMM_OBSERVATION_CHOICES), width=58)
        row = ttk.Frame(hmm, style="Panel.TFrame")
        row.pack(fill="x", pady=(5, 0))
        ttk.Button(row, text="Append observation", command=self._append_hmm_observation).pack(side="left", expand=True, fill="x", padx=(0, 3))
        ttk.Button(row, text="Clear sequence", command=lambda: self.dec_obs.set("")).pack(side="left", expand=True, fill="x", padx=(3, 0))
        self._toggle_hmm_initial_fields()

        mdp = self._section(c, "4 · Markov Decision Process (MDP) preferences")
        self.dec_reward = tk.StringVar(value=self._display_choice(REWARD_PROFILE_CHOICES, "balanced"))
        self.dec_discount = tk.DoubleVar(value=0.94)
        self.dec_tolerance = tk.DoubleVar(value=1e-9)
        self.dec_custom_disruption = tk.DoubleVar(value=-38.0)
        self.dec_custom_stabilised = tk.DoubleVar(value=14.0)
        self.dec_custom_action_cost = tk.DoubleVar(value=1.0)
        self.dec_custom_unnecessary = tk.DoubleVar(value=1.0)
        reward_combo = self._labeled_combo(mdp, "Operational reward profile", self.dec_reward, list(REWARD_PROFILE_CHOICES), width=72)
        reward_combo.bind("<<ComboboxSelected>>", lambda _e: self._toggle_reward_fields())
        self._labeled_entry(mdp, "Discount factor γ  [0 <= γ < 1; higher = care more about future outcomes]", self.dec_discount)
        self._labeled_entry(mdp, "Value-iteration convergence tolerance  [smaller = more precise]", self.dec_tolerance)
        ttk.Label(mdp, text="Custom reward values (enabled only for Custom profile)", style="Section.TLabel").pack(anchor="w", pady=(10, 0))
        self.reward_custom_entries = []
        self.reward_custom_entries.append(self._labeled_entry(mdp, "Penalty when the system ends in disruption", self.dec_custom_disruption))
        self.reward_custom_entries.append(self._labeled_entry(mdp, "Reward when conditions become stabilised", self.dec_custom_stabilised))
        self.reward_custom_entries.append(self._labeled_entry(mdp, "Multiplier applied to intervention/action costs", self.dec_custom_action_cost))
        self.reward_custom_entries.append(self._labeled_entry(mdp, "Multiplier penalising unnecessary intervention", self.dec_custom_unnecessary))
        self._toggle_reward_fields()

        actions = self._section(c, "5 · Run trust-aware reasoning")
        ttk.Button(actions, text="Estimate uncertainty and recommend an action", style="Accent.TButton", command=self._run_decision).pack(fill="x", pady=(0, 6))
        ttk.Button(actions, text="Load required trust-aware demo", command=self._load_required_decision).pack(fill="x", pady=(0, 6))
        ttk.Button(actions, text="Reset trust settings", command=self._reset_decision).pack(fill="x")

        right = self._panel(r, row=0, column=1)
        top = tk.Frame(right, bg=PANEL)
        top.pack(fill="x")
        ttk.Label(top, text="Probabilistic reasoning and policy inspection", style="CardTitle.TLabel").pack(side="left")
        self.action_badge = tk.Label(top, text="NO DECISION", bg="#e8edf2", fg=MUTED, font=("Segoe UI", 10, "bold"), padx=10, pady=6)
        self.action_badge.pack(side="right")

        book = ttk.Notebook(right)
        book.pack(fill="both", expand=True, pady=(10, 0))
        summary_tab = ttk.Frame(book, style="Panel.TFrame", padding=8)
        bn_tab = ttk.Frame(book, style="Panel.TFrame", padding=8)
        hmm_tab = ttk.Frame(book, style="Panel.TFrame", padding=8)
        mdp_tab = ttk.Frame(book, style="Panel.TFrame", padding=8)
        book.add(summary_tab, text="Decision summary")
        book.add(bn_tab, text="Bayesian posteriors")
        book.add(hmm_tab, text="HMM trace")
        book.add(mdp_tab, text="MDP policy / Q-values")

        self.prob_bars = ProbabilityBars(summary_tab)
        self.prob_bars.pack(fill="x", pady=(0, 6))
        self.dec_explain = tk.Text(summary_tab, wrap="word", bg="#f7f9fb", fg=INK, relief="flat", font=("Segoe UI", 10), padx=12, pady=10)
        self.dec_explain.pack(fill="both", expand=True)

        self.bn_tree = ttk.Treeview(bn_tab, columns=("variable", "meaning", "evidence", "posterior"), show="headings")
        for col, label, width in [("variable", "Variable", 145), ("meaning", "Meaning", 330), ("evidence", "Evidence", 80), ("posterior", "P(True|e)", 90)]:
            self.bn_tree.heading(col, text=label); self.bn_tree.column(col, width=width, anchor="w")
        self.bn_tree.pack(fill="both", expand=True)

        self.hmm_tree = ttk.Treeview(hmm_tab, columns=("step", "obs", "low", "moderate", "high", "critical"), show="headings")
        for col, label, width in [("step", "Step", 60), ("obs", "Observation", 100), ("low", "Low", 85), ("moderate", "Moderate", 85), ("high", "High", 85), ("critical", "Critical", 85)]:
            self.hmm_tree.heading(col, text=label); self.hmm_tree.column(col, width=width, anchor="w")
        self.hmm_tree.pack(fill="both", expand=True)

        mdp_split = ttk.Panedwindow(mdp_tab, orient="vertical")
        mdp_split.pack(fill="both", expand=True)
        policy_frame = ttk.Frame(mdp_split, style="Panel.TFrame")
        q_frame = ttk.Frame(mdp_split, style="Panel.TFrame")
        mdp_split.add(policy_frame, weight=3); mdp_split.add(q_frame, weight=2)
        ttk.Label(policy_frame, text="Value-iteration policy for all operational states", style="Section.TLabel").pack(anchor="w", pady=(0, 4))
        self.mdp_policy_tree = ttk.Treeview(policy_frame, columns=("state", "utility", "action"), show="headings", height=7)
        for col, label, width in [("state", "State", 180), ("utility", "Utility", 110), ("action", "Optimal action — meaning", 360)]:
            self.mdp_policy_tree.heading(col, text=label); self.mdp_policy_tree.column(col, width=width, anchor="w")
        self.mdp_policy_tree.pack(fill="both", expand=True)
        ttk.Label(q_frame, text="Action values for current state", style="Section.TLabel").pack(anchor="w", pady=(8, 4))
        self.mdp_q_tree = ttk.Treeview(q_frame, columns=("action", "q"), show="headings", height=6)
        self.mdp_q_tree.heading("action", text="Action — meaning"); self.mdp_q_tree.column("action", width=360, anchor="w")
        self.mdp_q_tree.heading("q", text="Q-value"); self.mdp_q_tree.column("q", width=120, anchor="w")
        self.mdp_q_tree.pack(fill="both", expand=True)

    def _toggle_hmm_initial_fields(self):
        state = "disabled" if self.dec_use_context_initial.get() else "normal"
        for entry in getattr(self, "hmm_initial_entries", []):
            entry.configure(state=state)

    def _toggle_reward_fields(self):
        try:
            code = self._choice_code(self.dec_reward.get(), REWARD_PROFILE_CHOICES, "reward profile")
        except ValueError:
            code = "balanced"
        state = "normal" if code == "custom" else "disabled"
        for entry in getattr(self, "reward_custom_entries", []):
            entry.configure(state=state)

    @staticmethod
    def _tri_bool(value: str) -> Optional[bool]:
        value = value.lower().strip()
        if value == "unknown":
            return None
        if value == "true":
            return True
        if value == "false":
            return False
        raise ValueError(f"Expected unknown/false/true, got {value!r}")

    @staticmethod
    def _context_mode(value: str) -> Tuple[bool, Optional[bool]]:
        value = value.lower().strip()
        if value == "context":
            return True, None
        if value == "unknown":
            return False, None
        if value == "true":
            return True, True
        if value == "false":
            return True, False
        raise ValueError(f"Unknown context mode {value!r}")

    def _append_hmm_observation(self):
        current = [x.strip() for x in self.dec_obs.get().split(",") if x.strip()]
        current.append(self._choice_code(self.dec_obs_symbol.get(), HMM_OBSERVATION_CHOICES, "HMM observation"))
        self.dec_obs.set(", ".join(current))

    def _decision_reward_profile(self):
        key = self._choice_code(self.dec_reward.get(), REWARD_PROFILE_CHOICES, "reward profile")
        if key != "custom":
            return key
        return RewardProfile(
            "Custom GUI profile",
            disruption_penalty=float(self.dec_custom_disruption.get()),
            stabilised_reward=float(self.dec_custom_stabilised.get()),
            action_cost_multiplier=float(self.dec_custom_action_cost.get()),
            unnecessary_action_multiplier=float(self.dec_custom_unnecessary.get()),
        )

    def _run_decision(self):
        self._set_status("Updating Bayesian and HMM beliefs, then solving the configured MDP...")
        try:
            observations = tuple(x.strip() for x in self.dec_obs.get().split(",") if x.strip())
            for obs in observations:
                if obs not in {"Quiet", "Busy", "Overloaded"}:
                    raise ValueError(f"Unknown HMM observation {obs!r}; use Quiet, Busy or Overloaded.")
            observe_peak, peak_override = self._context_mode(self._choice_code(self.dec_peak.get(), CONTEXT_EVIDENCE_CHOICES, "peak-period evidence mode"))
            observe_load, load_override = self._context_mode(self._choice_code(self.dec_load.get(), CONTEXT_EVIDENCE_CHOICES, "scheduled-load evidence mode"))
            priors = {
                "p_rain": float(self.dec_prior_rain.get()),
                "p_peak_period": float(self.dec_prior_peak.get()),
                "p_high_scheduled_load": float(self.dec_prior_load.get()),
                "p_sensor_fault": float(self.dec_prior_fault.get()),
            }
            initial = None
            if not self.dec_use_context_initial.get():
                initial = {
                    "Low": float(self.dec_init_low.get()),
                    "Moderate": float(self.dec_init_moderate.get()),
                    "High": float(self.dec_init_high.get()),
                    "Critical": float(self.dec_init_critical.get()),
                }
            out = self.ica.reason_and_recommend(
                self._choice_code(self.dec_day.get(), DAY_CHOICES, "day"),
                self._choice_code(self.dec_period.get(), TRUST_PERIOD_CHOICES, "teaching period"),
                rain=self._tri_bool(self._choice_code(self.dec_rain.get(), EVIDENCE_CHOICES, "weather evidence")),
                high_sensor_reading=self._tri_bool(self._choice_code(self.dec_reading.get(), EVIDENCE_CHOICES, "occupancy sensor evidence")),
                sensor_fault=self._tri_bool(self._choice_code(self.dec_sensor.get(), EVIDENCE_CHOICES, "sensor-health evidence")),
                network_degraded=self._tri_bool(self._choice_code(self.dec_network.get(), EVIDENCE_CHOICES, "network-health evidence")),
                peak_period=peak_override,
                high_scheduled_load=load_override,
                observe_peak_period=observe_peak,
                observe_scheduled_load=observe_load,
                sensor_quality=float(self.dec_sensor_quality.get()),
                hmm_initial=initial,
                priors=priors,
                observations=observations,
                reward_profile=self._decision_reward_profile(),
                mdp_discount=float(self.dec_discount.get()),
                value_tolerance=float(self.dec_tolerance.get()),
            )
            vals = {
                "High occupancy": out.p_high_occupancy,
                "Congestion": out.p_congestion,
                "Disruption": out.p_disruption,
                "Sensor fault": out.p_sensor_fault,
                "HMM high/critical": out.hmm_high_risk,
            }
            self.prob_bars.set_values(vals)
            bg = GOOD if out.action == "MONITOR" else WARN if out.action == "VERIFY" else DANGER
            self.action_badge.configure(text=f"{MDP_ACTION_LABELS.get(out.action, out.action)}  |  State: {out.mdp_state}", bg=bg, fg="white")
            self.dec_explain.delete("1.0", "end")
            evidence_text = ", ".join(f"{k}={v}" for k, v in out.evidence.items()) or "none"
            self.dec_explain.insert(
                "end",
                f"Slot: {out.slot}\nScheduled enrolment: {out.scheduled_enrolment} across {out.session_count} sessions\n"
                f"Risk score: {out.risk_score:.3f}\nEvidence trust: {'HIGH' if out.high_trust else 'LOW'}\n"
                f"Sensor quality: {out.sensor_quality:.2f}\nReward profile: {out.reward_profile}; discount={out.mdp_discount:.2f}\n"
                f"Value Iteration: {out.mdp_iterations} iterations, residual={out.mdp_residual:.3g}, current utility={out.mdp_utility:.3f}\n"
                f"Evidence: {evidence_text}\n\nFinal HMM belief:\n"
                + "\n".join(f"  {k}: {v:.1%}" for k, v in out.hmm_belief.items())
                + f"\n\nExplanation:\n{out.explanation}",
            )
            self._fill_bn_table(out)
            self._fill_hmm_table(out)
            self._fill_mdp_tables(out)
            self._set_status("Decision-support recommendation completed with full model inspection data.")
        except Exception as exc:
            messagebox.showerror("Reasoning error", str(exc))
            self._set_status("Trust/decision error - check probabilities, evidence and HMM inputs.")

    def _fill_bn_table(self, out):
        for item in self.bn_tree.get_children(): self.bn_tree.delete(item)
        for variable, posterior in out.bn_posteriors.items():
            ev = "-" if variable not in out.evidence else str(out.evidence[variable])
            self.bn_tree.insert("", "end", values=(variable, BN_VARIABLE_LABELS.get(variable, variable), ev, f"{posterior:.3%}"))

    def _fill_hmm_table(self, out):
        for item in self.hmm_tree.get_children(): self.hmm_tree.delete(item)
        initial = out.hmm_initial
        self.hmm_tree.insert("", "end", values=("0", "initial", f"{initial['Low']:.2%}", f"{initial['Moderate']:.2%}", f"{initial['High']:.2%}", f"{initial['Critical']:.2%}"))
        for idx, belief in enumerate(out.hmm_trace, start=1):
            obs = out.observations[idx - 1]
            self.hmm_tree.insert("", "end", values=(idx, obs, f"{belief['Low']:.2%}", f"{belief['Moderate']:.2%}", f"{belief['High']:.2%}", f"{belief['Critical']:.2%}"))

    def _fill_mdp_tables(self, out):
        for item in self.mdp_policy_tree.get_children(): self.mdp_policy_tree.delete(item)
        for state, action in sorted(out.mdp_policy.items()):
            utility = out.mdp_utilities.get(state, float("nan"))
            self.mdp_policy_tree.insert("", "end", values=(state, f"{utility:.3f}", MDP_ACTION_LABELS.get(action, action)))
        for item in self.mdp_q_tree.get_children(): self.mdp_q_tree.delete(item)
        for action, q in sorted(out.action_values.items(), key=lambda item: item[1], reverse=True):
            self.mdp_q_tree.insert("", "end", values=(MDP_ACTION_LABELS.get(action, action), f"{q:.4f}"))

    def _load_required_decision(self):
        self.dec_day.set(self._display_choice(DAY_CHOICES, "Tue")); self.dec_period.set(self._display_choice(TRUST_PERIOD_CHOICES, "P1"))
        self.dec_rain.set(self._display_choice(EVIDENCE_CHOICES, "false")); self.dec_reading.set(self._display_choice(EVIDENCE_CHOICES, "true")); self.dec_sensor.set(self._display_choice(EVIDENCE_CHOICES, "true")); self.dec_network.set(self._display_choice(EVIDENCE_CHOICES, "false"))
        self.dec_peak.set(self._display_choice(CONTEXT_EVIDENCE_CHOICES, "context")); self.dec_load.set(self._display_choice(CONTEXT_EVIDENCE_CHOICES, "context"))
        self.dec_obs.set("Quiet, Quiet, Busy"); self.dec_sensor_quality.set(0.90); self.dec_use_context_initial.set(True); self._toggle_hmm_initial_fields()
        self.dec_reward.set(self._display_choice(REWARD_PROFILE_CHOICES, "balanced")); self._toggle_reward_fields(); self.dec_discount.set(0.94); self._run_decision()

    def _reset_decision(self):
        self.dec_day.set(self._display_choice(DAY_CHOICES, "Tue")); self.dec_period.set(self._display_choice(TRUST_PERIOD_CHOICES, "P1")); self.dec_rain.set(self._display_choice(EVIDENCE_CHOICES, "false")); self.dec_reading.set(self._display_choice(EVIDENCE_CHOICES, "true"))
        self.dec_sensor.set(self._display_choice(EVIDENCE_CHOICES, "unknown")); self.dec_network.set(self._display_choice(EVIDENCE_CHOICES, "unknown")); self.dec_peak.set(self._display_choice(CONTEXT_EVIDENCE_CHOICES, "context")); self.dec_load.set(self._display_choice(CONTEXT_EVIDENCE_CHOICES, "context"))
        self.dec_prior_rain.set(0.20); self.dec_prior_peak.set(0.32); self.dec_prior_load.set(0.28); self.dec_prior_fault.set(0.09)
        self.dec_sensor_quality.set(0.90); self.dec_use_context_initial.set(True); self._toggle_hmm_initial_fields()
        self.dec_init_low.set(0.25); self.dec_init_moderate.set(0.38); self.dec_init_high.set(0.27); self.dec_init_critical.set(0.10)
        self.dec_obs.set("Quiet, Quiet, Busy"); self.dec_obs_symbol.set(self._display_choice(HMM_OBSERVATION_CHOICES, "Busy")); self.dec_reward.set(self._display_choice(REWARD_PROFILE_CHOICES, "balanced")); self._toggle_reward_fields(); self.dec_discount.set(0.94); self.dec_tolerance.set(1e-9)
        self.action_badge.configure(text="NO DECISION", bg="#e8edf2", fg=MUTED)
        self.prob_bars.set_values({}); self.dec_explain.delete("1.0", "end")
        for tree in (self.bn_tree, self.hmm_tree, self.mdp_policy_tree, self.mdp_q_tree):
            for item in tree.get_children(): tree.delete(item)

    # ------------------------------------------------------------------
    # Integrated required demo
    # ------------------------------------------------------------------
    def _build_demo(self) -> None:
        d = self.demo
        d.columnconfigure(0, weight=1)
        d.rowconfigure(1, weight=1)
        top = self._panel(d, row=0, column=0)
        ttk.Label(top, text="One-click viva demonstration", style="CardTitle.TLabel").pack(side="left")
        ttk.Button(top, text="Run all required scenarios", style="Accent.TButton", command=self._run_all_demo).pack(side="right")
        body = self._panel(d, row=1, column=0)
        self.demo_text = tk.Text(body, wrap="word", bg="#0f1720", fg="#e8eef3", insertbackground="white", relief="flat", font=("Consolas", 10), padx=14, pady=14)
        self.demo_text.pack(fill="both", expand=True)
        self._append_demo("Ready. Use the three laboratory tabs for free-form experiments, or run the required three-part scenario here.\n")

    def _dashboard_route(self):
        self.notebook.select(self.navigation); self._run_dynamic_nav()

    def _dashboard_conflict(self):
        self.notebook.select(self.scheduler); self._load_required_conflict()

    def _dashboard_decision(self):
        self.notebook.select(self.reasoning); self._load_required_decision()

    def _append_demo(self, text):
        self.demo_text.insert("end", text); self.demo_text.see("end"); self.update_idletasks()

    def _run_all_demo(self):
        self.demo_text.delete("1.0", "end")
        self._set_status("Running complete integrated demo...")
        try:
            route = self.ica.run_dynamic_route_scenario()
            self._append_demo("SCENARIO 1 - DYNAMIC ROUTE PLANNING\n")
            self._append_demo(f"  P(congestion): {route.p_congestion:.1%}; HMM High/Critical: {route.hmm_high_risk:.1%}\n")
            self._append_demo(f"  Baseline : {' -> '.join(route.baseline.path)} ({route.baseline.cost_minutes:.2f} min)\n")
            self._append_demo(f"  Replanned: {' -> '.join(route.replanned.path)} ({route.replanned.cost_minutes:.2f} min)\n  WHY: {route.explanation}\n\n")

            conflict = self.ica.repair_room_conflict(export_path=self.ica.project_root / "results" / "resource_conflict_repaired_timetable.csv")
            self._append_demo("SCENARIO 2 - RESOURCE CONFLICT RESOLUTION\n")
            self._append_demo(f"  {conflict.conflict}; affected={', '.join(conflict.affected_sessions)}\n")
            self._append_demo(f"  solved={conflict.solved}; runtime={conflict.runtime_ms:.1f} ms; violations={conflict.hard_violations}\n")
            for ch in conflict.changed_sessions:
                self._append_demo(f"  {ch.session}: {ch.old_room} -> {ch.new_room} at {ch.new_slot}\n")
            self._append_demo(f"  WHY: {conflict.explanation}\n\n")

            decision = self.ica.run_uncertainty_scenario()
            self._append_demo("SCENARIO 3 - DECISION SUPPORT UNDER UNCERTAINTY\n")
            self._append_demo(f"  BN sensor-fault posterior={decision.p_sensor_fault:.1%}; HMM High/Critical={decision.hmm_high_risk:.1%}\n")
            self._append_demo(f"  MDP state={decision.mdp_state}; risk={decision.risk_score:.2f}; ACTION={decision.action}\n")
            self._append_demo(f"  WHY: {decision.explanation}\n\nALL REQUIRED SCENARIOS COMPLETED SUCCESSFULLY.\n")
            self._set_status("Complete integrated demo finished successfully.")
        except Exception as exc:
            self._append_demo(f"\nERROR: {exc}\n")
            self._set_status("Demo encountered an error.")


def main() -> int:
    app = ICAApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
