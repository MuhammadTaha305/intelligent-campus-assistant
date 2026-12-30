"""Publication-quality figures for the final integrated project report."""

from __future__ import annotations

import csv
from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from .core import IntegratedCampusAssistant


COLORS = {
    "nav": "#1f77b4",
    "sched": "#2ca02c",
    "prob": "#9467bd",
    "mdp": "#d97706",
    "ink": "#1f2937",
    "muted": "#64748b",
    "line": "#cbd5e1",
    "danger": "#b91c1c",
    "soft": "#f8fafc",
}


def _rows(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def architecture(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 7.4))
    ax.set_xlim(0, 13); ax.set_ylim(0, 8); ax.axis("off")
    ax.text(6.5, 7.55, "Final Intelligent Campus Assistant - Integrated Architecture", ha="center", fontsize=18, weight="bold", color=COLORS["ink"])

    boxes = [
        (0.6, 4.65, 2.6, 1.35, "Navigation Engine", "BFS / DFS / UCS / A*\n41-location directed graph", COLORS["nav"]),
        (3.55, 4.65, 2.6, 1.35, "Resource Manager", "CSP + MRV / LCV / FC / AC-3\n39-session timetable", COLORS["sched"]),
        (6.5, 4.65, 2.6, 1.35, "Probabilistic Reasoning", "12-variable Bayesian Network\n4-state occupancy HMM", COLORS["prob"]),
        (9.45, 4.65, 2.6, 1.35, "Decision Support", "Trust-aware MDP\nValue Iteration policy", COLORS["mdp"]),
    ]
    for x,y,w,h,title,body,color in boxes:
        patch=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.04,rounding_size=0.08",facecolor="white",edgecolor=color,linewidth=2)
        ax.add_patch(patch)
        ax.text(x+w/2,y+h-0.35,title,ha="center",va="center",fontsize=12,weight="bold",color=color)
        ax.text(x+w/2,y+0.48,body,ha="center",va="center",fontsize=9,color=COLORS["ink"])

    for x1,x2 in [(3.2,3.55),(6.15,6.5),(9.1,9.45)]:
        ax.annotate("",xy=(x2,5.33),xytext=(x1,5.33),arrowprops=dict(arrowstyle="->",lw=2,color=COLORS["muted"]))
    ax.annotate("walking-time constraints",xy=(4.85,4.58),xytext=(2.1,3.62),ha="center",fontsize=9,color=COLORS["muted"],arrowprops=dict(arrowstyle="->",color=COLORS["muted"],lw=1.4))
    ax.annotate("route / room / shuttle actions",xy=(10.75,4.58),xytext=(10.75,3.55),ha="center",fontsize=9,color=COLORS["muted"],arrowprops=dict(arrowstyle="->",color=COLORS["muted"],lw=1.4))

    data=FancyBboxPatch((1.4,2.15),10.2,1.15,boxstyle="round,pad=0.05,rounding_size=0.08",facecolor="#eef5f9",edgecolor=COLORS["line"],linewidth=1.5)
    ax.add_patch(data)
    ax.text(6.5,2.88,"Shared Campus Context",ha="center",fontsize=12,weight="bold",color=COLORS["ink"])
    ax.text(6.5,2.48,"campus graph + user profiles + dynamic closures + timetable + sensor evidence + explanation trace",ha="center",fontsize=10,color=COLORS["muted"])
    for x in (1.9,4.85,7.8,10.75):
        ax.annotate("",xy=(x,4.63),xytext=(x,3.3),arrowprops=dict(arrowstyle="<->",lw=1.4,color=COLORS["muted"]))

    ui=FancyBboxPatch((3.25,0.55),6.5,0.9,boxstyle="round,pad=0.05,rounding_size=0.08",facecolor="#fff7ed",edgecolor=COLORS["mdp"],linewidth=1.6)
    ax.add_patch(ui)
    ax.text(6.5,1.03,"Explainable GUI / CLI",ha="center",va="center",fontsize=12,weight="bold",color=COLORS["mdp"])
    ax.text(6.5,0.75,"recommendation + evidence + constraints + algorithm metrics + reproducible result files",ha="center",va="center",fontsize=9,color=COLORS["ink"])
    ax.annotate("",xy=(6.5,2.12),xytext=(6.5,1.47),arrowprops=dict(arrowstyle="<->",lw=1.8,color=COLORS["mdp"]))
    fig.tight_layout(); fig.savefig(path,dpi=220,bbox_inches="tight"); plt.close(fig)


def dynamic_route(ica: IntegratedCampusAssistant, path: Path) -> None:
    outcome=ica.run_dynamic_route_scenario(); graph=ica.graph
    fig, ax=plt.subplots(figsize=(12.5,7.2))
    xs=[loc.x for loc in graph.locations.values()]; ys=[loc.y for loc in graph.locations.values()]
    for e in graph.connections.values():
        a=graph.locations[e.source];b=graph.locations[e.target]
        ax.plot([a.x,b.x],[a.y,b.y],color="#dfe6ec",linewidth=0.6,zorder=1)
    ax.scatter(xs,ys,s=12,color="#8393a2",zorder=2)
    def draw_route(route,color,label,ls="-"):
        pts=[graph.locations[n] for n in route.path]
        ax.plot([p.x for p in pts],[p.y for p in pts],linewidth=3.2,color=color,linestyle=ls,label=f"{label} ({route.cost_minutes:.2f} min)",zorder=4)
        for p,n in zip(pts,route.path):
            ax.scatter([p.x],[p.y],s=35,color=color,zorder=5)
            ax.text(p.x+8,p.y+8,n,fontsize=8.5,color=COLORS["ink"])
    draw_route(outcome.baseline,"#64748b","Normal route","--")
    draw_route(outcome.replanned,COLORS["nav"],"Replanned route")
    for a,b in outcome.closure:
        p=graph.locations[a];q=graph.locations[b];mx=(p.x+q.x)/2;my=(p.y+q.y)/2
        ax.scatter([mx],[my],marker="x",s=110,linewidths=3,color=COLORS["danger"],zorder=6)
    ax.set_title("Required Scenario 1 - Probabilistic Impact Estimate Drives Dynamic Route Replanning",fontsize=15,weight="bold")
    ax.text(0.01,0.01,f"Monday P2: {outcome.scheduled_enrolment} scheduled students | P(congestion)={outcome.p_congestion:.1%} | HMM High/Critical={outcome.hmm_high_risk:.1%} | core multiplier={outcome.congestion_multiplier:.2f}x",transform=ax.transAxes,fontsize=9.5,color=COLORS["ink"],bbox=dict(facecolor="white",edgecolor=COLORS["line"],boxstyle="round,pad=0.4"))
    ax.legend(loc="upper left");ax.set_xticks([]);ax.set_yticks([]);ax.set_aspect("equal",adjustable="datalim")
    fig.tight_layout();fig.savefig(path,dpi=220,bbox_inches="tight");plt.close(fig)


def resource_conflict(ica: IntegratedCampusAssistant, path: Path) -> None:
    out=ica.repair_room_conflict(); ch=out.changed_sessions[0] if out.changed_sessions else None
    fig,ax=plt.subplots(figsize=(12,5.5));ax.axis("off")
    ax.text(0.5,0.93,"Required Scenario 2 - Explainable Resource Conflict Repair",ha="center",fontsize=16,weight="bold",transform=ax.transAxes)
    def card(x,title,lines,edge):
        p=FancyBboxPatch((x,0.28),0.37,0.46,transform=ax.transAxes,boxstyle="round,pad=0.02,rounding_size=0.025",facecolor="white",edgecolor=edge,linewidth=2)
        ax.add_patch(p);ax.text(x+0.185,0.67,title,ha="center",transform=ax.transAxes,fontsize=12,weight="bold",color=edge)
        ax.text(x+0.03,0.58,"\n".join(lines),ha="left",va="top",transform=ax.transAxes,fontsize=10,color=COLORS["ink"],linespacing=1.6)
    card(0.07,"Conflict detected",["Lecture Hall A unavailable","Monday P2","Published session affected:","MT-102-L2 (86 students)"],COLORS["danger"])
    if ch:
        card(0.56,"CSP repair",[f"{ch.session}",f"{ch.old_room} -> {ch.new_room}",f"Time preserved: {ch.new_slot}",f"Instructor: {ch.instructor}"],COLORS["sched"])
    ax.annotate("seeded MRV + forward checking",xy=(0.56,0.5),xytext=(0.44,0.5),xycoords=ax.transAxes,textcoords=ax.transAxes,ha="center",va="center",fontsize=9,color=COLORS["muted"],arrowprops=dict(arrowstyle="->",lw=2,color=COLORS["muted"]))
    ax.text(0.5,0.12,f"Solved in {out.runtime_ms:.1f} ms | {out.nodes_explored} search nodes | hard violations={out.hard_violations} | changed sessions={len(out.changed_sessions)} | quality={out.quality_score:.1f}",ha="center",transform=ax.transAxes,fontsize=10.5,color=COLORS["ink"],bbox=dict(facecolor="#f0fdf4",edgecolor="#bbf7d0",boxstyle="round,pad=0.5"))
    fig.tight_layout();fig.savefig(path,dpi=220,bbox_inches="tight");plt.close(fig)


def decision_flow(ica: IntegratedCampusAssistant, path: Path) -> None:
    out=ica.run_uncertainty_scenario()
    fig,ax=plt.subplots(figsize=(12.5,6.4));ax.axis("off")
    ax.text(0.5,0.94,"Required Scenario 3 - Trust-Aware Decision Support Under Uncertainty",ha="center",fontsize=16,weight="bold",transform=ax.transAxes)
    stages=[
        (0.03,"Evidence",["Tue P1: 30 students","High sensor reading","Sensor diagnosed faulty","HMM: Quiet -> Quiet -> Busy"],"#475569"),
        (0.27,"Bayesian Network",[f"P(high occupancy)={out.p_high_occupancy:.1%}",f"P(congestion)={out.p_congestion:.1%}",f"P(sensor fault)={out.p_sensor_fault:.1%}"],COLORS["prob"]),
        (0.51,"HMM",[f"Low {out.hmm_belief['Low']:.1%}",f"Moderate {out.hmm_belief['Moderate']:.1%}",f"High {out.hmm_belief['High']:.1%}",f"Critical {out.hmm_belief['Critical']:.1%}"],"#0f766e"),
        (0.75,"MDP / Value Iteration",[f"fused risk={out.risk_score:.2f}",f"state={out.mdp_state}",f"ACTION: {out.action}","Verify before disruption"],COLORS["mdp"]),
    ]
    for x,title,lines,color in stages:
        p=FancyBboxPatch((x,0.33),0.2,0.42,transform=ax.transAxes,boxstyle="round,pad=0.018,rounding_size=0.025",facecolor="white",edgecolor=color,linewidth=2)
        ax.add_patch(p);ax.text(x+0.1,0.69,title,ha="center",transform=ax.transAxes,fontsize=11,weight="bold",color=color)
        ax.text(x+0.02,0.62,"\n".join(lines),ha="left",va="top",transform=ax.transAxes,fontsize=9.5,color=COLORS["ink"],linespacing=1.5)
    for x in [0.24,0.48,0.72]:
        ax.annotate("",xy=(x+0.02,0.54),xytext=(x-0.01,0.54),xycoords=ax.transAxes,textcoords=ax.transAxes,arrowprops=dict(arrowstyle="->",lw=2,color=COLORS["muted"]))
    ax.text(0.5,0.17,fill(out.explanation,120),ha="center",va="center",transform=ax.transAxes,fontsize=10,color=COLORS["ink"],bbox=dict(facecolor="#fff7ed",edgecolor="#fed7aa",boxstyle="round,pad=0.5"))
    fig.tight_layout();fig.savefig(path,dpi=220,bbox_inches="tight");plt.close(fig)


def navigation_efficiency(results_dir: Path, path: Path) -> None:
    rows=_rows(results_dir/"final_navigation_benchmark.csv")
    algs=["BFS","DFS","UCS","A* Calibrated Euclidean","A* Campus Landmark"]
    scenarios=[]
    for r in rows:
        if r["scenario"] not in scenarios:scenarios.append(r["scenario"])
    fig,ax=plt.subplots(figsize=(12,6.2));x=range(len(scenarios));width=0.15
    for j,alg in enumerate(algs):
        vals=[int(next(r["nodes_expanded"] for r in rows if r["scenario"]==s and r["algorithm"]==alg)) for s in scenarios]
        ax.bar([i+(j-2)*width for i in x],vals,width,label=alg)
    ax.set_xticks(list(x),[s.split(" ",1)[1] for s in scenarios]);ax.set_ylabel("Nodes expanded");ax.set_title("Navigation search efficiency after heuristic admissibility fix",weight="bold")
    ax.legend(ncol=2,fontsize=9);ax.grid(axis="y",alpha=0.2);fig.tight_layout();fig.savefig(path,dpi=220,bbox_inches="tight");plt.close(fig)


def scheduler_performance(results_dir: Path, path: Path) -> None:
    rows=[r for r in _rows(results_dir/"final_scheduler_benchmark.csv") if r["instance"].startswith("I5")]
    labels=[r["configuration"].split(" ",2)[1] if r["configuration"].startswith("C") else r["configuration"] for r in rows]
    nodes=[int(r["nodes_explored"]) for r in rows];runtime=[float(r["runtime_ms"]) for r in rows]
    fig,ax=plt.subplots(figsize=(10.5,5.8));bars=ax.bar(range(len(rows)),nodes)
    ax.set_xticks(range(len(rows)),[fill(r["configuration"],20) for r in rows]);ax.set_ylabel("Search nodes (8,001 = censored)");ax.set_title("Tight timetable instance I5: optimization changes search tractability",weight="bold")
    for b,ms,r in zip(bars,runtime,rows):
        ax.text(b.get_x()+b.get_width()/2,b.get_height()+100,f"{ms:.0f} ms\n{'solved' if r['solved']=='True' else 'budget'}",ha="center",fontsize=9)
    ax.grid(axis="y",alpha=0.2);fig.tight_layout();fig.savefig(path,dpi=220,bbox_inches="tight");plt.close(fig)


def hmm_quality(results_dir: Path,path:Path)->None:
    rows=_rows(results_dir/"final_hmm_quality_summary.csv");q=[float(r["sensor_quality"]) for r in rows]
    fig,ax=plt.subplots(figsize=(9.5,5.7));ax.plot(q,[float(r["mean_filtering_accuracy"]) for r in rows],marker="o",label="Mean filtering accuracy");ax.plot(q,[float(r["mean_true_state_posterior"]) for r in rows],marker="s",label="Mean posterior on true state");ax.set_ylim(0,0.65);ax.set_xlabel("Observation quality");ax.set_ylabel("Score");ax.set_title("HMM sensitivity: better observation quality improves occupancy tracking",weight="bold");ax.grid(alpha=0.2);ax.legend();fig.tight_layout();fig.savefig(path,dpi=220,bbox_inches="tight");plt.close(fig)


def integrated_summary(ica:IntegratedCampusAssistant,path:Path)->None:
    route=ica.run_dynamic_route_scenario();conf=ica.repair_room_conflict();dec=ica.run_uncertainty_scenario();stress=ica.reason_and_recommend("Wed","P4",rain=False,high_sensor_reading=True,sensor_fault=None,network_degraded=True,observations=("Busy","Busy","Overloaded"))
    fig,ax=plt.subplots(figsize=(13,6.4));ax.axis("off");ax.text(0.5,0.94,"End-to-End Integration Scenarios",ha="center",fontsize=17,weight="bold",transform=ax.transAxes)
    cards=[
        (0.03,"1. Dynamic Route","BN/HMM -> A* replanning",[f"P(congestion) {route.p_congestion:.1%}",f"7.53 -> {route.replanned.cost_minutes:.2f} min","Alternative route generated"],COLORS["nav"]),
        (0.275,"2. Resource Conflict","CSP timetable repair",["Lecture Hall A closes",f"{len(conf.changed_sessions)} session changed",f"{conf.hard_violations} violations"],COLORS["sched"]),
        (0.52,"3. Uncertain Evidence","BN + HMM + MDP",[f"risk {dec.risk_score:.2f}","low-trust evidence",f"action {dec.action}"],COLORS["prob"]),
        (0.765,"4. Stress Case","High load + delayed alerts",[f"risk {stress.risk_score:.2f}",f"congestion {stress.p_congestion:.1%}",f"action {stress.action}"],COLORS["mdp"]),
    ]
    for x,title,subtitle,lines,color in cards:
        p=FancyBboxPatch((x,0.26),0.205,0.52,transform=ax.transAxes,boxstyle="round,pad=0.018,rounding_size=0.025",facecolor="white",edgecolor=color,linewidth=2);ax.add_patch(p)
        ax.text(x+0.1025,0.70,title,ha="center",transform=ax.transAxes,fontsize=11,weight="bold",color=color)
        ax.text(x+0.1025,0.64,subtitle,ha="center",transform=ax.transAxes,fontsize=8.5,color=COLORS["muted"])
        ax.text(x+0.025,0.54,"\n".join("• "+l for l in lines),ha="left",va="top",transform=ax.transAxes,fontsize=10,color=COLORS["ink"],linespacing=1.7)
    ax.text(0.5,0.12,"Every scenario produces a machine result plus a natural-language explanation grounded in evidence, constraints, and algorithm output.",ha="center",transform=ax.transAxes,fontsize=10,color=COLORS["ink"])
    fig.tight_layout();fig.savefig(path,dpi=220,bbox_inches="tight");plt.close(fig)


def generate_all(project_root: str | Path) -> None:
    root=Path(project_root);figs=root/"figures";figs.mkdir(parents=True,exist_ok=True);ica=IntegratedCampusAssistant(root)
    architecture(figs/"final_architecture.png")
    dynamic_route(ica,figs/"dynamic_route_replanning.png")
    resource_conflict(ica,figs/"resource_conflict_repair.png")
    decision_flow(ica,figs/"decision_support_flow.png")
    navigation_efficiency(root/"results",figs/"navigation_efficiency.png")
    scheduler_performance(root/"results",figs/"scheduler_performance.png")
    hmm_quality(root/"results",figs/"hmm_quality_final.png")
    integrated_summary(ica,figs/"integrated_scenarios_summary.png")
