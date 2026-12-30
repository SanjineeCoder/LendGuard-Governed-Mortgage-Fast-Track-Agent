"""Figures and LaTeX tables for the report, generated from results/results.json (numbers cannot drift from the run)."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
R = json.loads((ROOT / "results" / "results.json").read_text())
FIG, TAB = HERE / "figures", HERE / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)
INK, RED, GREY, SOFT = "#111111", "#e4002b", "#767676", "#ececec"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": GREY, "axes.linewidth": 0.6,
                     "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})


def pc(x, d=1):
    return f"{100 * x:.{d}f}\\%"


# ------------------------------------------------------------------------------------------------ figure 1
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.1, 2.25))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 33)
    ax.axis("off")
    stages = [
        (1, "1  DATA", ["provenance manifest (SHA-256)", "99 columns, 21 inputs allowed", "protected, proxy, leaky excluded",
                        "leakage + proxy scans", "data contract, bias report"], "data gate"),
        (35.25, "2  MODEL", ["NB / LR / LightGBM, calibrated", "reweighing (race x outcome)",
                            "validation gate: AUC, ECE, risk,", "fairness, inputs, reasons",
                            "registry + named approval"], "approval"),
        (69.5, "3  INFERENCE", ["approve or refer, never decline", "batch gate + record checks",
                              "risk, calibration, fairness", "monitors; kill switch -> people",
                              "challenger -> gate -> approval"], "monitors"),
    ]
    for x, title, lines, gate in stages:
        ax.add_patch(FancyBboxPatch((x, 7), 29.5, 24, boxstyle="square,pad=0", fc="white", ec=INK, lw=1.2))
        ax.text(x + 1.5, 28.6, title, fontsize=8.5, fontweight="bold", va="center")
        for i, t in enumerate(lines):
            ax.text(x + 1.5, 24.6 - i * 3.6, t, fontsize=6.6, va="center")
        if x < 60:
            ax.annotate("", xy=(x + 34.1, 11), xytext=(x + 29.7, 11), arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.4))
            ax.text(x + 31.9, 20, gate, color=RED, fontsize=6.3, ha="center", va="center", rotation=90)
    ax.add_patch(FancyBboxPatch((1, 0.5), 98, 4.6, boxstyle="square,pad=0", fc=SOFT, ec=INK, lw=0.8))
    ax.text(50, 2.8, "hash-chained audit log: every check, approval, mode change and decision (no protected attribute)",
            ha="center", va="center", fontsize=6.8)
    for x in (15.75, 50, 84.25):
        ax.plot([x, x], [5.1, 7], color=INK, lw=0.8)
    fig.savefig(FIG / "fig1_pipeline.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ figure 2
def fig_timeline():
    W = R["windows"]
    appetite = R["settings"]["risk_appetite"]
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 2.6), sharex=True, gridspec_kw={"hspace": 0.18})
    x = [w["window"] for w in W]
    for ax in axes:
        for w in W:
            if w["mode"] != "normal":
                ax.axvspan(w["window"] - 0.5, w["window"] + 0.5, color=SOFT, lw=0)
        y23 = next(w["window"] for w in W if w["year"] == 2023)
        ax.axvline(y23 - 0.5, color=INK, lw=0.6)
    a = axes[0]
    a.plot(x, [w["auto_rate"] for w in W], color=INK, lw=1.2, marker="o", ms=2)
    a.set_ylabel("auto-approved")
    a.set_ylim(0, 0.8)
    a.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    a.text(1, 0.72, "2021", fontsize=6.5)
    a.text(y23 + 0.5, 0.72, "2023", fontsize=6.5)
    b = axes[1]
    xs = [w["window"] for w in W if w["mode"] == "normal"]
    b.plot(xs, [w["wrong_auto_rate"] for w in W if w["mode"] == "normal"], ls="none", color=INK, marker="o", ms=2.5)
    b.axhline(appetite + 0.01, color=RED, ls="--", lw=1)
    b.text(12.5, appetite + 0.013, "appetite + 1 pt", color=RED, fontsize=6)
    b.set_ylabel("wrong auto-approvals")
    b.set_ylim(0, 0.09)
    b.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    b.set_xlabel("window of 2,000 applications (grey: kill switch on)")
    b.set_xlim(-0.5, len(W) - 0.5)
    for e in R["deployment"]["C_governed"]["events"]:
        if e["event"] == "kill switch":
            a.annotate(e["detail"], (e["window"], 0.03), xytext=(e["window"] + 0.6, 0.12), fontsize=5.8, color=RED)
    fig.savefig(FIG / "fig2_timeline.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ figure 3
def fig_frontier():
    F = R["frontier_2021"]
    fig, ax = plt.subplots(figsize=(3.45, 2.05))
    ax.plot([f["wrong_auto_rate"] for f in F], [f["air_race"] for f in F], color=INK, lw=1.2, marker="o", ms=2.8,
            label="race AIR")
    ax.plot([f["wrong_auto_rate"] for f in F], [f["eo_race"] for f in F], color=GREY, lw=1.2, marker="s", ms=2.5,
            label="race equal opportunity")
    ax.axhline(0.8, color=RED, ls="--", lw=1)
    ax.text(0.0365, 0.815, "0.80", color=RED, fontsize=6.5)
    for ap in (0.04, 0.05):
        ax.axvline(ap, color=RED, ls=":", lw=0.9)
        ax.text(ap + 0.0008, 0.32, f"{ap:.0%}", color=RED, fontsize=6.5)
    ax.set_xlabel("wrong auto-approval rate (2021, champion of 2019)")
    ax.set_ylabel("ratio, Black vs White")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_ylim(0.3, 1.05)
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.savefig(FIG / "fig3_frontier.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ tables
def tab_models():
    rows = []
    names = {"naive_bayes": "Naive Bayes", "logistic_regression": "Logistic regr.",
             "gradient_boosting": "LightGBM", "gradient_boosting_reweighed": "LightGBM, reweighed",
             "gradient_boosting_no_ltv": "  -- without LTV"}
    for n, v in R["models"].items():
        m = v["metrics"]
        gate = "pass" if v["passed"] else "fail: " + ", ".join(v["failed"]).replace("_", " ")
        if v["passed"] and v["four_fifths_review"]:
            gate += "$^*$"
        rows.append(f"{names[n]} & {m['auc']:.3f} & {m['ece']:.3f} & {m['auto_rate']*100:.0f} & "
                    f"{m['wrong_auto_rate']*100:.1f} & {m['air']['race']['ratio']:.2f} & "
                    f"{m['equal_opportunity']['race']['ratio']:.2f} & {gate} \\\\")
    (TAB / "table_models.tex").write_text(
        "\\begin{table}[t]\\centering\\caption{Candidates on the held-out 2019 test split (risk appetite 5\\%)}"
        "\\label{tab:models}\\setlength{\\tabcolsep}{2.2pt}\\scriptsize\n"
        "\\begin{tabular}{lrrrrrrl}\\toprule\n"
        "Model & AUC & ECE & Auto\\% & Wrong\\% & AIR & EO & Gate \\\\ \\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\\end{tabular}\n\\\\[2pt]\\parbox{\\columnwidth}{\\scriptsize AIR and EO: Black vs White "
        "applicants. $^*$Eligible only with a written fairness acknowledgement (AIR below 0.80 for race and ethnicity).}"
        "\\end{table}\n")


def tab_compare():
    A, B, C = (R["deployment"][k]["deployment"] for k in ("A_ungoverned", "B_frozen", "C_governed"))
    Cs = R["deployment"]["C_governed"]
    dr = R["drills"]

    def r(label, a, b, c):
        return f"{label} & {a} & {b} & {c} \\\\"
    rows = [
        r("Validation AUC (2019)", f"{R['deployment']['A_ungoverned']['validation']['auc']:.2f}",
          f"{R['models'][R['champion']]['metrics']['auc']:.2f}", f"{R['models'][R['champion']]['metrics']['auc']:.2f}"),
        r("Automated decisions", pc(A["automated_rate"], 0), pc(B["automated_rate"], 0), pc(C["automated_rate"], 0)),
        r("Wrong approvals", f"{A['wrong_approvals']:,}", f"{B['wrong_approvals']:,}", f"{C['wrong_approvals']:,}"),
        r("Wrong approval rate", pc(A["wrong_approval_rate"]), pc(B["wrong_approval_rate"]), pc(C["wrong_approval_rate"])),
        r("Declined by machine", A["auto_declined"], B["auto_declined"], C["auto_declined"]),
        r("Race AIR / EO", f"{A['air']['race']:.2f} / {A['equal_opportunity']['race']:.2f}",
          f"{B['air']['race']:.2f} / {B['equal_opportunity']['race']:.2f}",
          f"{C['air']['race']:.2f} / {C['equal_opportunity']['race']:.2f}"),
        r("Unit-bug window: approved", f"{dr['unit_bug']['ungoverned']['auto_approved']:,}",
          f"{dr['unit_bug']['frozen']['auto_approved']:,}", dr["unit_bug"]["governed"]["auto_approved"]),
        r("10 bad records: approved", "--", dr["corrupted_records"]["frozen"]["corrupted_auto_approved"],
          dr["corrupted_records"]["governed"]["corrupted_auto_approved"]),
        r("Decisions logged", 0, 0, f"{Cs['decisions_logged']:,}"),
        r("Referrals with reasons", "--", "--", pc(Cs["referrals_explained"], 0)),
    ]
    (TAB / "table_compare.tex").write_text(
        "\\begin{table}[t]\\centering\\caption{The same 96,000 applications (2021 and 2023) through three pipelines}"
        "\\label{tab:compare}\\setlength{\\tabcolsep}{3pt}\\footnotesize\n"
        "\\begin{tabular}{lrrr}\\toprule\n & A ungov. & B frozen & C governed \\\\ \\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\\end{tabular}\\end{table}\n")


def tab_sensitivity():
    rows = [f"{pc(s['appetite'],0)} & {s['champion_threshold']:.3f} & {pc(s['automated_rate'],0)} & "
            f"{s['wrong_approvals']:,} & {pc(s['wrong_approval_rate'])} & {s['air_race']:.2f} & {s['eo_race']:.2f} & "
            f"{s['kill_switches']} \\\\" for s in R["sensitivity"]]
    (TAB / "table_sensitivity.tex").write_text(
        "\\begin{table}[t]\\centering\\caption{Governed pipeline at three risk appetites}\\label{tab:sens}"
        "\\setlength{\\tabcolsep}{2.8pt}\\footnotesize\n\\begin{tabular}{rrrrrrrr}\\toprule\n"
        "Appetite & $t$ & Auto & Wrong & Rate & AIR & EO & Kills \\\\ \\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\\end{tabular}\\end{table}\n")


def numbers():
    """Every number quoted in the prose, as LaTeX macros."""
    d, A, B, C = R["data"], *(R["deployment"][k] for k in ("A_ungoverned", "B_frozen", "C_governed"))
    ch = R["models"][R["champion"]]["metrics"]
    au = R["audit"]
    ev = C["events"]
    rej = [e for e in ev if e["event"] == "challenger" and not e["approved"]]
    fair = next(e for e in ev if e["event"] == "kill switch" and "fairness" in e["detail"])
    m = {
        "nLeak": len(d["leakage"]["flagged"]), "raceDenialRatio": f"{d['representativeness']['race']['denial_rate_ratio']:.2f}",
        "champAUC": f"{ch['auc']:.3f}", "champECE": f"{ch['ece']:.3f}", "champT": ch["threshold"],
        "champAuto": pc(ch["auto_rate"], 0), "champWrong": pc(ch["wrong_auto_rate"]),
        "champAIR": f"{ch['air']['race']['ratio']:.2f}", "gbAIR": f"{R['models']['gradient_boosting']['metrics']['air']['race']['ratio']:.2f}",
        "ldaGain": f"{R['less_discriminatory_alternative']['air_gain_without']:+.3f}",
        "ldaCost": f"{R['less_discriminatory_alternative']['auc_cost_without']:.4f}",
        "aAUC": f"{A['validation']['auc']:.2f}", "aWrong": f"{A['deployment']['wrong_approvals']:,}",
        "bWrong": f"{B['deployment']['wrong_approvals']:,}", "cWrong": f"{C['deployment']['wrong_approvals']:,}",
        "bRate": pc(B["deployment"]["wrong_approval_rate"]), "cRate": pc(C["deployment"]["wrong_approval_rate"]),
        "bAuto": pc(B["deployment"]["automated_rate"], 0), "cAuto": pc(C["deployment"]["automated_rate"], 0),
        "firstWrong": pc(R["windows"][0]["wrong_auto_rate"]), "nKills": C["kill_switches"],
        "nChall": C["challengers"], "nApproved": C["challengers_approved"], "nRejected": len(rej),
        "rejAIR": f"{rej[0]['air_race']:.2f}" if rej else "--", "rejEO": f"{rej[0]['eo_race']:.2f}" if rej else "--",
        "fairWindow": fair["window"], "nEntries": f"{au['entries']:,}", "tamperAt": f"{au['edit_detected_at']:,}",
        "nRecon": au["reconstructed"], "nWindows": R["settings"]["stream_windows"],
        "humanWindows": C["windows_by_mode"].get("human_only", 0),
        "unitFrozen": f"{R['drills']['unit_bug']['frozen']['auto_approved']:,}",
        "unitFrozenWrong": R["drills"]["unit_bug"]["frozen"]["wrong_approvals"],
    }
    (TAB / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))


if __name__ == "__main__":
    fig_pipeline()
    fig_timeline()
    fig_frontier()
    tab_models()
    tab_compare()
    tab_sensitivity()
    numbers()
    print(sorted(p.name for p in FIG.iterdir()), sorted(p.name for p in TAB.iterdir()))
