"""Draw every figure used in the CMP6202 report.

Run from the repository root, AFTER the notebook has been executed (it writes results/*.csv):

    python scripts/make_report_figures.py

Inputs : data/data 2.csv  and  results/*.csv   (written by CMP6202_coursework.ipynb, section 12)
Outputs: figures/fig1 ... fig6 (.png, 200 dpi)

Colour rules: the three outcome classes always use the same three colours in the same fixed order
(Dropout = blue, Enrolled = orange, Graduate = aqua). Single-series charts use one colour, with grey for
"everything else" when one item is highlighted. Text always uses the ink colours, never a series colour.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

# ---------- design tokens ----------
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
CLASSES = ["Dropout", "Enrolled", "Graduate"]
CLASS_COLOUR = {"Dropout": "#257de0", "Enrolled": "#f47230", "Graduate": "#00b894"}   # validated slots 1-3
LABEL_ON = {"Dropout": "#ffffff", "Enrolled": INK, "Graduate": INK}                    # text placed inside a fill
BLUE, GREY, GREY_DARK = "#257de0", "#c4c4c4", "#9c9c9c"
BLUE_RAMP = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]                     # sequential, light -> dark

plt.rcParams.update({
    "font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 8, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200,
})
W = 6.3  # text width of an A4 page with 2.54 cm margins, in inches


def tidy(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("saved", name)


# ---------- data ----------
df = pd.read_csv(ROOT / "data" / "data 2.csv", sep=";", encoding="utf-8-sig")
df.columns = [c.strip().replace("\t", "").replace("﻿", "") for c in df.columns]
from sklearn.model_selection import train_test_split
_Xtr, _, _ytr, _ = train_test_split(df.drop(columns="Target"), df["Target"], test_size=0.2, random_state=42, stratify=df["Target"])
train = _Xtr.assign(Target=_ytr)       # exploratory figures use the TRAINING rows only (same split as the notebook)
mc = pd.read_csv(RES / "model_comparison.csv", index_col="Model")
seen = pd.read_csv(RES / "seen_vs_unseen.csv", index_col="Model")
timing = pd.read_csv(RES / "feature_timing.csv", index_col="Information available")
tuning = pd.read_csv(RES / "tuning_and_encoding.csv").set_index("Model")
fe = pd.read_csv(RES / "feature_engineering.csv", index_col="Feature set")
cm = pd.read_csv(RES / "confusion_matrix_balanced_rf.csv", index_col=0)
imp = pd.read_csv(RES / "feature_importance_balanced_rf.csv", index_col=0)["importance"]
boot = pd.read_csv(RES / "bootstrap_macro_f1.csv")

# =====================================================================================================
# Figure 1 - class balance and financial / background risk factors
# =====================================================================================================
fig = plt.figure(figsize=(W, 3.1))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.9], wspace=0.95)
ax = fig.add_subplot(gs[0])
counts = train["Target"].value_counts().reindex(CLASSES)
ypos = np.arange(len(CLASSES))[::-1]
ax.barh(ypos, counts.values, height=0.5, color=[CLASS_COLOUR[c] for c in CLASSES])
for y, c in zip(ypos, CLASSES):
    ax.text(counts[c] + 40, y, f"{counts[c]:,}  ({counts[c] / counts.sum():.1%})", va="center", fontsize=7.5, color=INK)
ax.set_yticks(ypos, CLASSES)
ax.set_xlim(0, 4300)
ax.set_xticks([0, 2000, 4000], ["0", "2,000", "4,000"])
ax.set_title(f"Training set (n = {len(train):,})")
tidy(ax, "x")

ax = fig.add_subplot(gs[1])
groups = [("Fees not up to date", train["Tuition fees up to date"] == 0), ("Fees up to date", train["Tuition fees up to date"] == 1),
          ("Debtor", train["Debtor"] == 1), ("Not a debtor", train["Debtor"] == 0),
          ("Scholarship holder", train["Scholarship holder"] == 1), ("No scholarship", train["Scholarship holder"] == 0),
          ("Male", train["Gender"] == 1), ("Female", train["Gender"] == 0)]
ys, labels, y = [], [], 0.0
for i, (name, mask) in enumerate(groups):
    share = train.loc[mask, "Target"].value_counts(normalize=True).reindex(CLASSES).fillna(0)
    left = 0.0
    for c in CLASSES:
        ax.barh(y, share[c] * 100, left=left, height=0.62, color=CLASS_COLOUR[c], edgecolor=SURFACE, linewidth=1.2)
        if share[c] >= 0.10:
            ax.text(left + share[c] * 50, y, f"{share[c] * 100:.0f}%", ha="center", va="center", fontsize=7, color=LABEL_ON[c])
        left += share[c] * 100
    ys.append(y); labels.append(f"{name}  ({int(mask.sum()):,})")
    y += 1.0 if i % 2 == 0 else 1.6
ax.set_yticks(ys, labels)
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
ax.set_title("Outcome mix within each group")
tidy(ax, "x")
fig.legend(handles=[Patch(color=CLASS_COLOUR[c], label=c) for c in CLASSES], loc="lower center", ncol=3,
           bbox_to_anchor=(0.5, -0.07), handlelength=1.0, columnspacing=1.6)
save(fig, "fig1_class_balance_and_risk_factors.png")

# =====================================================================================================
# Figure 2 - academic performance by outcome
# =====================================================================================================
panels = [("Curricular units 1st sem (approved)", "Units approved, semester 1"),
          ("Curricular units 2nd sem (approved)", "Units approved, semester 2"),
          ("Curricular units 1st sem (grade)", "Average grade, semester 1 (0-20)"),
          ("Curricular units 2nd sem (grade)", "Average grade, semester 2 (0-20)")]
fig, axes = plt.subplots(2, 2, figsize=(W, 4.0))
for ax, (col, title) in zip(axes.ravel(), panels):
    data = [train.loc[train["Target"] == c, col].values for c in CLASSES]
    bp = ax.boxplot(data, orientation="vertical", widths=0.5, patch_artist=True, tick_labels=CLASSES,
                    medianprops=dict(color=INK, linewidth=1.6), whiskerprops=dict(color=INK2, linewidth=0.8),
                    capprops=dict(color=INK2, linewidth=0.8),
                    flierprops=dict(marker="o", markersize=2.2, markerfacecolor=GREY_DARK, markeredgecolor="none", alpha=0.6))
    for patch, c in zip(bp["boxes"], CLASSES):
        patch.set_facecolor(CLASS_COLOUR[c]); patch.set_edgecolor(SURFACE); patch.set_linewidth(1.0)
    for k, c in enumerate(CLASSES, start=1):
        med = np.median(train.loc[train["Target"] == c, col])
        ax.text(k + 0.3, med, f"{med:.1f}" if "grade" in col else f"{med:.0f}", va="center", fontsize=7, color=INK)
    ax.set_title(title, fontsize=8.5)
    tidy(ax, "y")
fig.tight_layout(h_pad=1.2, w_pad=1.2)
save(fig, "fig2_academic_performance_by_outcome.png")

# =====================================================================================================
# Figure 3 - seen (training) vs unseen (test) macro F1
# =====================================================================================================
s = seen.sort_values("Test macro F1", ascending=True)
fig, ax = plt.subplots(figsize=(W, 3.2))
y = np.arange(len(s))
for yi, (name, r) in zip(y, s.iterrows()):
    ax.plot([r["Test macro F1"], r["Train macro F1"]], [yi, yi], color="#d4d4d4", linewidth=1.4, zorder=1)
ax.scatter(s["Train macro F1"], y, s=46, color=GREY_DARK, edgecolor=SURFACE, linewidth=1.2, zorder=3)
ax.scatter(s["Test macro F1"], y, s=46, color=BLUE, edgecolor=SURFACE, linewidth=1.2, zorder=3)
for yi, (name, r) in zip(y, s.iterrows()):
    gap = r["Train macro F1"] - r["Test macro F1"]
    if gap >= 0.004:
        ax.text(max(r["Train macro F1"], r["Test macro F1"]) + 0.015, yi, f"gap {gap:.2f}", va="center", fontsize=7, color=INK)
ax.set_yticks(y, s.index)
ax.set_xlim(0.15, 1.1)
ax.set_xlabel("Macro F1")
ax.set_title("Training (seen) vs test (unseen) macro F1")
tidy(ax, "x")
ax.legend(handles=[Line2D([], [], marker="o", color="none", markerfacecolor=GREY_DARK, markeredgecolor=SURFACE, markersize=7, label="Training set (seen)"),
                   Line2D([], [], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor=SURFACE, markersize=7, label="Test set (unseen)")],
          loc="lower right", handletextpad=0.3)
save(fig, "fig3_seen_vs_unseen.png")

# =====================================================================================================
# Figure 4 - model comparison: cross-validated macro F1 (+ test marker) and per-class recall
# =====================================================================================================
m = mc.sort_values("F1 (macro)", ascending=True)
best = "Random Forest (balanced)"
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 3.9), sharey=True, gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.08))
y = np.arange(len(m))
cols = [BLUE if n == best else GREY for n in m.index]
a1.barh(y, m["CV macro F1"], height=0.5, color=cols, zorder=2)
a1.errorbar(m["CV macro F1"], y, xerr=m["CV macro F1 sd"], fmt="none", ecolor=INK2, elinewidth=0.9, capsize=2.5, capthick=0.9, zorder=3)
a1.scatter(m["F1 (macro)"], y, marker="D", s=26, color=INK, edgecolor=SURFACE, linewidth=0.8, zorder=4)
bi = list(m.index).index(best)
a1.text(m.loc[best, "CV macro F1"] + m.loc[best, "CV macro F1 sd"] + 0.02, bi, f"{m.loc[best, 'CV macro F1']:.3f}", va="center", fontsize=7.5)
a1.set_yticks(y, m.index)
a1.set_xlim(0, 0.95)
a1.set_xlabel("Macro F1")
a1.set_title("Overall (macro F1)")
tidy(a1, "x")
a1.legend(handles=[Patch(color=GREY, label="5-fold CV mean ± 1 sd"), Patch(color=BLUE, label="Selected model (CV)"),
                   Line2D([], [], marker="D", color="none", markerfacecolor=INK, markeredgecolor=SURFACE, markersize=5.5, label="Test set")],
          loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7, handlelength=1.0, handletextpad=0.4, columnspacing=1.2)

recall_cols = [f"Recall {c}" for c in CLASSES]
for yi, name in zip(y, m.index):
    if name == "Baseline":
        a2.text(0.5, yi, "always predicts Graduate: recall 0 / 0 / 1", ha="center", va="center", fontsize=7, color=INK2)
        continue
    a2.plot([m.loc[name, c] for c in recall_cols], [yi] * 3, color="#d4d4d4", linewidth=1.0, zorder=1)
mm = m.drop(index="Baseline")
yy = np.array([i for i, n in enumerate(m.index) if n != "Baseline"])
for c in CLASSES:
    a2.scatter(mm[f"Recall {c}"], yy, s=40, color=CLASS_COLOUR[c], edgecolor=SURFACE, linewidth=1.2, zorder=3)
a2.set_xlim(0, 1.0)
a2.set_xlabel("Recall (test set)")
a2.set_title("Per-class recall")
tidy(a2, "x")
a2.tick_params(axis="y", length=0)
a2.legend(handles=[Line2D([], [], marker="o", color="none", markerfacecolor=CLASS_COLOUR[c], markeredgecolor=SURFACE, markersize=7, label=c) for c in CLASSES],
          loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7, handletextpad=0.2, columnspacing=1.0)
save(fig, "fig4_model_comparison.png")

# =====================================================================================================
# Figure 5 - final model: confusion matrix and feature importance
# =====================================================================================================
fig = plt.figure(figsize=(W, 3.1))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15], wspace=0.95)
ax = fig.add_subplot(gs[0])
norm = cm.div(cm.sum(axis=1), axis=0)
cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
ax.imshow(norm.values, cmap=cmap, vmin=0, vmax=1)
for i in range(3):
    for j in range(3):
        v = norm.values[i, j]
        ax.text(j, i, f"{cm.values[i, j]}\n{v:.0%}", ha="center", va="center", fontsize=8, color="#ffffff" if v > 0.5 else INK)
ax.set_xticks(range(3), CLASSES); ax.set_yticks(range(3), CLASSES)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.xaxis.set_label_position("top"); ax.xaxis.tick_top()
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_title("Confusion matrix (count, row %)", pad=36)

ax = fig.add_subplot(gs[1])
top = imp.head(10)[::-1]
ax.barh(range(len(top)), top.values, height=0.55, color=BLUE)
for yi, v in enumerate(top.values):
    ax.text(v + 0.002, yi, f"{v:.3f}", va="center", fontsize=7)
NICE = {"Curricular units 2nd sem (approved)": "Sem. 2 units approved", "Curricular units 2nd sem (grade)": "Sem. 2 average grade",
        "Curricular units 2nd sem (evaluations)": "Sem. 2 evaluations", "Curricular units 1st sem (approved)": "Sem. 1 units approved",
        "Curricular units 1st sem (grade)": "Sem. 1 average grade", "Curricular units 1st sem (evaluations)": "Sem. 1 evaluations"}
ax.set_yticks(range(len(top)), [NICE.get(n, n) for n in top.index], fontsize=7.5)
ax.set_xlim(0, top.max() * 1.22)
ax.set_xlabel("Mean decrease in impurity")
ax.set_title("Top 10 features")
tidy(ax, "x")
save(fig, "fig5_final_model_confusion_and_importance.png")

# =====================================================================================================
# Figure 6 - when can the model be used, and did any improvement beat the default?
# =====================================================================================================
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.9), gridspec_kw=dict(width_ratios=[1, 1.25], wspace=1.05))
t = timing.loc[["At enrolment only", "Up to semester 1", "All features (after semester 2)"]]
y = np.arange(len(t))
a1.barh(y, t["Macro F1"], height=0.5, color=BLUE)
for yi, v in zip(y, t["Macro F1"]):
    a1.text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=7.5)
base = mc.loc["Baseline", "F1 (macro)"]
a1.axvline(base, color=INK2, linewidth=0.9)
a1.text(base + 0.01, 2.62, f"baseline {base:.2f}", fontsize=7, color=INK2, va="bottom")
a1.set_yticks(y, [f"{n}\n({int(f)} features)" for n, f in zip(["At enrolment", "After semester 1", "After semester 2"], t["Features"])], fontsize=7)
a1.set_xlim(0, 0.9)
a1.set_ylim(-0.6, 2.9)
a1.set_xlabel("Test macro F1")
a1.set_title("When is the model usable?")
tidy(a1, "x")

rows = [("Default balanced RF", mc.loc[best, "F1 (macro)"]),
        ("+ 8 engineered features", fe.loc["36 + 8 engineered", "Test macro F1"]),
        ("+ one-hot category codes", tuning.loc["Balanced Random Forest + one-hot", "Macro F1"]),
        ("Tuned balanced RF", tuning.loc["Tuned Random Forest (balanced)", "Macro F1"]),
        ("Tuned gradient boosting", tuning.loc["Tuned Gradient Boosting", "Macro F1"]),
        ("Default gradient boosting", mc.loc["Gradient Boosting", "F1 (macro)"])]
lo, hi = np.percentile(boot["rf_balanced_macro_f1"], [2.5, 97.5])
y = np.arange(len(rows))[::-1]
a2.axvspan(lo, hi, color="#e9f1fb", zorder=0)
a2.text((lo + hi) / 2, len(rows) - 0.35, "95% bootstrap CI,\ndefault balanced RF", ha="center", va="bottom", fontsize=6.8, color=INK2)
a2.scatter([v for _, v in rows], y, s=46, color=BLUE, edgecolor=SURFACE, linewidth=1.2, zorder=3)
for yi, (_, v) in zip(y, rows):
    a2.text(v + 0.004, yi + 0.0, f"{v:.3f}", va="center", ha="left", fontsize=7.5)
a2.set_yticks(y, [n for n, _ in rows], fontsize=7)
a2.set_xlim(0.64, 0.775)
a2.set_ylim(-0.6, len(rows) + 0.7)
a2.set_xlabel("Test macro F1")
a2.set_title("Did any improvement help?")
tidy(a2, "x")
save(fig, "fig6_improvements_and_timing.png")
print("done")
