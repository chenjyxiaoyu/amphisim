"""Render saved station residual fields without calling a solver."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def plot(directory):
    cases = json.loads((directory/"scan.json").read_text())["cases"]
    cols = min(3, len(cases))
    rows = (len(cases)+cols-1)//cols
    fig, axes = plt.subplots(rows, cols, squeeze=False, figsize=(5*cols, 3.45*rows+1.2))
    colors = ["#00678b", "#b24320"]
    for ax, case in zip(axes.flat, cases):
        with np.load(directory/case["field"]) as field:
            x, y = field["x"], field["y"]
            for key, color in zip(("rt", "rq"), colors):
                ax.contour(x, y, field[key], levels=[0], colors=color, linewidths=2)
            missing = y[field["missing"]]
            ax.scatter(np.full_like(missing,x[0]), missing, marker="_", color="#af61d1",
                       s=70, clip_on=False, zorder=4)
            ax.set(xlim=(x[0],x[-1]), ylim=(0,.5))
        ax.scatter(*case["local_xy"], marker="o", facecolor="white", edgecolor="black",
                   s=54, clip_on=False, zorder=5)
        ax.scatter(*case["grid_min_xy"], marker="x", color="black", clip_on=False, zorder=6)
        ax.grid(alpha=.14)
        ax.set_title(f"{case['medium'].title()}   /   {case['rpm']:g} rpm   /   station {case['station_zero_based']}",
                     loc="left", pad=10)
        ax.text(.97,.93,f"min L2 {case['local_min_l2']:.3g}\n{len(missing)} missing slices",
                transform=ax.transAxes, va="top", ha="right", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.85))
    for ax in list(axes.flat)[len(cases):]:
        ax.set_visible(False)
    fig.suptitle("Bounded BEMT  /  station residuals", fontsize=16)
    handles = [Line2D([],[],color=c,lw=2,label=k) for c,k in zip(colors,("rT = 0","rQ = 0"))]
    handles.extend(Line2D([],[],ls="",marker=m,color=c,label=k,markerfacecolor="white")
                   for m,c,k in [("o","black","Local L2"),("x","black","Grid L1"),
                                 ("_","#af61d1","No thrust root")])
    fig.legend(handles=handles, loc="lower center", ncol=5 if cols>1 else 3, frameon=False)
    fig.supxlabel("Axial ratio  a / (Ωr)", y=.75/fig.get_figheight())
    fig.supylabel("Swirl ratio  w / (Ωr)")
    fig.tight_layout(rect=(.025,1.05/fig.get_figheight(),1,.99))
    fig.savefig(directory/"contours.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    plot(Path(sys.argv[1]))
