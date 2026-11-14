"""Figures 1 (GA-FS) and 2 (GA for the neutrosophic chromosome), drawn from the code used by run_level."""
import sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
plt.rcParams.update({'font.family': 'DejaVu Sans'})
INK, MUTED = '#1f2933', '#4a5561'
STY = {'io': ('#eef0f3', '#616e7c'), 'init': ('#e8eef7', '#3b6ea8'), 'eval': ('#eaf4ec', '#3f8a54'),
       'ops': ('#f3eefa', '#6b4fa0'), 'out': ('#fbefe4', '#b0652a')}
FS, U, W, CX = 8.6, 4.5, 84, 45
WX = 50  # width of the exit box


def draw(steps, loop_from, loop_to, decision_after, exit_box, foot, out):
    """steps: list of (style, title, detail). Decision diamond after index decision_after."""
    fig, ax = plt.subplots(figsize=(6.0, 6.4)); ax.axis('off')
    y, pos = 100, {}
    def box(i, st, t, d, x, y, w=None):
        w = w or W
        f, e = STY[st]; h = 5.8 + U * (d.count('\n') + 1) if d else 7.6
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=f, ec=e, lw=1.0))
        ax.text(x, y - 1.4, t, ha='center', va='top', fontsize=FS, fontweight='bold', color=INK)
        if d: ax.text(x, y - 5.4, d, ha='center', va='top', fontsize=FS - 1.0, color=MUTED, linespacing=1.3)
        return (x, y - h, y)
    def arr(a, b):
        ax.annotate('', b, a, arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=8))
    prev = None
    for i, (st, t, d) in enumerate(steps):
        p = box(i, st, t, d, CX, y)
        if prev: arr((CX, prev[1]), (CX, p[2]))
        pos[i] = p; prev = p; y = p[1] - 4.5
        if i == decision_after:
            dh, dw = 11, 56; top = y; mid = top - dh / 2
            ax.add_patch(Polygon([(CX, top), (CX + dw / 2, mid), (CX, top - dh), (CX - dw / 2, mid)], closed=True, fc='white', ec=INK, lw=1.0))
            ax.text(CX, mid, exit_box[0], ha='center', va='center', fontsize=FS - 0.6, fontweight='bold', color=INK)
            arr((CX, prev[1]), (CX, top))
            pos['dec'] = (CX, top - dh, top, mid, dw)
            # exit to the right
            ex = CX + W / 2 + 6 + WX / 2
            ax.plot([CX + dw / 2, ex], [mid, mid], color=INK, lw=0.9)
            ax.text(CX + dw / 2 + 1.5, mid + 1.0, 'yes', fontsize=FS - 1, color=MUTED, style='italic')
            o = box('x', 'out', exit_box[1], exit_box[2], ex, mid - 6, WX)
            arr((ex, mid), (ex, mid - 6))
            ax.text(CX + 1.5, top - dh - 1.0, 'no', fontsize=FS - 1, color=MUTED, style='italic', va='top')
            prev = (CX, top - dh, top); y = top - dh - 4.5
    # loop back on the left
    lx = CX - W / 2 - 6
    a, b = pos[loop_from], pos[loop_to]
    ax.plot([CX - W / 2, lx, lx], [a[1] + (a[2] - a[1]) / 2, a[1] + (a[2] - a[1]) / 2, b[1] + (b[2] - b[1]) / 2], color=INK, lw=0.9)
    arr((lx, b[1] + (b[2] - b[1]) / 2), (CX - W / 2, b[1] + (b[2] - b[1]) / 2))
    ax.text(lx - 1.2, (a[1] + b[2]) / 2, 'next generation', rotation=90, ha='right', va='center', fontsize=FS - 1, style='italic', color=MUTED)
    ymin = prev[1]
    ax.text(CX + 20, ymin - 5, foot, ha='center', va='top', fontsize=FS - 1.4, style='italic', color=MUTED, linespacing=1.3)
    ax.set_xlim(lx - 6, CX + W / 2 + 6 + WX + 1); ax.set_ylim(ymin - 14, 102); ax.set_aspect('equal')
    fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.04, facecolor='white'); plt.close(fig)


odir = sys.argv[1] if len(sys.argv) > 1 else 'results/multi_dataset/figs'
# Figure 1: GA feature selection (ga_feature_selection.run_ga_feature_selection, as called in run_level)
draw([
    ('io', 'Input', 'scaled features of observed train rows\noutside V; target f_max (not a gene)'),
    ('init', '1. Initial population (N = 30)', 'binary, 1 gene = 1 feature, ~ Bernoulli(0.5)\nno mandatory gene; an empty chromosome\ngets 1 random gene set to 1'),
    ('eval', '2. Proxy fitness (minimised)', 'Ridge(α = 1), one 75/25 split of these rows\nRMSE_val × (1 + 0.01 × share of features)'),
    ('ops', '3. Elitism', 'best 2 chromosomes copied unchanged'),
    ('ops', '4. Tournament selection (k = 3)', 'two parents per child'),
    ('ops', '5. Uniform crossover (Pc = 0.7)', ''),
    ('ops', '6. Bit-flip mutation (Pm = 0.02/gene)', ''),
    ('ops', '7. New population (N = 30)', '2 elites + 28 children'),
], loop_from=7, loop_to=2, decision_after=2,
    exit_box=('generation = 20 ?', 'Best chromosome', 'selected features\n→ imputer, step (4)\nof Fig. 3'),
    foot='Fixed budget of 20 generations; no early stopping,\nno final cross-validation step.',
    out=f'{odir}/fig1_ga_fs.png')
# Figure 2: GA for the neutrosophic chromosome (neutro_protocol.ga_fit + fitness)
draw([
    ('io', 'Input: validation set V', 'x̂_V, true f_max on V, groups (K = 5)'),
    ('init', '1. Initial population (N = 30)', 'θ = (T_k, I_k, F_k), k = 1..5\n15 real genes ~ U(0, 1)'),
    ('eval', '2. Fitness on V (minimised)', 'c = x̂(1 + αT − γF),  h = βI|x̂|\nNRMSE(c) + λ|PICP − 0.9|\n+ η mean_k(T_k² + F_k²),  λ = 1, η = 0.01'),
    ('ops', '3. Elitism', 'best individual copied unchanged'),
    ('ops', '4. Tournament selection (k = 3)', 'two parents per child'),
    ('ops', '5. Uniform crossover (0.5/gene)', ''),
    ('ops', '6. Gaussian mutation', 'p = 0.02/gene, σ = 0.1, clipped to [0, 1]'),
    ('ops', '7. New population (N = 30)', '1 elite + 29 children'),
], loop_from=7, loop_to=2, decision_after=2,
    exit_box=('generation = 50 ?', 'θ* = best individual', 'frozen, applied to\nmasked test rows\n(step 8 of Fig. 3)'),
    foot='Fixed budget of 50 generations, constant N;\nno stopping rule on RMSE/MAE/R².',
    out=f'{odir}/fig2_ga_neutro.png')
