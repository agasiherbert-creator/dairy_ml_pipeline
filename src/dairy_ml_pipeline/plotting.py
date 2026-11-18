import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from scipy.signal import savgol_filter
from scipy.interpolate import make_interp_spline

FS_TICK, FS_SMALL, FS_LABEL, FS_TITLE, FS_PANEL = 7.5, 7.0, 8.5, 10.0, 11.0
INK, MID, GRID, BG = '#0F172A', '#475569', '#CBD5E1', '#FAFAFA'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'Liberation Sans'],
    'font.size': FS_TICK,
    'axes.labelsize': FS_LABEL,
    'axes.titlesize': FS_TITLE,
    'xtick.labelsize': FS_TICK,
    'ytick.labelsize': FS_TICK,
    'legend.fontsize': FS_SMALL,
    'axes.linewidth': 0.7,
    'axes.edgecolor': '#94A3B8',
    'xtick.color': MID,
    'ytick.color': MID,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'figure.dpi': 150,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.08,
})

PALETTE = {
    'Ethiopia': {'main': '#1D4ED8', 'soft': '#DBEAFE'},
    'Kenya':    {'main': '#D97706', 'soft': '#FEF3C7'},
    'Tanzania': {'main': '#059669', 'soft': '#D1FAE5'},
    'Uganda':   {'main': '#7C3AED', 'soft': '#EDE9FE'},
}
COUNTRIES = ['Ethiopia', 'Kenya', 'Tanzania', 'Uganda']

FIGSIZE_MILK, RATIOS_MILK = (21.0, 8.5), [0.8, 2.4, 0.8]
FIGSIZE_WEIGHT, RATIOS_WEIGHT = (17.5, 7.4), [1.15, 2.45, 1.40]

MILK_PHASES = [(0, 4, '#F8FAFC', 'Early Rise'), (4, 12, '#F1F5F9', 'Peak Window'),
               (12, 32, '#FAFAFA', 'Mid-Lactation Sustained'),
               (32, 44, '#FEFCE8', 'Late-Lactation to 305d'), (44, 53, '#FFF7ED', 'Extended')]
WEIGHT_PHASES = [(0, 12, '#F8FAFC', 'Calf\n(0–12m)'), (12, 24, '#F1F5F9', 'Heifer\n(12–24m)'),
                 (24, 48, '#FAFAFA', 'Young Cow\n(24–48m)'), (48, 96, '#FEFCE8', 'Mature Cow\n(48–96m)'),
                 (96, 150, '#FFF7ED', 'Extended\n(>96m)')]
WEEKS_305 = 44

def style_axis(ax, title=None, xlabel=None, ylabel=None, grid='y'):
    ax.set_facecolor('#FFFFFF')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis=grid, linestyle='--', alpha=0.35, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, fontsize=FS_TITLE, fontweight='bold', color=INK, loc='left', pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FS_LABEL, fontweight='bold', labelpad=6)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FS_LABEL, fontweight='bold', labelpad=6)

def country_label(c, n_dict, newline=False):
    return f"{c}{chr(10) if newline else ' '}(n={n_dict[c]:,})"

def smooth_curve(x, y, window=9, poly=2, num=300):
    window = min(window, len(y) - (1 - len(y) % 2))
    y_s = savgol_filter(y, window_length=window, polyorder=poly)
    x_f = np.linspace(x.min(), x.max(), num)
    return x_f, make_interp_spline(x, y_s, k=3)(x_f)

def spread_labels(values, min_dist):
    items = sorted(values.items(), key=lambda kv: kv[1])
    ys = [v for _, v in items]
    for _ in range(100):
        moved = False
        for i in range(len(ys) - 1):
            gap = ys[i + 1] - ys[i]
            if gap < min_dist:
                ys[i] -= (min_dist - gap) / 2
                ys[i + 1] += (min_dist - gap) / 2
                moved = True
        if not moved:
            break
    return {k: ys[i] for i, (k, _) in enumerate(items)}

def draw_phases(ax, phases, label_y, fontsize=FS_SMALL, alpha=0.7):
    for x0, x1, color, label in phases:
        ax.axvspan(x0, x1, color=color, alpha=alpha, zorder=0)
        ax.text((x0 + x1) / 2, label_y, label, ha='center', va='top',
                fontsize=fontsize, color='#64748B', fontweight='semibold', linespacing=1.1)

def save_figure(fig, out_prefix, formats=('png', 'pdf', 'svg'), show=False):
    os.makedirs(os.path.dirname(out_prefix) or '.', exist_ok=True)
    for fmt in formats:
        fig.savefig(f"{out_prefix}.{fmt}", format=fmt, facecolor=fig.get_facecolor())
    if show:
        plt.show()
    plt.close(fig)
    print(f"  -> Saved {out_prefix}.{{{','.join(formats)}}}")

def load_Milk_data(path="UpdatedMilk.csv"):
    Milk = pd.read_csv(path)
    result_df = Milk.groupby(['Country', 'LactationWeek'], as_index=False).agg(
        MeanMilk=('TotalMilk', 'mean'),
        StdMilk=('TotalMilk', 'std'),
        CountMilk=('TotalMilk','count')
    )
    return result_df, Milk

def create_milk_figure(df, milk, out_prefix='plots/Figure_Milk', row_labels=False, show=True):
    N_MILK = df.groupby('Country')['CountMilk'].sum().to_dict()
    fig = plt.figure(figsize=FIGSIZE_MILK, facecolor=BG)
    gs = fig.add_gridspec(1, 3, width_ratios=RATIOS_MILK, wspace=0.34,
                          left=0.045, right=0.985, top=0.90, bottom=0.11)

    rows = gs[0].subgridspec(len(COUNTRIES), 1, hspace=0.12)
    axes, ymax = [], milk['TotalMilk'].quantile(0.995)

    for i, c in enumerate(COUNTRIES):
        ax = fig.add_subplot(rows[i], sharex=axes[0] if axes else None, sharey=axes[0] if axes else None)
        axes.append(ax)
        col, soft = PALETTE[c]['main'], PALETTE[c]['soft']

        by_week = {w: g.values for w, g in milk.loc[milk['Country'] == c].groupby('LactationWeek')['TotalMilk']}
        weeks = sorted(by_week)

        ax.boxplot([by_week[w] for w in weeks], positions=weeks, widths=0.55,
                   patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor=soft, edgecolor=col, linewidth=0.5),
                   whiskerprops=dict(color=col, linewidth=0.5),
                   capprops=dict(color=col, linewidth=0.5),
                   medianprops=dict(color=col, linewidth=0.8))
        ax.plot(weeks, [by_week[w].mean() for w in weeks], color=col, lw=1.15, marker='o', ms=2.5, zorder=4)

        style_axis(ax, grid='y')
        ax.set_ylim(0, ymax * 1.05)
        if row_labels:
            ax.text(0.01, 0.92, c, transform=ax.transAxes, fontsize=FS_LABEL, fontweight='bold', color=col, va='top')
        if i < len(COUNTRIES) - 1:
            ax.tick_params(labelbottom=False)

    ticks = np.arange(0, 54, 4)
    axes[-1].set_xticks(ticks)
    axes[-1].set_xticklabels(ticks)
    axes[-1].set_xlabel("Lactation Week", fontsize=FS_LABEL, fontweight='bold', labelpad=6)
    axes[1].set_ylabel("Daily Milk Yield (L / cow / day)", fontsize=FS_LABEL, fontweight='bold', labelpad=6)
    axes[0].set_title("Weekly Distribution with Mean", fontsize=FS_TITLE, fontweight='bold', color=INK, loc='left', pad=10)

    ax1 = fig.add_subplot(gs[1])
    style_axis(ax1, "Cross-Country Lactation Chronology", "Lactation Week", "Daily Milk Yield (L / cow / day)")
    draw_phases(ax1, MILK_PHASES, label_y=14.8)

    cum_305 = {}
    for c in COUNTRIES:
        col = PALETTE[c]['main']
        sub = df[df['Country'] == c].sort_values('LactationWeek')
        w, y = sub['LactationWeek'].values, sub['MeanMilk'].values
        w_f, y_f = smooth_curve(w, y, window=9)

        ax1.scatter(w, y, color=col, s=8, alpha=0.30, zorder=3, edgecolors='none')
        ax1.plot(w_f, y_f, color=col, lw=1.15, zorder=4, solid_capstyle='round')
        pk = np.argmax(y)
        ax1.plot(w[pk], y[pk], 'o', color=col, ms=4.0, zorder=6, markeredgecolor='white', markeredgewidth=0.8)
        ax1.text(54.0, y_f[-1], f" {c} ({y_f[-1]:.1f})", va='center', ha='left', fontsize=FS_LABEL, fontweight='bold', color=col, zorder=7)
        cum_305[c] = np.sum(y[:WEEKS_305] * 7.0)

    ax1.axvline(WEEKS_305, color='#EF4444', ls='--', lw=0.9, alpha=0.8, zorder=2)
    ax1.text(WEEKS_305 + 0.3, 4.3, "305-Day\nStandard", color='#DC2626', fontsize=FS_SMALL, fontweight='bold')
    ax1.set_xlim(-1, 62)
    ax1.set_ylim(4.0, 15.5)

    ax2 = fig.add_subplot(gs[2])
    style_axis(ax2, "305-Day Cumulative Output", "305-Day Yield (L / cow)", grid='x')

    order = sorted(cum_305, key=cum_305.get)
    vals = [cum_305[c] for c in order]
    vmax = max(vals)
    bars = ax2.barh(range(len(order)), vals, height=0.5, alpha=0.85, edgecolor='none', color=[PALETTE[c]['main'] for c in order])
    for bar in bars:
        v, yc = bar.get_width(), bar.get_y() + bar.get_height() / 2
        ax2.text(v - 0.015 * vmax, yc, f"{int(v):,} L", va='center', ha='right', fontsize=FS_TICK, fontweight='bold', color='white')
        ax2.text(v + 0.01 * vmax, yc, f"{v / vmax * 100:.0f}%", va='center', ha='left', fontsize=FS_TICK, color=MID)
    ax2.set_yticks(range(len(order)))
    ax2.set_yticklabels([country_label(c, N_MILK) for c in order], fontsize=FS_TICK, fontweight='bold', color='#1E293B')
    ax2.set_xlim(0, vmax * 1.18)

    save_figure(fig, out_prefix, show=show)

MILESTONES = [12, 24, 48, 150]
MS_LABELS = ['12m (Yearling)', '24m (Heifer)', '48m (Adult)', '150m (Mature)']
MS_COLORS = ['#64748B', '#F59E0B', '#3B82F6', '#10B981']
ABOVE = {12, 48}
GIRTH = 'Weight(cm)'
QS = [5, 25, 50, 75, 95]

def load_weight_data(path='UpdatedWeight.csv'):
    raw = pd.read_csv(path).dropna(subset=['countryId', 'AgeinMonths', GIRTH])
    binned = raw.groupby(['countryId', 'AgeinMonths'], as_index=False).agg(
        MeanWeight=(GIRTH, 'mean'),
        StdWeight=(GIRTH, 'std'),
        CountWeight=(GIRTH, 'count'),
    )
    return binned, raw

def draw_raincloud(ax, raw, seed=42, kde_max=20000, n_dots=180):
    rng = np.random.default_rng(seed)
    n_by_country = raw.groupby('countryId')[GIRTH].size().to_dict()
    grid = np.linspace(40, 225, 400)

    for pos, c in enumerate(COUNTRIES, start=1):
        col, soft = PALETTE[c]['main'], PALETTE[c]['soft']
        data = raw.loc[raw['countryId'] == c, GIRTH].to_numpy()
        kde_data = rng.choice(data, size=min(kde_max, len(data)), replace=False)
        dens = gaussian_kde(kde_data)(grid)
        ax.fill_betweenx(grid, pos, pos + dens / dens.max() * 0.35, color=soft, edgecolor=col, lw=1.0, alpha=0.88, zorder=2)

        dots = rng.choice(data, size=min(n_dots, len(data)), replace=False)
        ax.scatter(pos + rng.uniform(-0.30, -0.06, len(dots)), dots, s=4.5, color=col, alpha=0.32, edgecolors='none', zorder=2)

        q = np.percentile(data, QS)
        stats = [dict(whislo=q[0], q1=q[1], med=q[2], q3=q[3], whishi=q[4], mean=data.mean(), fliers=[])]
        ax.bxp(stats, positions=[pos - 0.02], widths=0.10, patch_artist=True, showmeans=True, showfliers=False,
               boxprops=dict(facecolor='#FFFFFF', edgecolor=col, linewidth=1.1),
               whiskerprops=dict(color='#1E293B', linewidth=0.9),
               capprops=dict(color='#1E293B', linewidth=0.9),
               medianprops=dict(color=INK, linewidth=1.4),
               meanprops=dict(marker='D', markeredgecolor='#DC2626', markerfacecolor='#DC2626', markersize=3.8))

    style_axis(ax, 'Heart Girth Distribution', ylabel='Heart Girth (cm / cow)')
    ax.set_xticks(range(1, len(COUNTRIES) + 1))
    ax.set_xticklabels([country_label(c, n_by_country, newline=True) for c in COUNTRIES], fontsize=FS_TICK, fontweight='bold', color='#1E293B')
    ax.set_xlim(0.4, len(COUNTRIES) + 0.6)
    ax.set_ylim(40, 225)

def draw_growth_trajectories(ax, df, min_n=1):
    style_axis(ax, 'Cross-Country Growth', 'Age (Months)', 'Heart Girth (cm / cow)')
    draw_phases(ax, WEIGHT_PHASES, label_y=198.5, alpha=0.75)

    ends = {}
    for c in COUNTRIES:
        col = PALETTE[c]['main']
        sub = df[(df['countryId'] == c) & (df['CountWeight'] >= min_n)].sort_values('AgeinMonths')
        x, y = sub['AgeinMonths'].values, sub['MeanWeight'].values
        x_f, y_f = smooth_curve(x, y, window=15)

        ax.scatter(x, y, color=col, s=10, alpha=0.30, zorder=3, edgecolors='none')
        ax.plot(x_f, y_f, color=col, lw=2.2, zorder=4, solid_capstyle='round')
        pk = np.argmax(y)
        ax.plot(x[pk], y[pk], 'o', color=col, ms=4.8, zorder=6, markeredgecolor='white', markeredgewidth=1.0)
        ends[c] = (x_f[-1], y_f[-1])

    targets = spread_labels({c: p[1] for c, p in ends.items()}, min_dist=8.5)
    for c in COUNTRIES:
        col, (ex, ey) = PALETTE[c]['main'], ends[c]
        ax.plot([ex, 151.5], [ey, targets[c]], color=col, lw=0.75, alpha=0.85, zorder=5)
        ax.plot([ex], [ey], 'o', color=col, ms=3.0, zorder=6)
        ax.text(152.5, targets[c], f"{c} ({ey:.1f})", va='center', ha='left', fontsize=FS_LABEL, fontweight='bold', color=col, zorder=7)

    ax.set_xlim(-2, 178)
    ax.set_ylim(68.0, 204.0)
    ax.set_xticks([0, 24, 48, 72, 96, 120, 150])

def draw_milestone_dumbbell(ax, df, label_width=11.0):
    n_by_country = df.groupby('countryId')['CountWeight'].sum().to_dict()
    y_pos = np.arange(len(COUNTRIES))[::-1] * 1.25

    for yp, c in zip(y_pos, COUNTRIES):
        series = df[df['countryId'] == c].set_index('AgeinMonths')['MeanWeight']
        missing = [m for m in MILESTONES if m not in series.index]
        if missing:
            continue
        w_vals = [series[m] for m in MILESTONES]

        ax.plot([w_vals[0], w_vals[-1]], [yp, yp], color='#E2E8F0', lw=3.5, zorder=2)
        ax.plot([w_vals[0], w_vals[-1]], [yp, yp], color=PALETTE[c]['main'], lw=1.5, alpha=0.6, zorder=3)
        for w, col in zip(w_vals, MS_COLORS):
            ax.plot(w, yp, 'o', color=col, ms=7.5, markeredgecolor=INK, markeredgewidth=1.0, zorder=5)

        sides = {+1: [], -1: []}
        for w, m in zip(w_vals, MILESTONES):
            sides[+1 if m in ABOVE else -1].append(w)
        for side, ws in sides.items():
            ws = sorted(ws)
            for j, w in enumerate(ws):
                nxt = j + 1 < len(ws) and ws[j + 1] - w < label_width
                prv = j > 0 and w - ws[j - 1] < label_width
                ha, dx = ('right', -1.5) if nxt and not prv else ('left', 1.5) if prv and not nxt else ('center', 0)
                ax.text(w + dx, yp + side * 0.30, f"{w:.0f} cm", ha=ha, va='center', fontsize=FS_SMALL, fontweight='bold', color='#1E293B', zorder=6,
                        bbox=dict(boxstyle='round,pad=0.15', fc='#FFFFFF', ec='none', alpha=0.9))

    style_axis(ax, 'Ontogenetic Milestone Progression', 'Heart Girth at Milestone (cm)', grid='x')
    ax.set_yticks(y_pos)
    ax.set_yticklabels([country_label(c, n_by_country, newline=True) for c in COUNTRIES], fontsize=FS_TICK, fontweight='bold', color='#1E293B')
    ax.set_xlim(95, 192)
    ax.set_ylim(-0.8, y_pos[0] + 0.8)

    for lab, col in zip(MS_LABELS, MS_COLORS):
        ax.plot([], [], 'o', color=col, markeredgecolor=INK, markeredgewidth=0.8, label=lab)
    ax.legend(loc='upper center', bbox_to_anchor=(0.35, 0.1), ncol=2, frameon=True, framealpha=0.95, facecolor='#F8FAFC', edgecolor=GRID, title='Developmental Milestones', title_fontsize=FS_SMALL)

def create_weight_figure(binned, raw, out_prefix='plots/Figure_Weight', show=False):
    fig = plt.figure(figsize=FIGSIZE_WEIGHT, facecolor=BG)
    gs = fig.add_gridspec(1, 3, width_ratios=RATIOS_WEIGHT, wspace=0.26, left=0.045, right=0.975, top=0.92, bottom=0.09)
    ax1, ax2, ax3 = (fig.add_subplot(gs[i]) for i in range(3))

    draw_raincloud(ax1, raw)
    draw_growth_trajectories(ax2, binned)
    draw_milestone_dumbbell(ax3, binned)

    save_figure(fig, out_prefix, show=show)

def load_breed_data(path='barplot.csv'):
    df = pd.read_csv(path).dropna(subset=['mainBreed', 'Country', 'proportion'])
    wide = df.pivot_table(index='mainBreed', columns='Country', values='proportion', aggfunc='sum')
    wide = wide.reindex(columns=COUNTRIES)
    return wide.loc[wide.mean(axis=1).sort_values(ascending=False).index]

def draw_breed_bars(ax, wide, show_values=True):
    n_c = len(COUNTRIES)
    bar_w = 0.8 / n_c
    x = np.arange(len(wide))

    for k, c in enumerate(COUNTRIES):
        vals = wide[c].values
        pos = x + (k - (n_c - 1) / 2) * bar_w
        ok = np.isfinite(vals) & (vals > 0)
        ax.bar(pos[ok], vals[ok], width=bar_w * 0.92, color=PALETTE[c]['main'], edgecolor='none', label=c, zorder=3)
        if show_values:
            for xi, v in zip(pos[ok], vals[ok]):
                ax.annotate(f"{v:.1f}", (xi, v), xytext=(0, 2), textcoords='offset points', ha='center', va='bottom', rotation=90, fontsize=FS_SMALL - 1, color=MID)

    style_axis(ax, xlabel='Main breed', ylabel='Proportion (%)', grid='y')
    ax.set_yscale('log')
    ymin = np.nanmin(wide.values[wide.values > 0])
    ymax = np.nanmax(wide.values)
    ax.set_ylim(ymin / 2, ymax * 6)
    ax.set_xticks(x)
    ax.set_xticklabels(wide.index, rotation=45, ha='right', fontsize=FS_TICK)
    ax.set_xlim(-0.6, len(wide) - 0.4)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=n_c, frameon=False, handlelength=1.0, columnspacing=1.5, fontsize=FS_TICK, title=None)

def create_breed_figure(path='barplot.csv', out_prefix='plots/Figure_Breeds', show_values=True, show=False):
    wide = load_breed_data(path)
    fig, ax = plt.subplots(figsize=(11.0, 5.0), facecolor=BG)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.90, bottom=0.22)
    draw_breed_bars(ax, wide, show_values)
    save_figure(fig, out_prefix, show=show)

if __name__ == '__main__':
    print("Plots script ready.")
