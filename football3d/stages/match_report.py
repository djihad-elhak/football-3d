"""Draw the match report.

Runs inside the shared namespace of `football3d.pipeline`.
"""

# ruff: noqa: F821
import matplotlib as mpl
from matplotlib.patches import Rectangle, Circle, Arc

INK, INK2, GRID_C, AX_C = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
TC = {0: '#257de0', 1: '#f47230'}
TN = {0: TEAM_NAMES[0], 1: TEAM_NAMES[1]}


def pitch2d(ax):
    kw = dict(fill=False, ec=AX_C, lw=1.1)
    ax.add_patch(Rectangle((-HL, -HW), 2 * HL, 2 * HW, **kw))
    ax.plot([0, 0], [-HW, HW], c=AX_C, lw=1.1)
    ax.add_patch(Circle((0, 0), 9.15, **kw))
    for s in (-1, 1):
        ax.add_patch(Rectangle((s * HL, -20.16), -s * 16.5, 40.32, **kw))
        ax.add_patch(Rectangle((s * HL, -9.16), -s * 5.5, 18.32, **kw))
        ax.add_patch(Rectangle((s * HL, -3.66), s * 2, 7.32, **kw))
    ax.set_xlim(-56, 56)
    ax.set_ylim(-36, 36)
    ax.set_aspect('equal')
    ax.axis('off')


def clean_ax(ax):
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(AX_C)
    ax.tick_params(length=0, colors=INK2, labelsize=10)


with mpl.rc_context({'font.family': 'DejaVu Sans', 'text.color': INK, 'axes.labelcolor': INK2}):
    fig = plt.figure(figsize=(19.2, 21), dpi=100, facecolor='white')
    gs = fig.add_gridspec(
        4,
        2,
        height_ratios=[0.42, 6.6, 7.4, 1.5],
        hspace=0.27,
        wspace=0.10,
        left=0.045,
        right=0.965,
        top=0.965,
        bottom=0.035,
    )
    h_ = fig.add_subplot(gs[0, :])
    h_.axis('off')
    h_.text(0, 0.75, 'Match report', fontsize=26, weight='bold', va='center')
    h_.text(
        0,
        -0.15,
        f"{NF*dt:.0f} seconds analysed. Ball position known in {BALLST['ball_seen_pct']}% of the time. Numbers are track numbers from the 3D video, not shirt numbers.",
        fontsize=12.5,
        color=INK2,
        va='center',
    )
    # team table
    ax = fig.add_subplot(gs[1, 0])
    ax.axis('off')
    ax.set_xlim(0, 1)
    rows = [
        ('Possession, %', 'possession_pct'),
        ('Passes', 'passes'),
        ('Passes completed', 'passes_completed'),
        ('Pass accuracy, %', 'pass_accuracy_pct'),
        ('Average pass, m', 'avg_pass_m'),
        ('Shots', 'shots'),
        ('Goals', 'goals'),
        ('Fastest shot, km/h', 'fastest_shot_kmh'),
        ('Balls won', 'balls_won'),
        ('Offside positions at a pass', 'offside_positions'),
        ('Distance run, m', 'distance_m'),
        ('High-speed running, m', 'high_speed_m'),
        ('Sprints', 'sprints'),
        ('Top speed, km/h', 'top_speed_kmh'),
        ('Team width, m', 'width_m'),
        ('Team length, m', 'length_m'),
        ('Defensive line height, m', 'defensive_line_m'),
        ('Space controlled, %', 'space_control_pct'),
    ]
    n_ = len(rows)
    ax.set_ylim(n_ + 0.3, -1.6)
    ax.text(0.5, -1.45, 'Team comparison', fontsize=16, weight='bold', ha='center')
    for g, x in ((0, 0.10), (1, 0.90)):
        ax.add_patch(Rectangle((x - 0.055, -0.72), 0.022, 0.42, color=TC[g]))
        ax.text(x - 0.02, -0.5, TN[g], fontsize=13, weight='bold', va='center')
    for i, (lab, key) in enumerate(rows):
        v = [TEAMS.loc[key, c] for c in 'AB']
        ok_ = [z is not None and z == z for z in v]
        f_ = lambda z: '–' if z is None or z != z else f'{z:g}'
        ax.text(0.5, i + 0.33, lab, ha='center', va='center', fontsize=12, color=INK2)
        ax.axhline(i + 0.83, c=GRID_C, lw=0.8)
        top_ = max([float(z) for z, o in zip(v, ok_) if o] + [1e-9])
        for g, x, sg in ((0, 0.33, -1), (1, 0.67, 1)):
            if ok_[g] and float(v[g]) > 1e-6:
                ax.add_patch(Rectangle((x, i + 0.16), sg * 0.17 * float(v[g]) / top_, 0.34, color=TC[g]))
            ax.text(
                0.10 if g == 0 else 0.90,
                i + 0.33,
                f_(v[g]),
                ha='center',
                va='center',
                fontsize=13,
                weight='bold',
            )
    # passes and shots on the pitch
    ax = fig.add_subplot(gs[1, 1])
    pitch2d(ax)
    ax.set_title('Passes, shots and average positions', fontsize=16, weight='bold', loc='left')
    for k in range(NT):
        if SQUAD[k] < 0:
            continue
        x, y = np.nanmean(PS[k], 0)
        ax.scatter(x, y, s=210, color=TC[SQUAD[k]], ec='white', lw=1.6, zorder=3, alpha=0.95)
        ax.text(
            x,
            y - 0.1,
            NAME[k],
            ha='center',
            va='center',
            fontsize=8.5,
            color='white',
            weight='bold',
            zorder=4,
        )
    for e in PAS + SHO:
        a = BALL[e['frame'], :2]
        q = min(NF - 1, e['frame'] + int(round(e['duration_s'] * FPS)))
        b_ = BALL[q, :2]
        good_ = e['result'] in ('completed', 'goal') or 'on target' in e['result']
        if np.isnan(a[0] + b_[0]):
            continue
        ax.annotate(
            '',
            b_,
            a,
            arrowprops=dict(
                arrowstyle='-|>',
                color=TC[e['team']],
                lw=3.2 if e['type'] == 'shot' else 1.8,
                ls='-' if good_ else (0, (3, 2)),
                shrinkA=0,
                shrinkB=0,
            ),
            zorder=5,
        )
    from matplotlib.lines import Line2D

    ax.legend(
        handles=[
            Line2D([], [], marker='o', ls='', color=TC[0], ms=10, label=TN[0]),
            Line2D([], [], marker='o', ls='', color=TC[1], ms=10, label=TN[1]),
            Line2D([], [], color=INK2, lw=1.8, label='completed pass'),
            Line2D([], [], color=INK2, lw=1.8, ls=(0, (3, 2)), label='lost or missed'),
            Line2D([], [], color=INK2, lw=3.6, label='shot'),
        ],
        loc='upper center',
        bbox_to_anchor=(0.5, 0.03),
        ncol=5,
        frameon=False,
        fontsize=11,
        labelcolor=INK2,
    )
    # players
    q = PLAYERS[PLAYERS.role != 'official'].copy()
    q['g'] = q.team.map({'A': 0, 'B': 1})
    for col, (key, title) in enumerate(
        (('distance_m', 'Distance run per player, m'), ('top_speed_kmh', 'Top speed per player, km/h'))
    ):
        ax = fig.add_subplot(gs[2, col])
        d_ = q.sort_values(['g', key], ascending=[True, False]).reset_index(drop=True)
        y = np.arange(len(d_)) + (d_.g == 1) * 0.8
        ax.barh(y, d_[key], height=0.68, color=[TC[g] for g in d_.g])
        ax.set_yticks(y, [('GK ' if r == 'goalkeeper' else '') + str(p) for p, r in zip(d_.player, d_.role)])
        ax.invert_yaxis()
        clean_ax(ax)
        ax.xaxis.grid(True, color=GRID_C, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=16, weight='bold', loc='left', pad=12)
        for yy, z in zip(y, d_[key]):
            ax.text(z, yy, f' {z:g}', va='center', fontsize=10, color=INK)
        ax.legend(
            handles=[Rectangle((0, 0), 1, 1, color=TC[g], label=TN[g]) for g in (0, 1)],
            loc='upper right',
            bbox_to_anchor=(1, 1.06),
            ncol=2,
            frameon=False,
            fontsize=11,
            labelcolor=INK2,
        )
    # timeline
    ax = fig.add_subplot(gs[3, :])
    clean_ax(ax)
    ax.set_xlim(0, NF * dt)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_title('Who has the ball, and every kick', fontsize=16, weight='bold', loc='left', pad=14)
    ax.set_xlabel('time, s', fontsize=11)
    for g in (0, 1):
        for a, b in runs(last == g, 0):
            ax.add_patch(Rectangle((a * dt, 0.08), (b - a) * dt, 0.34, color=TC[g], alpha=0.30, lw=0))
    for a, b, k in CTRL:
        ax.add_patch(Rectangle((a * dt, 0.08), (b - a + 1) * dt, 0.34, color=TC[SQUAD[k]], lw=0))
        (b - a) * dt > NF * dt * 0.012 and ax.text(
            (a + b + 1) / 2 * dt,
            0.25,
            NAME[k],
            ha='center',
            va='center',
            fontsize=9.5,
            color='white',
            weight='bold',
        )
    last_x = -9
    for e in EV:
        x = e['frame'] * dt
        ax.plot([x, x], [0.42, 0.62], c=INK2, lw=1)
        if x - last_x > NF * dt * 0.055:
            ax.text(
                x,
                0.68,
                f"{e['type']}\n{e['speed_kmh']:.0f} km/h" if e['type'] != 'tackle' else 'ball won',
                ha='center',
                va='bottom',
                fontsize=9.5,
                color=INK2,
                linespacing=1.25,
            )
            last_x = x
    fig.savefig(out / 'match_report.png')
    plt.show()
pd.set_option('display.max_columns', 60)
print(BALLST)
display(TEAMS)
display(EVT)
display(PLAYERS)
