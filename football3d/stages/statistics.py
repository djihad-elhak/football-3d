"""Match statistics from the tracks and touches.

Runs inside the shared namespace of `football3d.pipeline`.
"""

# ruff: noqa: F821
# ---- roles and attacking direction
dt = 1 / FPS
POS = RJ[:, :, 2, :2]
NAME = {k: str(PLAYER_NAMES.get(k + 1, k + 1)) for k in range(NT)}
mx = np.array([np.nanmedian(POS[k][:, 0]) if ON[k].any() else 0.0 for k in range(NT)])
my = np.array([np.nanmedian(POS[k][:, 1]) if ON[k].any() else 0.0 for k in range(NT)])
fld = {g: [k for k in range(NT) if TEAM[k] == g and abs(mx[k]) < HL - 14] for g in (0, 1)}
SIDE = {0: 0, 1: 0}  # +1: this team attacks towards +x
if fld[0] and fld[1]:
    d_ = np.mean(mx[fld[0]]) - np.mean(mx[fld[1]])
    SIDE = {0: -1 if d_ > 0 else 1, 1: 1 if d_ > 0 else -1}
KEEP = {}  # goalkeeper: the last man in front of each goal, whatever the colour of the shirt
for s_ in (-1, 1):
    c = [k for k in range(NT) if mx[k] * s_ > HL - 20 and abs(my[k]) < 20 and np.ptp(POS[k][ON[k], 0]) < 25]
    if c and SIDE[0]:
        k = max(c, key=lambda z: mx[z] * s_ + 0.02 * ON[z].sum())
        KEEP[k] = 0 if SIDE[0] == -s_ else 1
ROLE = ['goalkeeper' if k in KEEP else 'player' if TEAM[k] >= 0 else 'official' for k in range(NT)]
SQUAD = [KEEP.get(k, TEAM[k]) for k in range(NT)]  # SQUAD: 0 or 1, or -1 for officials

# ---- running
VEL = np.full((NT, NF, 2), np.nan)
ACC = np.full((NT, NF), np.nan)
PS = POS.copy()
for k in range(NT):
    i = np.where(ON[k])[0]
    if len(i) < 8:
        continue
    p = smooth(POS[k, i], W(0.5))
    v = np.gradient(p, axis=0) * FPS
    v = smooth(v, W(0.4))
    PS[k, i] = p
    VEL[k, i] = v
    ACC[k, i] = smooth(np.gradient(np.linalg.norm(v, axis=1))[:, None] * FPS, W(0.4))[:, 0]
SPD = np.linalg.norm(VEL, axis=2)
KMH = 3.6
BANDS = [
    ('walk', 0, 7.2),
    ('jog', 7.2, 14.4),
    ('run', 14.4, 19.8),
    ('high_speed', 19.8, 25.2),
    ('sprint', 25.2, 99),
]  # km/h, the usual limits


def runs(mask, least):
    'separate periods of at least `least` seconds'
    m = np.r_[0, mask.astype(int), 0]
    a, b = np.where(np.diff(m) == 1)[0], np.where(np.diff(m) == -1)[0]
    return [(x, y) for x, y in zip(a, b) if (y - x) * dt >= least]


# ---- who has the ball?
BV = np.full((NF, 3), np.nan)
BV[:] = BVEL
BS = np.linalg.norm(BV, axis=1)
near_d = np.full((NT, NF), 9e9)
for k in range(NT):
    if SQUAD[k] >= 0:
        near_d[k] = np.nan_to_num(
            np.linalg.norm(RJ[k][:, [9, 10, 17, 18, 8, 16, 0, 1]] - BALL[:, None], axis=2).min(1), nan=9e9
        )
OWNER = np.full(NF, -1)
for f in range(NF):
    if not have[f]:
        continue
    k = int(near_d[:, f].argmin())
    rel = np.linalg.norm(BV[f, :2] - np.nan_to_num(VEL[k, f])) if not np.isnan(BV[f, 0]) else 0
    if near_d[k, f] < 0.6 and rel < 2.5:
        OWNER[f] = k
for a, b in runs(
    OWNER >= 0, 0
):  # near a player, but never touched: only the ball at his feet for some time counts
    if (b - a) * dt < 0.3:
        OWNER[a:b] = -1
HIT = {}
for t_, k, _ in TOUCH:
    if SQUAD[k] >= 0:
        f = int(np.clip(round(t_ * FPS), 0, NF - 1))
        HIT[f] = k
        OWNER[f] = k
for a, b in runs(OWNER < 0, 0):  # short gaps inside one player's control
    if (
        0 < a
        and b < NF
        and OWNER[a - 1] == OWNER[b]
        and (b - a) * dt < 1.4
        and near_d[OWNER[b], a:b].max() < 2.2
    ):
        OWNER[a:b] = OWNER[b]
CTRL = []  # [first frame, last frame, player]
for f in range(NF):
    if OWNER[f] < 0:
        continue
    if CTRL and CTRL[-1][2] == OWNER[f] and f - CTRL[-1][1] <= 2:
        CTRL[-1][1] = f
    else:
        CTRL.append([f, f, int(OWNER[f])])


def turned(a, b):
    'did the ball change speed or direction between frames a and b?'
    q = [BV[z] for z in (max(0, a - int(0.12 * FPS)), min(NF - 1, b + int(0.12 * FPS)))]
    return np.isnan(q[0][0] + q[1][0]) or np.linalg.norm(q[0][:2] - q[1][:2]) > 2.5


CTRL = [
    c
    for i, c in enumerate(CTRL)
    if (c[1] - c[0] + 1) * dt >= 0.16 or any(c[0] <= f <= c[1] and HIT[f] == c[2] for f in HIT) or i == 0
]  # the ball only flying past a player is not control
q_ = []
for c in CTRL:
    if (
        q_
        and q_[-1][2] == c[2]
        and (c[0] - q_[-1][1]) * dt < 1.4
        and near_d[c[2], q_[-1][1] : c[0] + 1].max() < 2.2
    ):
        q_[-1][1] = c[1]
    else:
        q_.append(list(c))
CTRL = q_


# ---- passes, shots, losses
def to_goal(f, g):
    'where would the ball cross the goal line that team g attacks?'
    if not SIDE[g] or np.isnan(BV[f, 0]) or BV[f, 0] * SIDE[g] < 3:
        return None
    t = (HL * SIDE[g] - BALL[f, 0]) / BV[f, 0]
    return abs(BALL[f, 1] + BV[f, 1] * t), t


EV = []
for i, (a, b, k) in enumerate(CTRL):
    nx = CTRL[i + 1] if i + 1 < len(CTRL) else None
    end = nx[0] if nx else NF - 1
    g = SQUAD[k]
    while end > b and not have[end]:
        end -= 1
    if end - b < 2:
        if nx and SQUAD[nx[2]] != g:
            EV.append(
                dict(
                    frame=b,
                    type='tackle',
                    player=nx[2],
                    team=SQUAD[nx[2]],
                    receiver=k,
                    result='won ball',
                    distance_m=0.0,
                    speed_kmh=0.0,
                    height_m=0.0,
                    duration_s=0.0,
                )
            )
        continue
    fl = slice(b, end + 1)
    s_ = BS[b : min(end, b + int(0.5 * FPS)) + 1]
    sp_ = float(np.nanpercentile(s_, 90)) if np.isfinite(s_).any() else 0.0
    dist = float(np.linalg.norm(BALL[end, :2] - BALL[b, :2]))
    top = float(np.nanmax(BALL[fl, 2]))
    f1 = min(b + max(2, int(0.16 * FPS)), end)
    aim = to_goal(f1, g)
    goal = False
    out_ = False
    for f in range(b + 1, end + 1):
        if have[f] and have[f - 1]:
            p0, p1 = BALL[f - 1], BALL[f]
            if abs(p0[0]) < HL <= abs(p1[0]):
                u = (HL - abs(p0[0])) / (abs(p1[0]) - abs(p0[0]))
                c = p0 + u * (p1 - p0)
                goal |= bool(abs(c[1]) < 3.66 and c[2] < 2.44 and p1[0] * (SIDE[g] or np.sign(p1[0])) > 0)
                out_ |= not goal
            elif abs(p1[1]) > HW + 0.3:
                out_ = True
    far = np.linalg.norm(BALL[b, :2] - [HL * SIDE[g], 0]) if SIDE[g] else 99
    same = nx is not None and SQUAD[nx[2]] == g
    shot = goal or (
        aim is not None
        and aim[0] < 6
        and far < 35
        and sp_ > 11
        and not (same and ROLE[nx[2]] == 'player' and dist < 0.75 * far)
    )
    if not shot and dist < 2.5 and (nx is None or nx[2] == k):
        continue
    e = dict(
        frame=b,
        type='shot' if shot else 'pass',
        player=k,
        team=g,
        receiver=nx[2] if nx else -1,
        distance_m=dist,
        speed_kmh=sp_ * KMH,
        height_m=top,
        duration_s=(end - b) * dt,
    )
    e['result'] = (
        'goal'
        if goal
        else (
            'out'
            if out_
            else (
                (
                    'saved'
                    if shot and nx and ROLE[nx[2]] == 'goalkeeper' and not same
                    else 'blocked' if shot and nx and not same else 'off target or unknown'
                )
                if shot
                else (
                    'completed'
                    if same and nx[2] != k
                    else 'own touch' if same else 'intercepted' if nx else 'end of clip'
                )
            )
        )
    )
    if (
        e['type'] == 'pass' and same and nx[2] != k
    ):  # was the receiver in an offside position when the ball was played?
        opp = sorted([PS[z, b, 0] * SIDE[g] for z in range(NT) if SQUAD[z] == 1 - g and ON[z, b]])[::-1]
        r = nx[2]
        if len(opp) >= 7 and ON[r, b]:
            m_ = PS[r, b, 0] * SIDE[g] - max(opp[1], BALL[b, 0] * SIDE[g], 0)
            e['receiver_vs_offside_line_m'] = round(float(m_), 2)
            e['offside_position'] = bool(m_ > 0.5)
    if e['type'] == 'pass':
        dn = (BALL[end, 0] - BALL[b, 0]) * SIDE[g]
        e['forward_m'] = float(dn)
        e['kind'] = ('high ' if top > 2 else 'low ') + (
            'long' if dist > 25 else 'medium' if dist > 12 else 'short'
        )
    EV.append(e)
for e in EV:  # shots that nobody stopped: extend the flight to the goal line
    if e['type'] == 'shot' and e['result'] == 'off target or unknown':
        s_ = [
            f
            for f in range(e['frame'], min(NF, e['frame'] + int(2 * FPS)))
            if have[f] and abs(BALL[f, 0]) < HL and not np.isnan(BV[f, 0]) and BV[f, 0] * SIDE[e['team']] > 3
        ]
        if s_:
            f = s_[-1]
            t = (HL * SIDE[e['team']] - BALL[f, 0]) / BV[f, 0]
            y_, z_ = BALL[f, 1] + BV[f, 1] * t, BALL[f, 2] + BV[f, 2] * t - 4.905 * t * t
            e['result'] = (
                'on target (estimated)'
                if abs(y_) < 3.7 and z_ < 2.5 and t < 1.2
                else 'off target (estimated)' if t < 1.2 else 'unknown'
            )
    if e['type'] == 'shot':
        e['goal_distance_m'] = float(np.linalg.norm(BALL[e['frame'], :2] - [HL * SIDE[e['team']], 0]))
EV.sort(key=lambda e: e['frame'])
PAS = [e for e in EV if e['type'] == 'pass' and e['result'] != 'own touch']
SHO = [e for e in EV if e['type'] == 'shot']
last = np.full(NF, -1)
cur = -1  # possession: the team that touched the ball last
for f in range(NF):
    c = [z for z in CTRL if z[0] <= f <= z[1]]
    cur = SQUAD[c[0][2]] if c else cur
    last[f] = cur

# ---- table per player
PL = []
for k in range(NT):
    v = SPD[k] * KMH
    m = ~np.isnan(v)
    t_ = m.sum() * dt
    own = [c for c in CTRL if c[2] == k]
    ps = [e for e in PAS if e['player'] == k]
    okp = [e for e in ps if e['result'] == 'completed']
    sh = [e for e in SHO if e['player'] == k]
    r = dict(
        player=NAME[k],
        team={0: 'A', 1: 'B', -1: '-'}[SQUAD[k]],
        role=ROLE[k],
        seen_s=round(t_, 1),
        distance_m=round(float(np.nansum(SPD[k]) * dt), 1),
        m_per_min=round(float(np.nansum(SPD[k]) * dt / max(t_, 1e-6) * 60), 0),
        top_speed_kmh=round(float(np.nanpercentile(v, 99)) if m.any() else 0, 1),
        avg_speed_kmh=round(float(np.nanmean(v)) if m.any() else 0, 1),
    )
    for n_, a, b in BANDS:
        r[n_ + '_m'] = round(float(np.nansum(np.where((v >= a) & (v < b), SPD[k], 0)) * dt), 1)
    r['sprints'] = len(runs(np.nan_to_num(v) > 25.2, 0.4))
    r['accelerations'] = len(runs(np.nan_to_num(ACC[k]) > 2.5, 0.3))
    r['decelerations'] = len(runs(np.nan_to_num(ACC[k]) < -2.5, 0.3))
    r.update(
        ball_controls=len(own),
        time_on_ball_s=round(sum((c[1] - c[0] + 1) * dt for c in own), 2),
        passes=len(ps),
        passes_completed=len(okp),
        pass_accuracy_pct=round(100 * len(okp) / len(ps)) if ps else None,
        avg_pass_m=round(float(np.mean([e['distance_m'] for e in ps])), 1) if ps else None,
        passes_received=sum(e['receiver'] == k and e['result'] == 'completed' for e in PAS),
        shots=len(sh),
        goals=sum(e['result'] == 'goal' for e in sh),
        fastest_kick_kmh=round(max([e['speed_kmh'] for e in ps + sh]), 1) if ps + sh else None,
        balls_won=sum(e['receiver'] == k and e['result'] == 'intercepted' for e in PAS)
        + sum(e['type'] == 'tackle' and e['player'] == k for e in EV),
        balls_lost=sum(e['result'] in ('intercepted', 'out') for e in ps),
    )
    opp = [z for z in range(NT) if SQUAD[z] == 1 - SQUAD[k]] if SQUAD[k] >= 0 else []
    fr_ = [f for c in own for f in range(c[0], c[1] + 1)]
    r['nearest_opponent_on_ball_m'] = (
        round(float(np.nanmean([np.nanmin(np.linalg.norm(PS[opp, f] - PS[k, f], axis=1)) for f in fr_])), 1)
        if fr_ and opp
        else None
    )
    r['avg_x'], r['avg_y'] = [round(float(z), 1) for z in np.nanmean(PS[k], 0)]
    PL.append(r)
PLAYERS = pd.DataFrame(PL)

# ---- table per team
from scipy.spatial import ConvexHull


def shape(g, f):
    p = np.array([PS[k, f] for k in range(NT) if SQUAD[k] == g and ROLE[k] == 'player' and ON[k, f]])
    return p[~np.isnan(p).any(1)] if len(p) else p.reshape(0, 2)


GX, GY = np.meshgrid(np.arange(-51.5, 52, 3), np.arange(-33, 33.5, 3))
GRID = np.c_[GX.ravel(), GY.ravel()]
TM = []
SPACE = np.full((NF, 2), np.nan)
for f in range(
    0, NF, max(1, int(FPS / 5))
):  # space control: every point of the pitch belongs to the player who can be there first
    ks = [k for k in range(NT) if SQUAD[k] >= 0 and ON[k, f] and not np.isnan(VEL[k, f, 0])]
    if len(ks) < 6:
        continue
    reach = np.linalg.norm(GRID[:, None] - (PS[ks, f] + 0.5 * VEL[ks, f])[None], axis=2)
    w_ = np.array([SQUAD[k] for k in ks])[reach.argmin(1)]
    SPACE[f] = [(w_ == 0).mean(), (w_ == 1).mean()]
known = (last >= 0).sum()
for g in (0, 1):
    ps = [e for e in PAS if e['team'] == g]
    okp = [e for e in ps if e['result'] == 'completed']
    sh = [e for e in SHO if e['team'] == g]
    q = PLAYERS[PLAYERS.team == 'AB'[g]]
    S3 = [shape(g, f) for f in range(0, NF, max(1, int(FPS / 5)))]
    S3 = [p for p in S3 if len(p) >= 5]
    thirds = [
        (
            np.mean([((BALL[f, 0] * SIDE[g] + HL) // (2 * HL / 3)) == z for f in np.where(have)[0]])
            if have.any() and SIDE[g]
            else np.nan
        )
        for z in range(3)
    ]
    chain = []
    n_ = 0
    for e in PAS:
        if e['team'] == g and e['result'] == 'completed':
            n_ += 1
            chain.append(n_)
        else:
            n_ = 0
    TM.append(
        dict(
            team='AB'[g],
            players=int((q.role != 'official').sum()),
            attacks={1: 'right (+x)', -1: 'left (-x)', 0: '?'}[SIDE[g]],
            possession_pct=round(100 * (last == g).sum() / known, 1) if known else None,
            time_on_ball_s=round(float(q.time_on_ball_s.sum()), 1),
            passes=len(ps),
            passes_completed=len(okp),
            pass_accuracy_pct=round(100 * len(okp) / len(ps)) if ps else None,
            avg_pass_m=round(float(np.mean([e['distance_m'] for e in ps])), 1) if ps else None,
            longest_pass_m=round(max([e['distance_m'] for e in ps]), 1) if ps else None,
            forward_passes=sum(e.get('forward_m', 0) > 3 for e in ps),
            longest_pass_sequence=max(chain, default=0),
            offside_positions=sum(e.get('offside_position', False) for e in ps),
            shots=len(sh),
            goals=sum(e['result'] == 'goal' for e in sh),
            fastest_shot_kmh=round(max([e['speed_kmh'] for e in sh]), 1) if sh else None,
            balls_won=int(q.balls_won.sum()),
            distance_m=round(float(q.distance_m.sum())),
            high_speed_m=round(float(q.high_speed_m.sum() + q.sprint_m.sum())),
            sprints=int(q.sprints.sum()),
            top_speed_kmh=float(q.top_speed_kmh.max()) if len(q) else None,
            width_m=round(float(np.mean([np.ptp(p[:, 1]) for p in S3])), 1) if S3 else None,
            length_m=round(float(np.mean([np.ptp(p[:, 0]) for p in S3])), 1) if S3 else None,
            block_area_m2=round(float(np.mean([ConvexHull(p).volume for p in S3]))) if S3 else None,
            defensive_line_m=(
                round(float(np.mean([np.sort(p[:, 0] * SIDE[g])[:4].mean() + HL for p in S3])), 1)
                if S3 and SIDE[g]
                else None
            ),
            space_control_pct=(
                round(100 * float(np.nanmean(SPACE[:, g])), 1) if np.isfinite(SPACE).any() else None
            ),
            ball_defensive_third_pct=round(100 * thirds[0]) if np.isfinite(thirds[0]) else None,
            ball_middle_third_pct=round(100 * thirds[1]) if np.isfinite(thirds[1]) else None,
            ball_attacking_third_pct=round(100 * thirds[2]) if np.isfinite(thirds[2]) else None,
        )
    )
TEAMS = pd.DataFrame(TM).set_index('team').T
BALLST = dict(
    ball_seen_pct=round(100 * float(have.mean())),
    ball_distance_m=round(float(np.nansum(BS) * dt)),
    ball_top_speed_kmh=round(float(np.nanpercentile(BS, 99.5)) * KMH, 1) if have.any() else None,
    ball_max_height_m=round(float(np.nanmax(BALL[:, 2])), 1) if have.any() else None,
    ball_in_control_pct=round(100 * sum(c[1] - c[0] + 1 for c in CTRL) / NF),
)
EVT = pd.DataFrame(
    [
        dict(
            time_s=round(e['frame'] * dt, 2),
            event=e['type'],
            team='AB'[e['team']] if e['team'] >= 0 else '-',
            player=NAME[e['player']],
            to=NAME.get(e['receiver'], ''),
            result=e['result'],
            kind=e.get('kind', ''),
            distance_m=round(e['distance_m'], 1),
            speed_kmh=round(e['speed_kmh'], 1),
            max_height_m=round(e['height_m'], 1),
            flight_s=round(e['duration_s'], 2),
            offside_position=e.get('offside_position', ''),
            receiver_vs_offside_line_m=e.get('receiver_vs_offside_line_m', ''),
            goal_distance_m=round(e['goal_distance_m'], 1) if 'goal_distance_m' in e else '',
        )
        for e in EV
    ]
)
if len(EVT):
    EVT.insert(1, 'since_last_kick_s', EVT.time_s.diff().round(2))
PLAYERS.to_csv(out / 'stats_players.csv', index=False)
TEAMS.to_csv(out / 'stats_teams.csv')
EVT.to_csv(out / 'events.csv', index=False)
(out / 'stats.json').write_text(
    json.dumps(dict(ball=BALLST, teams=TM, players=PL, events=EVT.to_dict('records')), indent=1, default=str)
)
