"""Print detection statistics.

Runs inside the shared namespace of `football3d.pipeline`.
"""

# ruff: noqa: F821
m = max(n, 1)
vis = (P['score'] > 0.3).mean(0)
size = np.median(P['box'][:, 3] - P['box'][:, 1])
per = np.array([len(set(B['frame'][B['cam'] == c])) if len(B['cam']) else 0 for c in range(len(clips))])
seen = np.bincount(P['cam'], minlength=len(clips)) / (n / len(clips))
print(f'pose model          : {POSE}')
print(
    f'speed per image     : detection {1000*T_det/m:.0f} ms, pose {1000*T_pose/m:.0f} ms, total {m/(T_det+T_pose+1e-9):.1f} images/s'
)
print(f'median player height: {size:.0f} px (under 40 px the joints will be noisy)')
print('players per image   :', dict(enumerate(seen.round(1))))
print('frames with a ball candidate:', {c: f'{100*per[c]/(n/len(clips)):.0f}%' for c in range(len(clips))})
print('joints found (score > 0.3):')
[print(f'  {j:11s}{100*v:4.0f}%') for j, v in zip(JOINTS, vis)]
