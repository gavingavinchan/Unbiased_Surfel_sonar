"""776 figures: class shares vs rot45 null (bars), cube top + isometric views with per-corner/per-pipe residual energy, loss dots."""
import json, sys
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
E = Path(__file__).resolve().parents[1]; R = E.parents[1]
sys.path.insert(0, str(R / 'data/real_pipe_table_v1')); import pipe_table as PT
A = json.loads((E / 'outputs/analysis776.json').read_text()); DIVES = ('nov25', 'dec8', 'nov18'); DN = dict(nov25='Nov 25', dec8='Dec 8', nov18='Nov 18')
GEO = json.loads((R / 'data/cube_attachments_sim_v1/geometry.json').read_text())
plt.rcParams.update({'font.size': 13})
# ---------- 1 bars
CL = [('top_corner', 'top corners'), ('bottom_corner', 'bottom corners'), ('pipe', 'pipe skins'), ('ball', 'balls'), ('cord', 'cords')]
fig, ax = plt.subplots(2, 3, figsize=(15, 9), sharex=True)
for i, w in enumerate(('real', 'twin')):
    for j, d in enumerate(DIVES):
        r = A['dives'][f'{w}_{d}']['pos_e2']; a, n = r['actual'], r['null45']; cls = [c for c in CL if c[0] in a['cls']]
        y = np.arange(len(cls) + 1)
        va = [a['cls'][c]['share_of_unamb'] * 100 for c, _ in cls] + [a['compact_share'] * 100]; vn = [n['cls'][c]['share_of_unamb'] * 100 for c, _ in cls] + [n['compact_share'] * 100]
        x = ax[i, j]; x.barh(y + .2, va, .4, color='#d1495b', label='true cube position'); x.barh(y - .2, vn, .4, color='#8d99ae', label='cube turned 45° (null)')
        for k, (c, _) in enumerate(cls):
            if not a['cls'][c]['available']: x.text(max(va[k], vn[k]) + 1, y[k], 'unavailable\n(ambiguous)', va='center', fontsize=9, color='#555')
        if not a['compact_available']: x.text(1, y[-1], 'no compact class available' if w == 'real' else 'n/a (decision is real only)', va='center', fontsize=10, color='#555')
        x.set_yticks(y); x.set_yticklabels([l for _, l in cls] + ['ALL COMPACT']); x.invert_yaxis()
        if w == 'real': x.axvline(30, color='k', ls=':', lw=1)
        x.set_title(f"{'Real' if w == 'real' else 'Simulated twin'} {DN[d]}", fontweight='bold'); x.grid(axis='x', alpha=.3)
        if i == 1: x.set_xlabel('% of unexplained echo energy (unambiguous pixels)')
ax[0, 0].legend(loc='lower right', fontsize=10)
fig.suptitle('Where the true cube leaves echo unexplained (surfel law, halves pooled)', fontweight='bold'); fig.tight_layout()
fig.savefig(E / 'figs/776_class_shares_vs_null.png', dpi=90); plt.close(fig)
# ---------- 2 cube views (shared colour scale real/twin; plan views split into top and bottom layers)
def energies(w):
    ce, pe = {}, {}
    for d in DIVES:
        for k, v in A['dives'][f'{w}_{d}']['instances'].items():
            s_, kind, nm = k.split('|')
            if s_ != 'pos': continue
            if kind == 'corner': ce[nm] = ce.get(nm, 0) + v.get('actual_any', 0) / 3
            if kind == 'pipe': pe[nm] = pe.get(nm, 0) + v.get('actual_any', 0) / 3
    return ce, pe
EN = {w: energies(w) for w in ('real', 'twin')}; VMAX = max(max(max(c.values()), max(p.values())) for c, p in EN.values())
cmap = plt.cm.inferno_r; norm = matplotlib.colors.Normalize(0, 100 * VMAX)
corners = {}
for n, _, a_, b_ in PT.PIPES:
    for p in (a_, b_): corners[('top ' if p[2] > 0 else 'bottom ') + ('P' if p[0] > 0 else 'M') + ('P' if p[1] > 0 else 'M')] = p
def panel(x, w, proj):
    ce, pe = EN[w]
    def P2(p):
        p = np.asarray(p, float)
        if proj != 'iso': return p[0], p[1]
        return (p[0] - p[1]) * .7071, p[2] * .8165 - (p[0] + p[1]) * .4082
    keep = lambda n: proj == 'iso' or (proj == 'top' and (n.startswith('top') or False)) or (proj == 'bottom' and n.startswith('bottom'))
    for n, _, a_, b_ in PT.PIPES:
        if proj != 'iso' and not keep(n): continue
        (x0, y0), (x1, y1) = P2(a_), P2(b_); x.plot([x0, x1], [y0, y1], color=cmap(pe[n] / VMAX), lw=3 + 22 * pe[n] / VMAX, solid_capstyle='round', zorder=2)
        if proj != 'iso': x.annotate(f"{100 * pe[n]:.1f}", ((x0 + x1) / 2, (y0 + y1) / 2), ha='center', va='center', fontsize=11, color='w', fontweight='bold', zorder=5)
    for n, p in corners.items():
        if proj != 'iso' and not keep(n): continue
        u, v = P2(p); x.scatter(u, v, s=80 + 1800 * ce[n] / VMAX, color=cmap(ce[n] / VMAX), edgecolor='k', zorder=3)
        if proj != 'iso': x.annotate(f"{100 * ce[n]:.1f}", (u, v), xytext=(0, 18), textcoords='offset points', ha='center', fontsize=11, fontweight='bold')
    if w == 'real':
        for nm, v in GEO['balls'].items():
            if proj == 'top' and v[2] < 0: continue
            if proj == 'bottom' and v[2] >= 0: continue
            u, vv = P2(v); x.scatter(u, vv, s=16, color='#06c', zorder=4)
        if proj == 'iso':
            for v in GEO['cords'].values():
                q = np.array([P2(p) for p in v]); x.plot(q[:, 0], q[:, 1], color='#06c', lw=1, ls='--', zorder=4)
    x.set_aspect('equal'); x.axis('off'); x.margins(.12)
    x.set_title(f"{'Real, 3 dives' if w == 'real' else 'Simulated twin'}: " + dict(top='top layer (plan)', bottom='bottom layer (plan)', iso='isometric')[proj], fontsize=12, fontweight='bold')
fig, ax = plt.subplots(2, 3, figsize=(15, 10.5))
for i, w in enumerate(('real', 'twin')):
    for j, proj in enumerate(('top', 'bottom', 'iso')): panel(ax[i, j], w, proj)
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap); cb = fig.colorbar(sm, ax=ax, fraction=.02, pad=.01); cb.set_label('% of all unexplained echo energy touching it')
fig.text(.45, .015, 'Numbers = % of the dive\'s unexplained (positive residual) echo energy whose elevation arc passes within 30 mm of that pipe or corner\n(mean over 3 dives; one pixel can touch several parts). Blue dots: balls; dashes: cords (real only).', ha='center', fontsize=11)
fig.suptitle('Unexplained echo around the true cube under the surfel law: real dives vs simulated twin', fontweight='bold')
fig.savefig(E / 'figs/776_cube_residual_views.png', dpi=80, bbox_inches='tight'); plt.close(fig)
# ---------- 3 losses
fig, ax = plt.subplots(figsize=(11, 6)); L = A['losses']
for k, o in enumerate(L):
    for key, c, m in (('start', '#8d99ae', 'o'), ('free_final', '#d1495b', 's'), ('truth', '#2a9d8f', '*')):
        ax.scatter(k, o[key], color=c, marker=m, s=160 if m == '*' else 80, label={'start': 'mapper start', 'free_final': 'free-surfel final', 'truth': 'TRUE cube'}[key] if k == 0 else None, zorder=3)
ax.set_xticks(range(len(L))); ax.set_xticklabels([f"{o['world']}\n{o['half'].replace('_', ' ')}" for o in L], fontsize=10)
ax.axvline(5.5, color='k', lw=1); ax.set_ylabel('TRAIN loss (lower = fits the echoes better)'); ax.grid(alpha=.3); ax.legend()
ax.set_title('Surfel-law training loss on identical frames: true cube vs start vs free fit', fontweight='bold'); fig.tight_layout()
fig.savefig(E / 'figs/776_loss_truth_start_final.png', dpi=90); plt.close(fig)
print('ok')
