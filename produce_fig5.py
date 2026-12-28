import importlib
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid
import sys
sys.argv = ['Figure5+6.py', '0.2', '0.2', '0.2']
fg5 = importlib.import_module('Figure5+6') # can't use a + in an import statement

T=7
N=10

vals = np.linspace(0.05, 0.5, N)
fg5.x0 = np.array([[1], [1], [1]])
fg5.tmsh = np.linspace(0, T, 200)

cost_vals = np.zeros((N, N, N))
average_RA = np.zeros((N, N, N))
average_chemo = np.zeros((N, N, N))

for i, lam in enumerate(vals):
    for j, d in enumerate(vals):
        for k, dA in enumerate(vals):
            fg5.r = lam
            fg5.delta = d
            fg5.deltaApop = dA

            time, cells, costates = fg5.solve_optimal_control(
                x0=fg5.x0, lmbd0=None, t_span=(0, T))

            controls = np.array([
                fg5.control(cells[:, n].reshape(3, 1),
                            costates[:, n].reshape(3, 1)).flatten()
                for n in range(len(time))
            ])

            # integrated drug cost
            cost_vals[i, j, k] = trapezoid(
                (controls**2 @ np.diag(fg5.R())), time)

            average_RA[i, j, k] = trapezoid(controls[:, 0], time) / T
            average_chemo[i, j, k] = trapezoid(controls[:, 1], time) / T
    np.savez('Figure5_progress.npz', cost=cost_vals,
             RA=average_RA, chemo=average_chemo)
    print(f'--- finished lambda {i + 1} of {N} ---', flush=True)

## saving the data as a CSV file

grids = np.meshgrid(vals, vals, vals, indexing='ij')
data = np.column_stack(
    [g.flatten() for g in grids]
    + [cost_vals.flatten(), average_RA.flatten(), average_chemo.flatten()])

np.savetxt('Figure5_data.csv', data, delimiter=',',
           header='lambda,delta,delta_apop,cost,average_RA,average_chemo',
           comments='', fmt='%.6f')

## Panel A

figure, axes = plt.subplots(3, 3, figsize=(11, 10))
extent = [0.05, 0.5, 0.05, 0.5]
labels = [r'$\lambda$', r'$\delta$', r'$\delta_{apop}$']
order = [1, 2, 0]           # delta, delta_apop, lambda

for row, p in enumerate(order):
    for col, q in enumerate(order):
        ax = axes[row, col]
        if col < row:
            ax.axis('off')
        elif col == row:
            # diagonal: maximum over the other two parameters
            others = tuple(n for n in range(3) if n != p)
            ax.plot(vals, cost_vals.max(axis=others), color='black')
            ax.set_xlabel(labels[p])
            ax.set_ylabel('Max. marginal cost')
        else:
            # off-diagonal: maximum over the third parameter
            heat = cost_vals.max(axis=3 - p - q)
            if p > q:
                heat = heat.T
            image = ax.imshow(heat, origin='lower', extent=extent,
                              aspect='auto', cmap='bwr',
                              vmin=cost_vals.min(), vmax=cost_vals.max())
            ax.set_xlabel(labels[q])
            ax.set_ylabel(labels[p])

plt.tight_layout()
figure.colorbar(image, ax=axes, label='Total drug cost')
plt.savefig('Figure5A.png', dpi=300, bbox_inches='tight')

## Panel B: which drug is more sensitive to delta #######################

var_RA = average_RA.var(axis=1)         # variance across delta
var_chemo = average_chemo.var(axis=1)
chemo_sensitive = var_chemo > var_RA    # True or False

figure, ax = plt.subplots(figsize=(6, 5))
ax.imshow(chemo_sensitive, origin='lower', extent=extent, aspect='auto',
          cmap='bwr', vmin=0, vmax=1)
ax.set_title('Red = chemo sensitive, blue = RA sensitive')
ax.set_xlabel(r'$\delta_{apop}$')
ax.set_ylabel(r'$\lambda$')
plt.tight_layout()
plt.savefig('Figure5B.png', dpi=300, bbox_inches='tight')
plt.show()
