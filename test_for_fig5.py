# Figure 5A with lambda and delta_apop deliberately swapped

import numpy as np
import matplotlib.pyplot as plt

#load results from produce_fig5.py
data = np.loadtxt('Figure5_data.csv', delimiter=',', skiprows=1)
N = round(len(data) ** (1 / 3))   
vals = np.unique(data[:, 0])      
cost = data[:, 3].reshape(N, N, N)
# SWAPPING lambda and delta_apop !!
cost = cost.transpose(2, 1, 0)

labels = [r'$\lambda$', r'$\delta$', r'$\delta_{apop}$']
order = [1, 2, 0]    

figure, axes = plt.subplots(3, 3, figsize=(11, 10), layout='constrained')

for row, p in enumerate(order):
    for col, q in enumerate(order):
        ax = axes[row, col]
        if col < row:
            ax.axis('off')
        elif col == row:
            others = tuple(n for n in range(3) if n != p)
            ax.plot(vals, cost.max(axis=others), color='black')
            ax.set(xlabel=labels[p], ylabel='Max. marginal cost')
        else:
            heat = cost.max(axis=3 - p - q)
            if p > q:
                heat = heat.T   
            # changing colour scale so white is at 0.65
            image = ax.imshow(heat, origin='lower', aspect='auto',
                              extent=[0.05, 0.5, 0.05, 0.5],
                              cmap='bwr', vmin=0.53, vmax=0.77)
            ax.set_xlabel(labels[q])
            ax.set_ylabel(labels[p])

figure.colorbar(image, ax=axes, label='Total drug cost')
figure.suptitle('TEST: lambda and delta_apop swapped')
figure.savefig('Figure5A_swap_test.png', dpi=300)
plt.show()