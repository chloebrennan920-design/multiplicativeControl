import importlib
import numpy as np
import matplotlib.pyplot as plt
import sys

sys.argv = ['Figure5+6.py', '0.4', '0.05', '0.3']
fg6 = importlib.import_module('Figure5+6')

T = 7
x0 = np.array([[1], [1], [1]])
fg6.x0 = x0
fg6.tmsh = np.linspace(0, T, 200)
delta_values = [0.05, 0.25, 0.45]
deltaApop = 0.3
colours = ['black', 'blue', 'red']

def calculate_optimal_solutions(r):
    results = []
    for delta in delta_values:
        fg6.r = r
        fg6.delta = delta
        fg6.deltaApop = deltaApop
        time, cells, costates = fg6.solve_optimal_control(
            x0=x0, lmbd0=None, t_span=(0, T)) 
        controls = np.array([fg6.control(
                x=cells[:, k].reshape(3, 1),
                lmbd=costates[:, k].reshape(3, 1)).flatten()
            for k in range(len(time)) ])
        results.append((time, cells, controls))
    return results 

chemo_results = calculate_optimal_solutions(r=0.4)       
ra_results = calculate_optimal_solutions(r=0.2)

## saving the data as a CSV file
data = []
for regime, r, results in [('Chemo-sensitive', 0.4, chemo_results),
    ('RA-sensitive', 0.2, ra_results)]:
    for delta, (time, cells, controls) in zip(delta_values, results):
        for k in range(len(time)):
            data.append([regime, r, delta, deltaApop, time[k],
                cells[0, k], cells[1, k], cells[2, k],
                controls[k, 0], controls[k, 1], controls[k, 2],
                controls[k, 3]])

np.savetxt('Figure6_data.csv',
    np.array(data, dtype=object), delimiter=',',
    header='regime,r,delta,deltaApop,time,I_cells,N_cells,S_cells,RA,Chemo,Trk,NGF',
    comments='', fmt=['%s'] + ['%.6f'] * 11)

## A&B ################################################################################
cell_titles = ['I-type cells', 'N-type cells', 'S-type cells']

for panel, regime, results in [('A', 'Chemotherapy-sensitive', chemo_results),
    ('B', 'RA-sensitive', ra_results)]:
    figure, axes = plt.subplots(2, 2, figsize=(9, 6))
    
    for i, title in enumerate(cell_titles):
        ax = axes.flat[[0, 1, 3][i]]
        for j, (time, cells, controls) in enumerate(results):
            ax.plot(time, cells[i, :], color=colours[j],
                label=rf'$\delta$ = {delta_values[j]}')
        ax.set_title(title)
        ax.set_xlabel(r'$\tau$')

    axes[1, 0].axis('off')
    axes[1, 0].legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc='center')

    plt.suptitle(regime)
    plt.tight_layout()
    plt.savefig('Figure6_{panel}.png', dpi=300, bbox_inches='tight')
    plt.show()

## C&D ################################################################################
drug_titles = ['RA', 'Chemo', 'Trk inhib.', 'NGF']

for panel, regime, results in [('C', 'Chemotherapy-sensitive', chemo_results),
    ('D', 'RA-sensitive', ra_results)]:
    figure, axes = plt.subplots(2, 2, figsize=(9, 6))
    
    for i, title in enumerate(drug_titles):
        ax = axes.flat[i]
        for j, (time, cells, controls) in enumerate(results):
            ax.plot(time, controls[:, i], color=colours[j],
                label=rf'$\delta$ = {delta_values[j]}')
        ax.set_title(title)
        ax.set_xlabel(r'$\tau$')

    axes[0, 0].set_ylabel('Drugs, $u$')
    axes[1, 0].set_ylabel('Drugs, $u$')
    axes[0, 0].legend(frameon=False)

    plt.suptitle(regime + ' optimal controls')
    plt.tight_layout()
    plt.savefig('Figure6_{panel}.png', dpi=300, bbox_inches='tight')
    plt.show()
