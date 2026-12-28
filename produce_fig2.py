import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid
import Figure2 as fg2
T=7
time_interval = (0,T)
x0 = np.array([[1], [1]])

## A&B ################################################################################

vals = np.linspace(0.05, 0.5, 20)
efficacy_vals = np.zeros((20, 20))
cost_vals = np.zeros((20, 20))

fg2.tmsh = np.linspace (0, T, 200)

for i, a in enumerate(vals):
    for j, b in enumerate(vals):
        fg2.alpha = a
        fg2.beta = b

        time_optimal, cell_populations, costates = fg2.solve_optimal_control(
            x0=[[1], [1]],
            lmbd0=[[0], [0]],
            t_span=(0, T),
            alpha=a,
            beta=b)

        optimal_controls = np.array([
            fg2.control(
                x=cell_populations[:, k].reshape(2, 1),
                lmbd=costates[:, k].reshape(2, 1),
                alpha=a,
                beta=b
            ).flatten()
            for k in range(len(time_optimal))
        ])

        cis_conc = optimal_controls[:, 0]
        pac_conc = optimal_controls[:, 1]

        #eq15
        average_cisplatin = trapezoid(
            cis_conc, time_optimal) / T
        
        average_paclitaxel = trapezoid(
            pac_conc, time_optimal) / T
        
        time_mean, mean_cell_populations, mean_costates = (
            fg2.solve_optimal_control_mean(
                x0=[[1], [1]],
                lmbd0=None,
                t_span=(0, T),
                alpha=a,
                beta=b,
                u1=average_cisplatin,
                u2=average_paclitaxel
            )
        )

        total_cells_mean = mean_cell_populations[:, -1].sum()
        total_cells_optimal = cell_populations[:, -1].sum()  

        #eq16
        efficacy_vals[i, j] = total_cells_mean / total_cells_optimal

        cost_vals[i, j] = trapezoid(
            fg2.R()[0, 0] * cis_conc**2
            + fg2.R()[1, 1] * pac_conc**2,
            time_optimal
        )    

## saving the data as a CSV file
alpha_grid, beta_grid = np.meshgrid(
    vals, vals, indexing='ij')

data = np.column_stack((
    alpha_grid.flatten(),
    beta_grid.flatten(),
    efficacy_vals.flatten(),
    cost_vals.flatten()))

np.savetxt(
    'Figure2_heatmap_data.csv',
    data,
    delimiter=',',
    header='alpha,beta,efficacy,cost',
    comments='',
    fmt='%.6f')

## making the plot 
figure, axes = plt.subplots(1, 2, figsize=(12, 5))

# Panel A: Relative treatment efficacy
efficacy_plot = axes[0].imshow(
    efficacy_vals,
    origin='lower',
    extent=[0.05, 0.5, 0.05, 0.5],
    aspect='auto',
    cmap='bwr')

axes[0].set_title('Relative treatment efficacy')
axes[0].set_xlabel(r'$\beta$')
axes[0].set_ylabel(r'$\alpha$')
figure.colorbar(efficacy_plot, ax=axes[0], label='Efficacy ratio')

# Panel B: Integrated drug cost
cost_plot = axes[1].imshow(
    cost_vals,
    origin='lower',
    extent=[0.05, 0.5, 0.05, 0.5],
    aspect='auto',
    cmap='bwr')

axes[1].set_title('Integrated drug cost')
axes[1].set_xlabel(r'$\beta$')
axes[1].set_ylabel(r'$\alpha$')
figure.colorbar(cost_plot, ax=axes[1], label='Integrated drug cost')

plt.tight_layout()
plt.savefig('Figure2_heatmaps.png', dpi=300, bbox_inches='tight')
plt.show()

## C ################################################################################

time_1, cells_1, costates_1 = fg2.solve_optimal_control(
    x0=x0,
    lmbd0=None,
    t_span=time_interval,
    alpha=0.05,
    beta=0.5
)

fg2.alpha = 0.5
fg2.beta = 0.05

time_2, cells_2, costates_2 = fg2.solve_optimal_control(
    x0=x0,
    lmbd0=None,
    t_span=time_interval,
    alpha=0.5,
    beta=0.05
)

# G1 phase cell populations (purple)
plt.plot(time_1, cells_1[0, :], 'm--', label='G1 phase')
plt.plot(time_2, cells_2[0, :], 'm-')

# S/G2 phase cell populations (orange)
plt.plot(time_1, cells_1[1, :], color='orange', linestyle='--', label='S/G2 phase')
plt.plot(time_2, cells_2[1, :], color='orange', linestyle='-')

# Axis labels and legend
plt.xlabel(r'$\tau$')
plt.ylabel('Cell counts')
plt.title('Model solutions')
plt.legend()

plt.tight_layout()
plt.savefig('Figure2_C.png', dpi=300, bbox_inches='tight')
plt.show()

## D  ################################################################################

controls_1 = np.array([
    fg2.control(
        x=cells_1[:, k].reshape(2, 1),
        lmbd=costates_1[:, k].reshape(2, 1),
        alpha=0.05,
        beta=0.5
    ).flatten()
    for k in range(len(time_1))
])

controls_2 = np.array([
    fg2.control(
        x=cells_2[:, k].reshape(2, 1),
        lmbd=costates_2[:, k].reshape(2, 1),
        alpha=0.5,
        beta=0.05
    ).flatten()
    for k in range(len(time_2))
])

cisplatin_1 = controls_1[:, 0]
paclitaxel_1 = controls_1[:, 1]

cisplatin_2 = controls_2[:, 0]
paclitaxel_2 = controls_2[:, 1]

# Cisplatin concentrations (black)
plt.plot(time_1, cisplatin_1, 'k--', label='Cisplatin')
plt.plot(time_2, cisplatin_2, 'k-')

# Paclitaxel concentrations (green)
plt.plot(time_1, paclitaxel_1, color='green', linestyle='--', label='Paclitaxel')
plt.plot(time_2, paclitaxel_2, color='green', linestyle='-')

plt.xlim(0, 7)
plt.ylim(0, 1.25)

plt.xlabel(r'$\tau$')
plt.ylabel('Drugs, $u$')
plt.title('Optimal controls')
plt.legend(frameon=False)

plt.tight_layout()
plt.savefig('Figure2_D.png', dpi=300, bbox_inches='tight')
plt.show()

##  E-G  ##############################################################################

R_values = [1e-2, 1, 1e2]
figure, axes = plt.subplots(1, 3, figsize=(10, 3))

for i, R0 in enumerate(R_values):

    fg2.alpha = 0.5
    fg2.beta = 0.5
    fg2.R0 = R0

    time, cells, costates = fg2.solve_optimal_control(
        x0=x0,
        lmbd0=None,
        t_span=time_interval,
        alpha=0.5,
        beta=0.5
    )

    controls = np.array([
        fg2.control(
            x=cells[:, k].reshape(2, 1),
            lmbd=costates[:, k].reshape(2, 1),
            alpha=0.5,
            beta=0.5
        ).flatten()
        for k in range(len(time))
    ])

    axes[i].plot(time, controls[:, 0], 'k-', label='Cisplatin')
    axes[i].plot(time, controls[:, 1], color='green', label='Paclitaxel')

    axes[i].set_title(f'$R_0 = {R0:g}$')
    axes[i].set_xlabel(r'$\tau$')
    axes[i].set_xlim(0, 7)
    axes[i].set_ylim(0, 1)

axes[0].set_ylabel('Drugs, $u$')
axes[0].legend(frameon=False)

plt.tight_layout()
plt.savefig('Figure2_EG.png', dpi=300, bbox_inches='tight')
plt.show()
