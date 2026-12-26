import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid
import sys
import Figure3 as fg3
T=7

## A&B  ##############################################################################

vals = np.linspace(0.05, 0.5, 20)

pac_cost_vals = np.zeros((20, 20))
cis_cost_vals = np.zeros((20, 20))

fg3.tmsh = np.linspace (0, T, 200)

for i, a in enumerate(vals):
    for j, b in enumerate(vals):
        fg3.alpha = a
        fg3.beta = b

        sys.argv = ['Figure3.py', str(a), str(b), '1']

        time_optimal, cell_populations, costates = fg3.solve_optimal_control(
            x0=[[1], [1]],
            lmbd0=[[0], [0]],
            t_span=(0, T),
            alpha=a,
            beta=b)

        optimal_controls = np.array([
            fg3.control(
                x=cell_populations[:, k].reshape(2, 1),
                lmbd=costates[:, k].reshape(2, 1),
                alpha=a,
                beta=b
            ).flatten()
            for k in range(len(time_optimal))
        ])

        cis_conc = optimal_controls[:, 0]
        pac_conc = optimal_controls[:, 1]

        pac_cost_vals[i, j] = trapezoid(
            fg3.R()[1, 1] * pac_conc**2,
            time_optimal
        )    
        cis_cost_vals[i, j] = trapezoid(
            fg3.R()[0, 0] * cis_conc**2,
            time_optimal
        )

## saving the data as a CSV file
alpha_grid, beta_grid = np.meshgrid(
    vals, vals, indexing='ij')

data = np.column_stack((
    alpha_grid.flatten(),
    beta_grid.flatten(),
    pac_cost_vals.flatten(),
    cis_cost_vals.flatten()))

np.savetxt(
    'Figure3_heatmap_data.csv',
    data,
    delimiter=',',
    header='alpha,beta,pac_cost,cis_cost',
    comments='',
    fmt='%.6f')

## plotting A&B
figure, axes = plt.subplots(1, 2, figsize=(12, 5))

pac_cost_plot = axes[1].imshow(
    pac_cost_vals,
    origin='lower',
    extent=[0.05, 0.5, 0.05, 0.5],
    aspect='auto',
    cmap='bwr')

axes[0].set_title('Paclitaxel cost')
axes[0].set_xlabel(r'$\beta$')
axes[0].set_ylabel(r'$\alpha$')
figure.colorbar(pac_cost_plot, ax=axes[0], label='Paclitaxel cost')

cis_cost_plot = axes[1].imshow(
    cis_cost_vals,
    origin='lower',
    extent=[0.05, 0.5, 0.05, 0.5],
    aspect='auto',
    cmap='bwr')

axes[1].set_title('Cisplatin cost')
axes[1].set_xlabel(r'$\beta$')
axes[1].set_ylabel(r'$\alpha$')
figure.colorbar(cis_cost_plot, ax=axes[1], label='Cisplatin cost')

plt.tight_layout()
plt.savefig('Figure3_heatmaps.png', dpi=300, bbox_inches='tight')
plt.show()


## C&D  ##############################################################################

#centre and radius of the circular trajectory 
alpha_0 = 0.05
beta_0 = 0.05
r = 0.4

phi_vals = np.linspace(0, 2*np.pi/16, 20)

# Calculate alpha and beta at each angle
alpha_vals = alpha_0 + r*np.sin(phi_vals)
beta_vals = beta_0 + r*np.cos(phi_vals)

## Plotting C

plt.figure(figsize=(4, 4))

# Dashed circular trajectory
plt.plot(beta_vals, alpha_vals, 'k--')

# Arrow from the centre to the endpoint of the trajectory
plt.annotate(
    '',
    xy=(beta_vals[-1], alpha_vals[-1]),
    xytext=(beta_0, alpha_0),
    arrowprops=dict(arrowstyle='->', color='black')
)

# Label the angle
plt.text(0.17, 0.09, r'$\varphi$')

plt.xlim(0.05, 0.5)
plt.ylim(0.05, 0.5)
plt.xlabel(r'$\beta$')
plt.ylabel(r'$\alpha$')
plt.title('Trajectory')
plt.gca().set_aspect('equal')

plt.tight_layout()
plt.savefig('Figure3_C.png', dpi=300)
plt.show()

# Range of relative control cost values
R_alpha_vals = np.linspace(0.1, 1.9, 20)

# Array to store relative treatment efficacy
efficacy_vals = np.zeros((len(R_alpha_vals), len(phi_vals)))

fg3.tmsh = np.linspace(0, T, 200)

for i, R_alpha in enumerate(R_alpha_vals):
    for j, phi in enumerate(phi_vals):

        # Obtain alpha and beta at the current position along the trajectory
        a = alpha_vals[j]
        b = beta_vals[j]

        fg3.alpha = a
        fg3.beta = b

        sys.argv = ['Figure3.py', str(a), str(b), str(R_alpha)]

        # Solve the optimal control problem for the current parameters
        time_optimal, cell_populations, costates = fg3.solve_optimal_control(
            x0=[[1], [1]],
            lmbd0=[[0], [0]],
            t_span=(0, T),
            alpha=a,
            beta=b
        )

        # Calculate optimal controls at each time point
        optimal_controls = np.array([
            fg3.control(
                x=cell_populations[:, k].reshape(2, 1),
                lmbd=costates[:, k].reshape(2, 1),
                alpha=a,
                beta=b
            ).flatten()
            for k in range(len(time_optimal))
        ])

        cis_conc = optimal_controls[:, 0]
        pac_conc = optimal_controls[:, 1]

        # Calculate total drug administration
        total_cis = trapezoid(cis_conc, time_optimal)
        total_pac = trapezoid(pac_conc, time_optimal)

        # Calculate average drug concentrations (equation 15)
        average_cisplatin = total_cis / T
        average_paclitaxel = total_pac / T

        # Solve using constant average drug concentrations
        time_mean, mean_cell_populations, mean_costates = fg3.solve_optimal_control_mean(
            x0=[[1], [1]],
            lmbd0=None,
            t_span=(0, T),
            alpha=a,
            beta=b,
            u1=average_cisplatin,
            u2=average_paclitaxel
        )

        # Calculate relative treatment efficacy (equation 16)
        total_cells_mean = mean_cell_populations[:, -1].sum()
        total_cells_optimal = cell_populations[:, -1].sum()

        efficacy_vals[i, j] = total_cells_mean / total_cells_optimal

## saving the data as a CSV file
R_grid, phi_grid = np.meshgrid(R_alpha_vals, phi_vals, indexing='ij')

data = np.column_stack((
    phi_grid.flatten(),
    R_grid.flatten(),
    efficacy_vals.flatten()))

np.savetxt(
    'Figure3_D_data.csv',
    data,
    delimiter=',',
    header='phi,R_alpha,efficacy',
    comments='',
    fmt='%.6f')

## making the plot 
plt.figure(figsize=(5, 4))
plt.imshow(
    efficacy_vals,
    origin='lower',
    extent=[0, 2*np.pi/16, 0.1, 1.9],
    aspect='auto',
    cmap='bwr')

plt.colorbar(label='Treatment efficacy')
plt.axhline(y=1, color='black')
plt.xticks(
    [0, np.pi/16, np.pi/8, 2*np.pi/16],
    ['0', r'$\pi/16$', r'$\pi/8$', r'$2\pi/16$'])

plt.xlabel(r'$\varphi$')
plt.ylabel(r'$R_\alpha$')
plt.title('Treatment efficacy')

plt.tight_layout()
plt.savefig('Figure3_D.png', dpi=300, bbox_inches='tight')
plt.show()