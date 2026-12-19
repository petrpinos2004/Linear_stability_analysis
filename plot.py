
################################################################
# Temporal plotter for AT kx maps
################################################################

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

data = pd.read_csv('stability_results50.csv')

grid = data.pivot_table(
    index='A_T [mK]',
    columns='kx',
    values='stability',
    aggfunc='mean'
)

plt.figure(figsize=(8, 6))

cmap = ListedColormap(['blue', 'red'])
norm = BoundaryNorm([-0.5, 0.5, 1.5], cmap.N)

plt.pcolormesh(
    grid.columns,
    grid.index,
    grid.values,
    cmap=cmap,
    norm=norm,
    shading='nearest'
)

cbar = plt.colorbar(ticks=[0, 1])
cbar.ax.set_yticklabels(['Stable', 'Unstable'])
cbar.set_label('Stability')

plt.xlabel(r'$k_x$')
plt.ylabel(r'$A_T$ [mK]')

plt.tight_layout()
plt.savefig('stability_results50.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.show()