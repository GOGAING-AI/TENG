import numpy as np
import matplotlib.pyplot as plt
#from scipy.special import dawson
from dataclasses import dataclass
import os
import time


# =============================================================================
#  CONFIGURATION GRAPHIQUE (FORMAT IEEE / ELSEVIER)
# =============================================================================
# Cette configuration assure une qualité de publication pour les figures
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 300
})

# =============================================================================
#  CRÉATION DU DOSSIER DE SORTIE
# =============================================================================
OUTPUT_DIR = "imagesTENG"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
#  FONCTION DE DAWSON (COMPATIBLE PYTHON 3.13)
# =============================================================================
def dawson(x):
    """
    Implémentation numérique de la fonction de Dawson par intégration trapézoïdale.
    F(x) = exp(-x^2) * ∫[0 à x] exp(t^2) dt
    Utilisée pour la solution analytique exacte (Eq. S8 du supplément).
    """
    x = np.asarray(x, dtype=float)
    result = np.zeros_like(x)

    for idx, xi in np.ndenumerate(x):
        if abs(xi) < 1e-10:
            result[idx] = 0
            continue
        # Création d'un maillage pour l'intégrale de la fonction de Dawson
        t = np.linspace(0, xi, 500)
        integral = np.trapz(np.exp(t**2), t)
        result[idx] = np.exp(-xi**2) * integral

    return result



# =============================================================================
# 2.1 CONFIGURATION : Paramètres du Tableau 1 (Niu et al. 2013)
# =============================================================================
@dataclass
class TENGParameters:
    S: float = 4e-4                # Surface (4 cm²)
    d0: float = 1e-4               # Épaisseur diélectrique effective (100 µm)
    x_max: float = 1e-3            # Séparation maximale (1 mm)
    sigma: float = 100e-6          # Densité de charge (100 µC/m²)
    epsilon_0: float = 8.854e-12   # Permittivité du vide
    v: float = 0.1                 # Vitesse (0.1 m/s)

    @property
    def t_sep(self): return self.x_max / self.v

# =============================================================================
# 2.2 SOLUTION ANALYTIQUE : L'Équation S8 (Supplément ESI)
# =============================================================================
def solve_analytical(t_array, p, R):
    """Calcule Q(t) via la fonction de Dawson (Eq. S8 du supplément)."""
    # Constantes du supplément S3.1 et S3.2
    A = p.d0 / (R * p.S * p.epsilon_0)
    B = p.v / (2 * R * p.S * p.epsilon_0)
    
    # Facteur de normalisation de la solution
    factor = p.d0 / np.sqrt(2 * R * p.S * p.epsilon_0 * p.v)
    
    Q_ana = []
    for t in t_array:
        if t <= p.t_sep:
            # Paramètres de la fonction de Dawson
            u = np.sqrt(B) * t + A / (2 * np.sqrt(B))
            w = A / (2 * np.sqrt(B))
            exp_term = np.exp(-(A * t + B * t**2))
            
            # Application stricte de S8
            val = p.sigma * p.S * (1 - exp_term - factor * (dawson(u) - exp_term * dawson(w)))
            Q_ana.append(val)
        else:
            # Phase de maintien (x = x_max)
            Q_ana.append(Q_ana[-1]) 
            
    return np.array(Q_ana)

# =============================================================================
# 2.3 MÉTHODE NUMÉRIQUE : RK4 (Basé sur l'Eq. 12)
# =============================================================================
def dQ_dt(t, Q, p, R):
    """Dérivée temporelle de la charge pour le solveur."""
    x = p.v * t if t < p.t_sep else p.x_max
    # Modèle V-Q-x simplifié (sans force F)
    return ( (p.sigma * x / p.epsilon_0) - (Q * (p.d0 + x) / (p.S * p.epsilon_0)) ) / R

def solve_rk4(t_array, p, R):
    dt = t_array[1] - t_array[0]
    Q_rk = np.zeros_like(t_array)
    Q = 0.0
    for i in range(len(t_array)-1):
        k1 = dQ_dt(t_array[i], Q, p, R)
        k2 = dQ_dt(t_array[i] + dt/2, Q + dt*k1/2, p, R)
        k3 = dQ_dt(t_array[i] + dt/2, Q + dt*k2/2, p, R)
        k4 = dQ_dt(t_array[i] + dt, Q + dt*k3, p, R)
        Q += (dt/6) * (k1 + 2*k2 + 2*k3 + k4)
        Q_rk[i+1] = Q
    return Q_rk


def plot_results():
    p = TENGParameters()
    R = 1e7 # 10 MOhms
    t = np.linspace(0, 0.02, 2000)
    
    q_num = solve_rk4(t, p, R)
    q_ana = solve_analytical(t, p, R)
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(t*1000, q_num*1e9, 'b-', label='Numérique (RK4)', lw=2)
    ax.plot(t[::10]*1000, q_ana[::10]*1e9, 'ro', label='Analytique (Dawson)', ms=4)
    ax.set_title(f"Validation du modèle TENG (R = {R/1e6} MΩ)")
    ax.set_xlabel("Temps (ms)")
    ax.set_ylabel("Charge transférée (nC)")
    ax.legend()
    plt.grid(True)
    plt.show()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Q_comparaison.png")
    #plt.close()

plot_results()