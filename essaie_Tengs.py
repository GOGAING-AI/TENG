# =============================================================================
#  IMPORTATIONS
# =============================================================================
import numpy as np
import matplotlib.pyplot as plt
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
OUTPUT_DIR = "images_TENGS_0"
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
#  PARAMÈTRES PHYSIQUES DU TENG (Article + Tableau 1)
# =============================================================================
@dataclass
class TENGParameters:
    """
    Paramètres issus de l'étude théorique de Niu et al. (2013).
    S : Surface effective (m²)
    d0 : Épaisseur diélectrique effective (m)
    x_max : Distance de séparation maximale (m)
    sigma : Densité de charge triboélectrique (C/m²)
    v : Vitesse de séparation constante (m/s)
    """
    S: float = 4e-4        # 4 cm²
    d0: float = 2e-4       # 200 µm
    x_max: float = 5e-3    # 5 mm
    sigma: float = 32e-6   # 32 µC/m²
    epsilon_0: float = 8.854e-12
    v: float = 0.1         # 0.1 m/s

    @property
    def t_sep(self):
        """Temps de séparation complète"""
        return self.x_max / self.v

# =============================================================================
#  SOLUTION ANALYTIQUE (SUPPLÉMENT – EQ. S8)
# =============================================================================
def solve_analytical(t, p, R):
    """
    Calcule la charge transférée Q(t) selon le modèle analytique exact
    présenté dans le Supplementary Information (Eq. S8).
    """
    # Constantes intermédiaires définies par Niu et al.
    A = p.d0 / (R * p.S * p.epsilon_0)
    B = p.v / (2 * R * p.S * p.epsilon_0)
    factor = p.d0 / np.sqrt(2 * R * p.S * p.epsilon_0 * p.v)

    Q = np.zeros_like(t)

    for i, ti in enumerate(t):
        if ti <= p.t_sep:
            # Variables de la fonction de Dawson
            u = np.sqrt(B)*ti + A/(2*np.sqrt(B))
            w = A/(2*np.sqrt(B))
            exp_term = np.exp(-(A*ti + B*ti**2))
            
            # Équation maîtresse du supplément
            Q[i] = p.sigma*p.S*(1 - exp_term - factor*(dawson(u) - exp_term*dawson(w)))
        else:
            # Charge de saturation après séparation
            Q[i] = p.sigma*p.S*p.x_max/(p.d0+p.x_max)

    return Q

# =============================================================================
#  ÉQUATION DIFFÉRENTIELLE (ARTICLE PRINCIPAL - EQ. 12)
# =============================================================================
def dQ_dt(t, Q, p, R):
    """
    Modèle dynamique du TENG : dQ/dt = [V_oc(x) - Q/C(x)] / R
    Représente la loi des mailles appliquée au circuit.
    """
    # Position instantanée x(t)
    x = p.v*t if t <= p.t_sep else p.x_max
    
    # Terme de tension en circuit ouvert / Terme capacitif
    term_source = (p.sigma * x) / p.epsilon_0
    term_cap = (Q * (p.d0 + x)) / (p.S * p.epsilon_0)
    
    return (term_source - term_cap) / R

# =============================================================================
#  SOLVEUR NUMÉRIQUE RK4
# =============================================================================
def solve_rk4(t, p, R, dt):
    """
    Résolution de l'EDO par la méthode de Runge-Kutta d'ordre 4.
    Offre une meilleure précision que la méthode d'Euler.
    """
    Q = np.zeros_like(t)
    for i in range(len(t)-1):
        k1 = dQ_dt(t[i], Q[i], p, R)
        k2 = dQ_dt(t[i]+dt/2, Q[i]+dt*k1/2, p, R)
        k3 = dQ_dt(t[i]+dt/2, Q[i]+dt*k2/2, p, R)
        k4 = dQ_dt(t[i]+dt, Q[i]+dt*k3, p, R)
        Q[i+1] = Q[i] + dt*(k1+2*k2+2*k3+k4)/6
    return Q

# =============================================================================
#  SIMULATION PRINCIPALE ET ANALYSE
# =============================================================================
def main():
    print(f"Démarrage de la simulation TENG...")
    start_time = time.time()
    
    p = TENGParameters()
    dt = 1e-5
    t = np.arange(0, 0.06, dt)
    R_ref = 1e7 # 10 MOhms pour la comparaison temporelle

    # Calculs de base
    Q_rk = solve_rk4(t, p, R_ref, dt)
    Q_ana = solve_analytical(t, p, R_ref)

    # -------------------------------------------------------------------------
    # 1️⃣ CALCUL ET TRACÉ DE L'ERREUR RELATIVE
    # -------------------------------------------------------------------------
    # Permet de valider la convergence de la méthode RK4 par rapport à l'analytique
    error_rel = np.abs(Q_rk - Q_ana) / (np.max(np.abs(Q_ana)) + 1e-20)

    plt.figure(figsize=(8, 5))
    plt.plot(t*1000, error_rel, color='red')
    plt.xlabel("Temps (ms)")
    plt.ylabel("Erreur relative |RK4 - Ana|")
    plt.title("Précision du solveur numérique RK4")
    plt.yscale('log') # Échelle log souvent plus parlante pour l'erreur
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/erreur_relative.png")
    plt.close()

    # -------------------------------------------------------------------------
    # 2️⃣ ANALYSE DE LA PUISSANCE MOYENNE (BALAYAGE EN R)
    # -------------------------------------------------------------------------
    # Identification de la résistance optimale (Matching d'impédance)
    print("Calcul du balayage en résistance...")
    R_values = np.logspace(5, 10, 20) # de 100 kOhm à 10 GOhm
    P_avg = []

    for Rv in R_values:
        Qtmp = solve_rk4(t, p, Rv, dt)
        Itmp = np.gradient(Qtmp, dt)
        # Puissance instantanée P = R * I^2
        P_avg.append(np.mean(Rv * Itmp**2))

    plt.figure(figsize=(8, 5))
    plt.loglog(R_values, P_avg, 'o-', markersize=4, label="P_avg")
    plt.xlabel("Résistance R (Ω)")
    plt.ylabel("Puissance moyenne (W)")
    plt.title("Caractéristique de puissance du TENG")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/puissance_vs_R.png")
    plt.close()

    # -------------------------------------------------------------------------
    # 3️⃣ COURBES DE COMPARAISON Q(t)
    # -------------------------------------------------------------------------
    plt.figure(figsize=(8, 5))
    plt.plot(t*1000, Q_rk*1e9, label="Numérique (RK4)", linewidth=2, alpha=0.8)
    plt.plot(t*1000, Q_ana*1e9, '--', label="Analytique (Dawson)", linewidth=2)
    plt.axvline(p.t_sep*1000, linestyle=':', color='black', label="Fin séparation")
    plt.xlabel("Temps (ms)")
    plt.ylabel("Charge transférée Q (nC)")
    plt.title(f"Comparaison Temporelle (R = {R_ref/1e6} MΩ)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Q_comparaison.png")
    plt.close()

    end_time = time.time()
    print(f"Simulation terminée en {end_time - start_time:.2f} secondes.")
    print(f"Les graphiques haute résolution sont disponibles dans : {OUTPUT_DIR}/")

# =============================================================================
if __name__ == "__main__":
    main()