
#importation des bibliotheques
import numpy as np
import matplotlib.pyplot as plt
#from scipy.special import dawson
from dataclasses import dataclass
import time


def dawson(x):
    """ Approximation de la fonction de Dawson pour des valeurs de x réelles """
    # Si x est petit, utiliser une approximation
    if abs(x) < 1e-5:
        return x * (1 - (x**2) / 6.0)
    
    # Calcul normal pour les grandes valeurs de x
    from scipy.special import iv  # Fonction de Bessel modifiée
    return (1/2) * iv(0, x**2) * np.exp(-x**2)  # Utilisation de la fonction de Bessel

# Remplacez 'from scipy.special import dawson' par la définition ci-dessus dans votre code


#---------------------------------------------------------------------------------------
#----------2.1 Paramètres physiques du TENG (Article + Tableau 1)
#----------------------------------------------------------------------------------------

@dataclass
class TENGParameters:
    """
    Ensemble des paramètres physiques et géométriques du TENG
    (issus de l'article et de son supplément)
    """

    # --- Paramètres géométriques ---
    S: float = 4e-4        # Surface effective (m²) → 4 cm²
    d0: float = 2e-4       # Épaisseur diélectrique effective (m) → 200 µm
    x_max: float = 5e-3    # Séparation maximale (m) → 5 mm

    # --- Propriétés triboélectriques ---
    sigma: float = 32e-6   # Densité de charge (C/m²)
    epsilon_0: float = 8.854e-12  # Permittivité du vide (F/m)

    # --- Cinématique ---
    v: float = 0.1         # Vitesse de séparation (m/s)

    @property
    def t_sep(self) -> float:
        """
        Temps nécessaire pour atteindre la séparation maximale
        """
        return self.x_max / self.v

#---------------------------------------------------------------------------------------
#----------2.2 Solution analytique (Supplément – Eq. S8)
#----------------------------------------------------------------------------------------


def solve_analytical(t_array, p, R):
    """
    Solution analytique exacte de Q(t) pendant la phase de séparation
    (Supplément, équation S8, fonction de Dawson)
    """

    # Constantes intermédiaires définies dans le supplément
    A = p.d0 / (R * p.S * p.epsilon_0)
    B = p.v / (2 * R * p.S * p.epsilon_0)

    # Facteur multiplicatif devant la fonction de Dawson
    factor = p.d0 / np.sqrt(2 * R * p.S * p.epsilon_0 * p.v)

    Q_ana = np.zeros_like(t_array)

    for i, t in enumerate(t_array):

        if t <= p.t_sep:
            # Variables intermédiaires (notation du supplément)
            u = np.sqrt(B) * t + A / (2 * np.sqrt(B))
            w = A / (2 * np.sqrt(B))

            # Terme exponentiel
            exp_term = np.exp(-(A * t + B * t**2))

            # Équation S8
            Q_ana[i] = p.sigma * p.S * (
                1
                - exp_term
                - factor * (dawson(u) - exp_term * dawson(w))
            )
        else:
            # Après séparation complète : charge saturée
            Q_ana[i] = p.sigma * p.S * p.x_max / (p.d0 + p.x_max)

    return Q_ana

#---------------------------------------------------------------------------------------
#----------2.3 Équation différentielle pour RK4 (Eq. 12)
#----------------------------------------------------------------------------------------

def dQ_dt(t, Q, p, R):
    """
    Équation différentielle maîtresse du TENG (article Eq. 12)
    """

    # Position instantanée des plaques
    if t <= p.t_sep:
        x = p.v * t
    else:
        x = p.x_max

    # Terme source (charge triboélectrique)
    term_source = (p.sigma * x) / p.epsilon_0

    # Terme capacitif (rétroaction électrique)
    term_cap = (Q * (p.d0 + x)) / (p.S * p.epsilon_0)

    return (term_source - term_cap) / R


#---------------------------------------------------------------------------------------
#----------2.4 Résolution numérique RK4
#----------------------------------------------------------------------------------------


def solve_rk4(t_array, p, R, dt):
    """
    Résolution numérique de l'équation différentielle
    par Runge-Kutta d'ordre 4
    """

    Q_rk = np.zeros_like(t_array)
    Q = 0.0  # Condition initiale : Q(0) = 0

    for i in range(len(t_array) - 1):
        t = t_array[i]

        k1 = dQ_dt(t, Q, p, R)
        k2 = dQ_dt(t + dt/2, Q + dt*k1/2, p, R)
        k3 = dQ_dt(t + dt/2, Q + dt*k2/2, p, R)
        k4 = dQ_dt(t + dt, Q + dt*k3, p, R)

        Q += (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)
        Q_rk[i+1] = Q

    return Q_rk

#---------------------------------------------------------------------------------------
#----------2.5 Simulation et comparaison des courbes
#----------------------------------------------------------------------------------------

def main():

    p = TENGParameters()
    R = 1e7  # 10 MΩ (valeur typique de l'article)

    dt = 1e-5
    t = np.arange(0, 0.06, dt)

    print("Simulation en cours...")

    Q_rk = solve_rk4(t, p, R, dt)
    Q_ana = solve_analytical(t, p, R)

    # Courants
    I_rk = np.gradient(Q_rk, dt)
    I_ana = np.gradient(Q_ana, dt)

    # --- Tracé ---
    plt.figure(figsize=(10, 8))

    plt.subplot(2, 1, 1)
    plt.plot(t*1000, Q_rk*1e9, label="RK4", linewidth=2)
    plt.plot(t*1000, Q_ana*1e9, '--', label="Analytique", linewidth=2)
    plt.axvline(p.t_sep*1000, linestyle='--', color='k')
    plt.ylabel("Charge Q (nC)")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(2, 1, 2)
    plt.plot(t*1000, I_rk*1e6, label="Courant RK4")
    plt.xlabel("Temps (ms)")
    plt.ylabel("Courant I (µA)")
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()



