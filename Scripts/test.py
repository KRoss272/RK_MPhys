import numpy as np
import matplotlib.pyplot as plt
from expansion_slope import quick_energies, quick_energies2d
from utils import *

plt.style.use('seaborn-v0_8-ticks')
plt.rcParams['text.usetex'] = True
plt.rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})

def test():
    E_vals = np.zeros((10, 2))
    E_vals[3] = [5, 2]
    print(E_vals[:,0])

test()


def main():
    energies = np.load("/home/ross/Documents/MPhys/Scripts/data/E_sample.npy")
    E_mean = np.mean(energies, axis = 2)
    #print(E_mean)
    E_std = np.mean(energies, axis = 2)
    E_err = np.square(E_std)/100

    print(energies[0, 1])

    print(f"E_mean = {E_mean}")



def a0_compare(r = 30):
    #a0 = np.linspace(1, 100, 10)
    #a0 = [0.05, 0.125, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 10, 15, 20]
    a0 = np.array([0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 3.0, 4, 5, 6, 7, 8, 9, 10, 15, 20])
    #a0 = np.linspace(0.5, 3, 5)
    q_sq = np.load("/home/ross/Documents/MPhys/Scripts/data/momenta.npy")
    roots = np.load("/home/ross/Documents/MPhys/Scripts/data/zeta_roots.npy")
    coeff = np.load("/home/ross/Documents/MPhys/Scripts/data/slope_coefficent.npy")


    roots = roots[roots < 1]
    roots = roots[roots > 0]
    print(roots)
    q_sq = q_sq[q_sq < 1]
    q_sq = q_sq[q_sq > 0]
    n_sq = np.load("/home/ross/Documents/MPhys/Scripts/data/int_vectors.npy")
    
    L = 4

    E_mod = np.zeros(len(a0))
    E_mod_approx = np.zeros(len(a0))
    

    for i in range(len(a0)):
        f = np.zeros(len(q_sq))
        for j in range(len(q_sq)):
            f[j] = model_func(q_sq[j], n_sq, L, a0[i])

        
        E = model_energy(L, a0[i], r = 0.0, c = 0.0)[0]
        #print(quick_energies2d([r, a0[i]], L, roots, coeff))
        E_mod_approx[i] = quick_energies([a0[i]], L, roots, coeff)[0]

        #E = E[E > np.min(2*np.sqrt(q_sq2p_sq(q_sq, L) + 1))]
        #E = E[E < np.max(2*np.sqrt(q_sq2p_sq(q_sq, L) + 1))]
        
        E_mod[i] = E
        
        #plt.plot(2*np.sqrt(q_sq2p_sq(q_sq, L) + 1), f, color = "#2772DB", lw = 1.5)
        #for j in range(len(E)):  
        #    plt.vlines(E[j], -1000, 1000, color = "firebrick", linewidth = 1.75, linestyle = 'dashed')
    #plt.grid()
    #plt.show()

    #plt.plot(a0, E_mod, 'o')
    #print(a0)
    #print(abs(1-E_mod_approx/E_mod))

    print(                        )
    
    print(np.round(E_mod, 4))
    #print(np.round(E_mod_approx, 4))
    print(abs(E_mod - E_mod_approx))
    #plt.show()
    fig, ax = plt.subplots(2, 1, sharex = True)
    #ax[0].plot(a0, E_mod, color = "#060A10", ls = 'none', lw = 1.5, marker= 'x')
    ax[0].plot(a0, E_mod, color = "#2b7b7a", lw = 2.5, label = "Exact Solve")
    ax[0].plot(a0, E_mod_approx, color = '#c73c41', ls = 'dashed', label = "Expansion Prediction")
    ax[0].set_ylabel("Ground State, $(E^{\star}/m)$", fontsize = 'large')
    ax[0].legend(fontsize = "large")

    rel_diff = abs(1 - E_mod/E_mod_approx)
    
    sub_p = np.min(a0[rel_diff < 0.01])
    #print(rel_diff[rel_diff < 0.01])
    #print(sub_p)
    ax[1].plot(a0, rel_diff, color = "#c73c41", lw = 2.5)
    ax[1].axvline(sub_p, color = '#2b7b7a', ls = 'dashed', label = (f"Relative Difference less than 1\% at $a_0$ = {sub_p}"))
    #ax[1].axhline(0.01)
    ax[1].set_xlabel("$a_0$", fontsize = 'x-large')
    ax[1].set_ylabel("Relative Difference", fontsize = 'large')
    ax[1].set_xlim(0, 20)
    ax[1].legend()
    plt.subplots_adjust(top = 0.99)
    plt.savefig("/home/ross/Documents/MPhys/Plots/a0_evo.pdf")
    plt.show()

a0_compare()

def E_compare():

    q_sq = np.linspace(0, 10, 10000)
    E_1 = 2*np.sqrt(q_sq2p_sq(q_sq, 4) + 1)
    E_2 = 2*np.sqrt(q_sq2p_sq(q_sq, 5) + 1)
    E_3 = 2*np.sqrt(q_sq2p_sq(q_sq, 6) + 1)

    plt.plot(q_sq, E_1)
    plt.plot(q_sq, E_2)
    plt.plot(q_sq, E_3)
    plt.xlabel("q_sq")
    plt.ylabel("Corresponding E")
    plt.show()

#E_compare()

