import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.special import factorial
from utils import *
from EnergyBoxsize import main

plt.rcParams['text.usetex'] = True
plt.rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
 

def expand_single_val(q_sq, n_sq, order, roots, root_coeffs, pole_coeffs, alpha):
    #Calculate Z at the provided value of q_sq
    Z = F(q_sq, n_sq, alpha)
    temp_vals = np.arange(order)

    func_roots = np.zeros((len(roots)))
    for i in range(len(roots)):
        series = np.sum((root_coeffs[i]/factorial(temp_vals)) * np.power((q_sq - roots[i]), temp_vals))

        func_roots[i] = series - integral(q_sq, alpha)

    poles = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10]
    func_poles = np.zeros((len(poles)))
    for i in range(len(poles)):
        series = np.sum((pole_coeffs[i, 1:]/factorial(temp_vals)) * np.power((q_sq - poles[i]), temp_vals))

        series += pole_coeffs[i,0]/(q_sq - poles[i])

        func_poles[i] = series - integral(q_sq, alpha)

    best_pole = func_poles[np.argmin(abs(func_poles - Z))]
    best_root = func_roots[np.argmin(abs(func_roots - Z))]
 

    best_expansion = np.min([(abs(best_pole - Z)), (abs(best_root - Z))]) + Z
    return best_expansion

def func2(q_sq, n_sq, order, roots, root_coeffs, pole_coeffs, alpha, L, a0):
    return expand_single_val(q_sq, n_sq, order, roots, root_coeffs, pole_coeffs, alpha) + np.pi*L/a0


"""The Zeta function is equivalent to pcot(delta(p)) = -pi*L/a0"""
"""Add this to both sides and then root find"""



def plotting_and_scheming(alpha, L, a0, order = 4):

    Z = np.load("/home/ross/Documents/MPhys/Scripts/data/zeta_func.npy")
    Z_approx = np.load("/home/ross/Documents/MPhys/Scripts/data/zeta_func_approximation.npy")
    q_sq = np.load("/home/ross/Documents/MPhys/Scripts/data/momenta.npy")
    n_sq = np.load("/home/ross/Documents/MPhys/Scripts/data/int_vectors.npy")
    roots = np.load("/home/ross/Documents/MPhys/Scripts/data/func_roots.npy")
    root_coeffs = np.load("/home/ross/Documents/MPhys/Scripts/data/root_coefficients.npy")
    pole_coeffs = np.load("/home/ross/Documents/MPhys/Scripts/data/pole_coefficients.npy")

    pcot = Z + np.pi*L/a0
    pcot_approx = Z_approx + np.pi*L/a0

    #Bounds to look for roots 
    bounds = np.array([[0.001, 0.999], [1.01, 1.99], [2.01, 2.99], [3.01, 3.99], [4.01, 4.99], [5.01, 5.99], [6.01, 7.99], [8.01, 8.99], [9.01, 9.99]])
 
    xmin, xmax = -0.5, 11
    #plt.plot(q_sq, Z, color = "#651957")
    #plt.xlim(xmin, xmax)
    
    #Plot the roots as vlines
    #for i in range(len(roots)):  
    #    plt.vlines(roots[i], -1000, 1000, color = "#651957", linewidth = 0.75, linestyle = 'dashed')
    
    roots_exact = []
    roots_approx = []

    for i in range(len(bounds)):
        root = root_find(model_func, bounds[i], tol = 1e-7, kwargs = [n_sq, L, a0]) #kwargs = [n_sq, L, a0])
        print(f"q^2 value of root {root} (a)")
        print(                               )
        roots_exact.append(root)

    
        root = root_find(func2, bounds[i], tol = 1e-7, kwargs = [n_sq, order, roots, root_coeffs, pole_coeffs, alpha, L, a0])
        print(f"q^2 value of approx root {root}")
        print(                                  )
        roots_approx.append(root)

    roots_exact = np.array(roots_exact)
    roots_approx = np.array(roots_approx)
    
    fig, ax = plt.subplots(2,1, sharex = True)   
    ax[0].plot(q_sq, pcot, color = '#2b7b7a', linewidth = 2.0)
    ax[0].plot(q_sq, Z, color = '#c73c41', linewidth = 2.0, label = "$Z(q^2)$" )
    ax[0].axhline(y = 0, xmin = np.min(q_sq), xmax = np.max(q_sq), color = 'black', lw = 0.5)
    #ax[0].legend()
    ax[0].set_ylabel("$Z (q^2) = -\pi L a_0^{- 1}$", fontsize = 'large')
    #Plot the roots as vlines
    for i in range(len(roots_exact)):  
        ax[0].vlines(roots_exact[i], -1000, 1000, lw = 1, color = '#2b7b7a', ls = 'dashed')
        ax[0].vlines(roots[i], -1000, 1000, lw = 1, color = '#c73c41', ls = 'dashed')

    ax[0].set_ylim(-500, 500)
    plt.subplots_adjust(top = 0.99)
    ax[1].plot(roots_exact, abs(1 - roots_approx/roots_exact), color = 'firebrick', lw = 2.5)
    ax[1].plot(roots_exact, abs(1 - roots_approx/roots_exact), color = "#2b7b7a", marker = 'o', markersize = 8, ls = 'none')
    ax[1].plot(roots_exact, abs(1 - roots_approx/roots_exact), color = "#F2F5F9", marker = 'o', markersize = 3, ls = 'none')
    ax[1].set_xlabel("$q^2$", fontsize = 'x-large')
    ax[1].set_ylabel("$|1 - root_{a pprox}/root|$", fontsize = 'large')
    print(f"Max rel diff = {np.max(abs(1 - roots_approx/roots_exact))}")
    #plt.legend()
    plt.savefig("/home/ross/Documents/MPhys/Plots/root_eval_time.pdf")
    plt.show()
    
    
    """
    #plt.plot(q_sq, pcot_approx, label = {f"For a0 = {a0}"})
    #plt.xlim(xmin, xmax)
    

    #Plot the roots as vlines
    #for i in range(len(roots_approx)):  
   #     plt.vlines(roots_approx[i], -1000, 1000, color = 'red', linewidth = 1, linestyle = 'dashed')
   
    #plt.title("Approximated f Function")
    #plt.legend(fontsize = 'x-small')

    plt.show()

    plt.plot(roots_exact, abs(1 - roots_approx/roots_exact), color = 'firebrick', lw = 2.5)
    plt.plot(roots_exact, abs(1 - roots_approx/roots_exact), color = "#0051BA", marker = 'o', markersize = 8, ls = 'none')
    plt.plot(roots_exact, abs(1 - roots_approx/roots_exact), color = "#BDCCE1", marker = 'o', markersize = 4, ls = 'none')
    plt.xlim(0, 10)
    
    plt.show()
    
    roots_exact = np.array(roots_exact)
    """
    #main(L, roots, a0)

"""Qualitatively the fit is better as we go more negative (indefinite?)"""

#plotting_and_scheming(alpha = 0.25, L = 4, a0 = 0.2, order = 4)


def pcot_expanded(L, a , r, c, alpha = 0.25):
    q_sq = np.load("/home/ross/Documents/MPhys/Scripts/data/momenta.npy")
    E = 2*np.sqrt(q_sq2p_sq(q_sq, L) + 1)
    n_sq = np.load("/home/ross/Documents/MPhys/Scripts/data/int_vectors.npy")
    f_best = np.load("/home/ross/Documents/MPhys/Scripts/data/zeta_func_approximation.npy")
    
    #q_sq = q_sq[q_sq < 6]
    zeta = np.zeros(len(q_sq))
    f_expand = np.zeros(len(q_sq))
    f_approx = np.zeros(len(q_sq))
    for i in range(len(q_sq)):

        f_expand[i] = model_func(q_sq[i], n_sq, L, a, r, c)
        #f_approx[i] = model_func(q_sq[i], n_sq, L, a, 0 ,0)
        zeta[i] = F(q_sq[i], n_sq)

    bounds = np.array([[0.001, 0.99], [1.001, 1.99], [2.001, 2.99], [3.001, 3.99], [4.001, 4.99], [5.001, 5.99]])
    roots = []
    for i in range(len(bounds)):
        
        root = root_find(model_func, bounds[i], tol = 1e-8, kwargs = [n_sq, L, a, r, c])
        print(root)
        #root = 2*np.sqrt(q_sq2p_sq(root, L) + 1)
        #print(f"q^2 value of root {root}")
        #print(                                                      )
        roots.append(root)

    roots= np.array(roots)
    print(roots)
    fig, ax = plt.subplots()

    xmin, xmax = -0.5, np.max(q_sq)
    ymin, ymax = -500, 500
    #plt.plot(q_sq, f_approx, color = "#651957", label = {"Simple Model"})
    ax.axhline(y = 0, xmin = np.min(q_sq), xmax = np.max(q_sq), color = 'black', lw = 0.5)
    ax.plot(q_sq, zeta, color = '#c73c41', lw = 2.5, label = f"$Z(q^2)$")
    ax.set_xlabel("$q^2$", fontsize = 'x-large')
    ax.set_ylabel("$Z(q^2)$", fontsize = 'x-large')
    ax.set_title("Zeta Function against Dimensionless Momenta $q^2$", fontsize = "x-large")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    #plt.subplots_adjust(hspace = 0.4, top = 0.99)
    #ax[1].axhline(y = 0, xmin = np.min(q_sq), xmax = np.max(q_sq), color = 'black', lw = 0.5)
    #ax[1].plot(E, zeta, lw = 2.5, color = '#2b7b7a', label = "$Z(E, L = 4)$")
    #ax[1].set_xlabel("$E^\star/m$", fontsize = 'x-large')
    #ax[1].set_ylabel("$Z(E^\star/m, mL = 5)$", fontsize = 'x-large')
   
    #ax[1].set_xlim(xmin, xmax)

    #plt.plot(q_sq, zeta, label = {"Originial Zeta Func"} )
    #plt.plot(q_sq, -82.36551427*(q_sq - 1.44159485))

    #for i in range(len(roots)):  
        #plt.vlines(roots[i], -1000, 1000, color = "firebrick", linewidth = 1.75, linestyle = 'dashed')
    """
    plt.xlim(xmin, xmax)
    plt.ylim(ymin, ymax)
    plt.xlabel("$q^2$ / E")
    plt.ylabel("Zeta Function")
    plt.grid()
    plt.legend()
    """
    plt.savefig("/home/ross/Documents/MPhys/Plots/zeta_eval.svg", format = 'svg', dpi = 1000)
    plt.show()


    #main(L, roots, a)
pcot_expanded(L = 5, a = 100000, r = 0.00, c = 0.000)

def fun_plots():
    #q_sq = np.load("/home/ross/Documents/MPhys/Scripts/data/momenta.npy")
    #E = 2*np.sqrt(q_sq2p_sq(q_sq, L) + 1)
    n_sq = np.load("/home/ross/Documents/MPhys/Scripts/data/int_vectors.npy")
    #f_best = np.load("/home/ross/Documents/MPhys/Scripts/data/zeta_func_approximation.npy")

    q = 9.6
    alpha = np.linspace(0, 1, 1000)
    int = np.zeros(len(alpha))
    sum = np.zeros(len((alpha)))
    Z = np.zeros(len(alpha))
    sum_approx = np.zeros(len(alpha))
    Z_approx = np.zeros(len(alpha))
    Z_approx_2 = np.zeros(len(alpha))
    int_approx = np.zeros(len(alpha))
    for i in range(len(alpha)):
        int[i] = integral(q, alpha[i]) 
        sum[i] = summation(q, n_sq, alpha[i])
        sum_approx[i] = summation_derivative(q, n_sq, alpha[i]) * (q - 9.535) 
        int_approx[i] = integral_derivative(q, alpha[i]) * (q - 9.535)
        Z[i] = sum[i] - int[i]
        Z_approx[i] = sum_approx[i] - int[i]
        Z_approx_2[i] = sum_approx[i] - int_approx[i]

    print(np.min(abs(int)))
    print(alpha[np.argmin(abs(int))])

    plt.plot(alpha, int, label ="Integral Exact")
    plt.plot(alpha, int_approx, lw = 2, label = "Integral Expansion")
    plt.hlines(y = 0, xmin = 0, xmax = 1, color = 'black')
    plt.xlim(0, 1)
    plt.legend()
    plt.show()

    plt.plot(alpha, sum, label = "Sum Exact")
    plt.plot(alpha, sum_approx, label = "Sum Expansion")
    plt.legend()
    plt.show()

    plt.plot(alpha, Z, label = "Z Exact")
    plt.plot(alpha, Z_approx, label = "Z - Sum Expansion")
    plt.plot(alpha, Z_approx_2, label = "Z - Full Expansion")
    plt.vlines(x = 0.25, ymin = -100, ymax = 100, color = 'firebrick', ls = 'dashed')
    plt.vlines(x = 0.125, ymin = -100, ymax = 100, color = 'firebrick', ls = 'dashed')
    plt.legend()
    plt.show()
#fun_plots()