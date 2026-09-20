#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Oct  1 11:59:35 2025

@author: ross
"""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from utils import *
from expansion_slope import *
import itertools as it

plt.rcParams['text.usetex'] = True

def E0_calc(N, d, nu, m=1):
    omega_nu = np.sqrt(m**2 + N * vdot(nu)) 
    omega_d_nu = np.sqrt(m**2 + N * vdot(d - nu))
    return omega_nu + omega_d_nu

def generate_n(N, d):
    n_vals = [-3, -2, -1, 0, 1, 2, 3]
    omega_sum = []
    vec_list = []
    
    for i in range(len(n_vals)):
        n_x = n_vals[i]
        for j in range(len(n_vals)):
            n_y = n_vals[j]
            for k in range(len(n_vals)):
                n_z = n_vals[k]
                n_vec = np.array([n_x, n_y, n_z])
                vec_list.append(n_vec) 
                omega_sum.append(E0_calc(N, d, n_vec))
                   
    E0_sorted = np.array(omega_sum)  
    index = np.argsort(E0_sorted)
    E0_sorted = E0_sorted[index]
       
    vec_sorted = np.array(vec_list)
    vec_sorted = vec_sorted[index]

    E0, unique_index, degeneracy = np.unique(E0_sorted, return_index= True, return_inverse = False, return_counts = True)
    
    vec_unique = vec_sorted[unique_index]
    
    return vec_unique[:18], degeneracy[:18]
    
def En_vol(L, g_n, nu, d, N, a0, m = 1): #We set m = 1 so that we can implicitly have units of ML
    
    #Norm = (2pi/L)^2
    index, count = np.unique(nu, return_index = False, return_inverse= False, return_counts = True)
    n = len(nu[nu > 0])
    
    P_sq = N * vdot(d) 

    #The two components of the non-interacting energy. Reduced to 2xomega_nu for d = 0
    omega_nu = np.sqrt(m**2 + N * vdot(nu)) 
    omega_d_nu = np.sqrt(m**2 + N * vdot(d - nu))
    
    #Non interacting energy
    E0 = omega_nu + omega_d_nu
      
    #Non interacting momentum after frame shift
    q0 = (E0**2 - N * vdot(d)  - 4*m**2)/(4*N) #Note that this is actually q^2(0) 
    
    #Lorentz factor evaluated at q^(0)
    boost_factor = np.sqrt(1 + (N*vdot(d))/(4*(q0*N + m**2)))  
    
    #First order energy shift
    E1 = (2*np.pi * a0 *g_n * E0) / (boost_factor * omega_nu * omega_d_nu * L**3)
    
    E = E0 + E1
    #Boost back to centre of mass frame
    E_cm = np.sqrt(E**2 - P_sq)  
    E0_cm = np.sqrt(E0**2 - P_sq)
    
    return np.array([E0_cm, E_cm]) #Return as a tuple for plotting purposes
    
    #add q_sq root as middle argument to plot from scattering_length.py
def main(L_eval, a0, a_big):
    L_max = 6
    L = np.linspace(4, L_max, 10000)
    L_norm = np.square(2*np.pi/L) #This is a common factor so I've put it in a variable - (2pi/L)**2
    N_max = np.square(2*np.pi/L_max)
      
    #Momentum vectors
    d = np.array([[0, 0, 0],
                  [0, 0, 1],
                  [0, 1, 1],
                  [1, 1, 1],
                  [0, 0, 2]])
    
    #Initialise arrays for the state vectors and degeneracies
    nu = np.zeros((5, 18, 3))
    g =  np.zeros((5, 18))

    for i in range(len(d)):
        #I have made the assumption that the ordering does not change with L, but I think this is good
        nu_vec, degen = generate_n(N_max, d[i])
        nu_vec = np.array(nu_vec)
         
        #Populate the arrays
        nu[i] = nu_vec
        g[i] = degen
    #print(nu)
    #Set up plot
    fig, ax = plt.subplots(1, 3, sharey = True, sharex = True)
    fig.text(0.5, 0.02, '$mL$', ha='center', fontsize = 16)
    fig.text(0.03, 0.5, "$E^{\star}/m$", va='center', rotation='vertical', fontsize = 16)
    #fig.suptitle(f"Identical Particle Scattering Energies [$a_0$ = {a0}]", y = 1.0, fontsize = 18)
    coeff = np.load("/home/ross/Documents/MPhys/Scripts/data/slope_coefficent.npy")
    roots = np.load("/home/ross/Documents/MPhys/Scripts/data/zeta_roots.npy")
    for i in range(1):  
        for j in range(8):
            
            #Calculate energy values - -a0 because of silly sign conventions
            En0, En1 = En_vol(L, g[i, j], nu[i, j], d[i], L_norm, (-1*a0))
            En1_alt = quick_energies(a0, L, roots[j], coeff[j])
            En0_2, En1_2 = En_vol(L, g[i, j], nu[i, j], d[i], L_norm, a_big)
            En1_alt2 = quick_energies(-1*a_big, L, roots[j], coeff[j])
            En0_3, En1_3 = En_vol(L, g[i, j], nu[i, j], d[i], L_norm, 10*a_big)
            En1_alt3 = quick_energies(-10*a_big, L, roots[j], coeff[j])
    
            #Trim array to keep it in the plot box
            #L_plot_E1 = L[En1 < 6]
            #En1 = En1[En1 < 6]
            
            #L_plot_E0 = L[En0 < 6]
            #En0 = En0[En0 < 6]

            
            #print(En0[np.isclose(L_plot_E0, L_eval, rtol = 0.00005, atol = 0.000001)], En1[np.isclose(L_plot_E1, L_eval, rtol = 0.00005, atol = 0.000001)])
            #print(L_plot_E0[np.isclose(L_plot_E0, L_eval, rtol = 0.00005, atol = 0.000001)], L_plot_E1[np.isclose(L_plot_E1, L_eval, rtol = 0.00005, atol = 0.000001)])
                    #Plot the Non-interacting energy and the 
            ax[0].plot(L, En1, color = '#c73c41')
            ax[0].plot(L, En1_alt, color = '#2b7b7a')
            #ax[0].plot(L, En0, color = "grey", linewidth = 0.5)
            ax[0].set_ylim(1.5, 6)
            ax[0].set_xlim(4, 6)
            #ax[0].set_title(f"P = {d[i]}")
            ax[0].set_title(f"$a_0$ = {-1*a0}")

            ax[1].plot(L, En1_2, color = '#c73c41')
            ax[1].plot(L, En1_alt2, color = '#2b7b7a')
            #ax[1].plot(L, En0_2, color = "grey", linewidth = 0.5)
            ax[1].set_ylim(1.5, 6)
            ax[1].set_xlim(4, 6)
            ax[1].set_title(f"$a_0$ = {a_big}")

            ax[2].plot(L, En1_3, color = '#c73c41')
            ax[2].plot(L, En1_alt3, color = '#2b7b7a')
            #ax[2].plot(L, En0_2, color = "grey", linewidth = 0.5)
            ax[2].set_ylim(1.5, 6)
            ax[2].set_xlim(4, 6)
            ax[2].set_title(f"$a_0$ = {10*a_big}")

                #ax[1].set_title(f"P = {d[i]}")
                #ax[1].set_title(f"$a_0$ = {a0}")
    
    

    #Energies from root finding the Zeta function    
    #p_sq = q_sq2p_sq(q_sq_roots, L_eval)
    #E_val = 2*np.sqrt(q_sq2p_sq(q_sq_roots, L_eval) + 1)
    
    L_evil = np.array([4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75])
    for i in range(len(L_evil)):
        E_val = model_energy(L_evil[i], a0)
        E_val2 = model_energy(L_evil[i], -1*a_big)
        E_val3 = model_energy(L_evil[i], -10*a_big)
        #print(E_val)
        for j in range(len(E_val)):    

            ax[0].plot(L_evil[i], E_val[j], color = "#2b7b7a", marker = 'o', markersize = 6, ls = 'none')
            ax[0].plot(L_evil[i], E_val[j], color = "#F2F5F9", marker = 'o', markersize = 2, ls = 'none')
            ax[1].plot(L_evil[i], E_val2[j], color = "#2b7b7a", marker = 'o', markersize = 6, ls = 'none')
            ax[1].plot(L_evil[i], E_val2[j], color = "#F2F5F9", marker = 'o', markersize = 2, ls = 'none')
            ax[2].plot(L_evil[i], E_val3[j], color = "#2b7b7a", marker = 'o', markersize = 6, ls = 'none')
            ax[2].plot(L_evil[i], E_val3[j], color = "#F2F5F9", marker = 'o', markersize = 2, ls = 'none')
    #plt.subplots_adjust(top = 0.99)
    plt.savefig("/home/ross/Documents/MPhys/Plots/analytic_energies.svg", format = 'svg', dpi = 1000)
    plt.show()


    #for j in range(18):
    #    En0, En1 = En_vol(L, g[0,j], nu[0,j], d[0], L_norm, (1*a0))#

    #    plt.plot(L, En0, color = "grey")
    #for i in range(len(E_val)):
    #    plt.hlines(E_val[i], xmin = 4, xmax = 10, ls = 'dashed')
  
    #plt.show()

main(4.6, -0.2, a_big = 1)