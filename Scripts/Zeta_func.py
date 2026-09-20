#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov  4 11:42:24 2025

@author: ross
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import factorial
from utils import *
from sympy_calcs import coeff_calc, get_coeffs, get_int_coeffs

plt.rcParams['text.usetex'] = True
plt.rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})

"""This group of functions calculates the 1st n derivatives"""
def d1(func, q_sq, n_sq, alpha, delta = 1e-5):
    return (func((q_sq + delta), n_sq, alpha) - func((q_sq - delta), n_sq, alpha))/(2*delta) 

def d2(func, q_sq, n_sq , alpha, delta = 1e-5):
    return (d1(func, (q_sq + delta), n_sq, alpha, delta) - d1(func, (q_sq - delta), n_sq, alpha, delta)) / (2 * delta)

def d3(func, q_sq, n_sq, alpha, delta = 1e-5):
    return (d2(func, (q_sq + delta), n_sq, alpha, delta) - d2(func, (q_sq - delta), n_sq, alpha, delta)) / (2 * delta)

def expansion(q_sq, n_sq, Z, roots, order, alpha = 0.25):   
    q_temp, func_temp = 0, 0
    poles = np.array([0, 1, 2, 3, 4, 5, 6, 8, 9, 10])
    funcatroot = np.zeros(len(q_sq))

    root_coeffs = np.zeros((len(roots), order))
    root_coeffs2 = np.zeros((len(roots), order))
    
    pole_coeffs = np.zeros((len(poles), order+1))
    pole_coeffs2 = np.zeros((len(poles), order+1))
    #First expand the sum around the function roots we calculated
    for i in range(len(roots)):
        sum_coeffs = get_coeffs(n_sq, roots[i], order, alpha)
        int_coeffs = get_int_coeffs(roots[i], order, alpha)
        root_coeffs[i] = get_coeffs(n_sq, roots[i], order, alpha)  
        root_coeffs2[i] = sum_coeffs - int_coeffs
        print(f"Coeffs of root {np.round(roots[i], 2)},= {np.round(root_coeffs[i], 2)}")
        #print(f"Coeffs of root {np.round(roots[i], 3)},= {np.round(root_coeffs2[i], 3)}")
        q_low, q_high = convergance(roots[i], poles)

        #Restrict q_sq to be values within the radius of convergance of the series
        q_roots = q_sq[np.where((q_sq > q_low) & (q_sq < q_high))]
        
        #sum up expansion terms w/familiar Taylor formula
        sum_series = 0
        sum_series2 = 0#np.zeros(order)
        for j in range(order):
            
            sum_series += (root_coeffs[i,j]/factorial(j)) * np.power((q_roots - roots[i]), j)
            sum_series2 += (root_coeffs2[i,j]/factorial(j)) * np.power((q_roots - roots[i]), j)
            
        func_roots = sum_series - integral(q_roots, alpha)
        funcatroot[np.where((q_sq > q_low) & (q_sq < q_high))] = func_roots
        #funcatroot[np.where((q_sq > q_low) & (q_sq < q_high))] = sum_series2

        """
        if i == 3:

            Z_exact = np.zeros(len(q_roots))

            for j in range(len(q_roots)):
                Z_exact[j] = F(q_roots[j], n_sq, alpha)
                           

            fig, ax = plt.subplots(2, 1, sharex=True)
        #plt.plot(q_roots, func_roots, color = 'green', linestyle = 'dashed')
            ax[0].plot(q_roots, Z_exact, lw = 2.5, color = 'firebrick')
            ax[0].plot(q_roots, func_roots, color = '#0051BA', ls = '-.', label = 'Expansion about $q^2_{root} = 4.252$')
            ax[1].set_xlabel(f"$q^2$", fontsize = 'x-large')
            ax[0].set_ylabel(f"$Z(q^2)$", fontsize = 'x-large')
            ax[0].set_xlim(q_low, q_high)
            ax[0].set_ylim(-500, 500)
            ax[1].plot(q_roots, abs(1 - sum_series2/Z_exact), color = '#0051BA', lw = 2.0)
            ax[1].set_ylabel("$|1 - Z_{ S }(q^2)/Z(q^2)|$")
            plt.savefig("/home/ross/Documents/MPhys/Plots/root_expand.pdf")
            plt.show()

        """
    #np.save("/home/ross/Documents/MPhys/Scripts/data/root_coefficients.npy", root_coeffs)
    #Now we seperate out the poles and then expand the remaining sum around those q^2 values
    

    func_full = np.zeros(len(q_sq))

   
    for i in range(len(poles)):
        pole = poles[i]
        
        #This seperates out the poles
        n_pr = n_sq[n_sq != pole]
        degen = len(n_sq) - len(n_pr)


        #Restrict q_sq to values within the radius of convergence
        q_low, q_high = convergance(pole, poles)   
                
        q_pole = q_sq[np.where((q_sq > q_low) & (q_sq < q_high))]
        #This is the portion of coefficients calculated for the section we removed.
        coeff = coeff_calc(order, degen, alpha)

        series_coeff = get_coeffs(n_pr, pole, order, alpha) + coeff
        int_coeff = get_int_coeffs(pole, order, alpha)
        #print(f"Coeffs of pole {pole},= {np.round(series_coeff, 3)}")

        pole_coeffs[i, 0] = degen #Laurents series coefficient term 
        pole_coeffs2[i, 0] = degen
        pole_coeffs[i, 1:] = series_coeff 
        pole_coeffs2[i, 1:] = series_coeff - int_coeff
        print(f"Coeffs of pole {np.round(pole, 2)},= {np.round(pole_coeffs[i], 2)}")
        #print(f"Coeffs of pole2 {np.round(pole, 3)},= {np.round(pole_coeffs2[i], 3)}")
        
                
        #Sum up expansion terms
        S_pole_removed = 0
        func_pole_removed = 0
        for j in range(order):
                    
            S_pole_removed += (series_coeff[j]/factorial(j)) * np.power((q_pole - pole), j)
            func_pole_removed += (series_coeff[j] - int_coeff[j])/(factorial(j)) * np.power((q_pole - pole), j)
        
        #Our expansion is actually a laurentz series so we have to add in the c_{-1} term   
        #This is now an estimation of the sum around the poles
        sum_full = S_pole_removed + pole_coeffs[i,0]/(q_pole - pole)
        func_pole2 = func_pole_removed + pole_coeffs[i, 0]/(q_pole-pole)
        #plt.plot(q_pole, sum_full)
        #plt.title("Sum Full")
        #plt.show()        
        #So the full function is given by this, noting that we know the integral exactly
        func_poles = sum_full - integral(q_pole, alpha)
     
        #plt.plot(q_pole, func_poles, color = 'green', linestyle = 'dashed')
        #plt.plot(q_pole, func_poles, color = 'green', linestyle = 'dashed')
        #plt.plot(q_pole, func_pole2, color = 'firebrick', ls = '-.')

        if i > 0:
            q_inter, qp_ind, qt_ind = np.intersect1d(q_pole, q_temp, assume_unique = True, return_indices = True)
            
            q_inter, q_ind, _ = np.intersect1d(q_sq, q_inter, assume_unique = True, return_indices = True)
            Z_temp = Z[q_ind]
            func_temp = func_temp[qt_ind]
            func_poles_intersect = func_poles[qp_ind]

            func_intersection = np.zeros(len(q_inter))

            for j in range(len(q_inter)):
                
                if abs(Z_temp[j] - func_temp[j]) < abs(Z_temp[j] - func_poles_intersect[j]):
                    func_intersection[j] = func_temp[j]

                else:
                    func_intersection[j] = func_poles_intersect[j]

            func_poles[qp_ind] = func_intersection

            func_full[np.where((q_sq > q_low) & (q_sq < q_high))] = func_poles

        else:
            func_full[np.where((q_sq > q_low) & (q_sq < q_high))] = func_poles
       
        func_temp = sum_full - integral(q_pole, alpha)
        q_temp = q_sq[np.where((q_sq > q_low) & (q_sq < q_high))]
    

    #np.save("/home/ross/Documents/MPhys/Scripts/data/pole_coefficients.npy", pole_coeffs)

    

    func_best = np.zeros(len(Z))

    delta1 = abs(func_full - Z)
    delta2 = abs(funcatroot - Z)

    func_best[delta1 <= delta2] = func_full[delta1 <= delta2] 
    func_best[delta2 < delta1] = funcatroot[delta2 < delta1]

    return func_best
    
"""This is for fixed F and varying q, - The main plot"""
def Zeta_func(n_sq, q_len, numeric_derivatives, order, save, expand): 
    
    alpha = 0.25 #Frankly not overkill
    
    #Calculate zeta function
    q_sq = np.square(np.linspace(0, 4, q_len))
    Z = np.zeros(len(q_sq))
    Z_diff = np.zeros(len(q_sq))
    for i in range(len(Z)):
        Z[i] = F(q_sq[i], n_sq, alpha)
        Z_diff[i] = summation_derivative(q_sq[i], n_sq, alpha) - integral_derivative(q_sq[i], alpha)
   
    #Root finding the zeta function
    bounds = np.array([[0.01, 0.99], [1.01, 1.99], [2.01, 2.99], [3.01, 3.99], [4.01, 4.99], [5.01, 5.99], [6.01, 7.99], [8.01, 8.99], [9.01, 9.99]])
    roots = []
    
    for i in range(len(bounds)):
        
        root = root_find(F, bounds[i], 1e-7, [n_sq, alpha])
        print(f"q^2 value of root {root}")
        print(f"Corresponding function value {F(root, n_sq, alpha)}")
        print(                                                      )
        roots.append(root)
    roots = np.array(roots)
    #Need to impose limits on our plot otherwise it goes crazy
    ylim = 1000
    xlim = 10
    
    #These are really all just for convenience
    q_sq = q_sq[Z < ylim]
    Z_diff = Z_diff[Z < ylim]
    Z = Z[Z < ylim]
    
    q_sq = q_sq[Z > -ylim]
    Z_diff = Z_diff[Z> -ylim]
    Z = Z[Z > -ylim]
    
    
    Z = Z[q_sq < xlim]
    Z_diff = Z_diff[q_sq < xlim]
    q_sq = q_sq[q_sq < xlim]
    

    fig, ax = plt.subplots(2, 1, sharex=True)
    #Make the plot of the full function 
    ax[0].plot(q_sq, Z, lw = 2.5, color = '#c73c41')
    #plt.plot(q_sq, Z_diff)
    ax[0].axhline(y = 0, xmin = np.min(q_sq), xmax = np.max(q_sq), color = 'black', lw = 0.5)
    ax[0].set_ylabel("$Z(q^2)$", fontsize = 'x-large')
    #plt.hlines(0, xmin = 0, xmax = xlim, linewidth = 0.5, color = 'black')

    
    #Plot the roots as vlines
    #for i in range(len(roots)):  
    #    plt.vlines(roots[i], -1000, 1000, color = 'firebrick', linewidth = 0.75, linestyle = 'dashed')

    #Function from expansion
    if expand == True:
        func_best = expansion(q_sq, n_sq, Z, roots, order, alpha)

        ax[0].plot(q_sq, func_best, color = "#2b7b7a", linestyle = '-.')
        ax[0].set_xlim(0, xlim)
        ax[0].set_ylim(-500, 500)
        ax[1].set_xlabel("$q^2$", fontsize = 'x-large')
        #plt.show()

        ax[1].plot(q_sq, abs(1 - func_best/Z), color = '#2b7b7a', lw = 2.0)
        ax[1].set_ylabel("$|1 - Z_{ S }(q^2)/Z(q^2)|$")
        ax[1].plot()
        plt.savefig("/home/ross/Documents/MPhys/Plots/full_expand.svg", format = 'svg', dpi = 1000)
        
        plt.show()
    else:
        plt.show()
    
    if save == True:
        np.save("/home/ross/Documents/MPhys/Scripts/data/zeta_func.npy", Z)
        np.save("/home/ross/Documents/MPhys/Scripts/data/zeta_func_approximation.npy", func_best)
        np.save("/home/ross/Documents/MPhys/Scripts/data/momenta.npy", q_sq)
        np.save("/home/ross/Documents/MPhys/Scripts/data/int_vectors.npy", n_sq)
        np.save("/home/ross/Documents/MPhys/Scripts/data/zeta_roots.npy", roots)
    
def alpha_stab_plot(n_sq, q_sq = 9.95):
    
    alpha_inv = np.array([1, 2, 4, 8])
    alpha = 1/alpha_inv
    
    Z = np.zeros(len(alpha))
    Z_diff = np.zeros(len(alpha))
    int = np.zeros(len(alpha))
    
    for i in range(len(alpha)):    
        Z[i] = F(q_sq, n_sq, alpha[i])
        Z_diff[i] = summation_derivative(q_sq, n_sq, alpha[i]) - integral_derivative(q_sq, alpha[i])
        int[i] = integral(q_sq, alpha[i])
 
    print(f"Z = {Z}, alpha = {alpha}")
    print(f"dZ/dq = {Z_diff}, alpha = {alpha}")
    #print(f"Int = {int}, alpha = {alpha} ")
    plt.plot(alpha_inv, Z_diff)
    plt.plot(alpha_inv, Z_diff, 'x', color = 'firebrick')
    plt.show()

def main(numeric_derivatives, order, expand):
        
    #Genererate integer 3 vectors 
    n_len = 16
    n_vals = np.linspace((-1*n_len), n_len, (2*n_len + 1))
    n = []
    

    for i in range(len(n_vals)):
        n_x = n_vals[i]
        for j in range(len(n_vals)):
            n_y = n_vals[j]
            for k in range(len(n_vals)):
                n_z = n_vals[k]
                n_vec = np.array([n_x, n_y, n_z])
                magnitude = vdot(n_vec)
                n.append(magnitude) 
                
    n_sq = np.sort(np.array(n))

    #Now lets set our parameters
    cut = 1500#This is our lambda [but that name is taken :(]
    n_sq = n_sq[:cut] #Cut n values after lambda
    print(f"Cut = {cut}")
    """Make a plot of how Z goes with 1/alpha"""
    #alpha_stab_plot(n_sq)
    
    """Now calculate the Zeta function for varying Z"""  
    Zeta_func(n_sq, 100000, numeric_derivatives, order, save = False, expand = expand)
    
main(numeric_derivatives = False, order = 4, expand = True)
    

"""This is the main program, numeric_derivatives = true will calculate the numeric derivatives to 5 terms.

Also: if you take out the if statements controlling that so the numeric and and analytic derivatives both run then there
is some currently commented out code that will find the percentage difference (order must be set to 5 to match numeric order) 


Accompanying Functions:
    
simple_coeffs.py lends the get_coeffs function and gives the analytic coefficients up to the specified order

root_finder.py does what it says on the tin pretty much

limit_calc.py calculates the coefficients for the pole removed term we pulled out, using the 
formula we talked about (reffered to as coeff_calc)

Finally EnergyBoxsize.py just has a tiny function for taking the scalar product. I should probably 
just store the n array seperately, it's probably quite cumbersome to keep re-calculating it'


Note that order counts terms not the nth derivative so order = nth derivative + 1"""    
