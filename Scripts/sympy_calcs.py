#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 20 10:45:43 2026

@author: ross
"""
from sympy import diff, symbols, limit, fraction, lambdify, erfi, exp, Add, sqrt

import numpy as np

q_sq = symbols('q__2')
n_sq, alpha = symbols('n__2 alpha', constant = True)

def get_int_coeffs(pole, order, alp):
    # initial expression
    a  = -2.0 * sqrt(np.pi**3/alpha) * exp(alpha * q_sq)
    b = 2.0*(np.pi**2)*sqrt(q_sq) * erfi(sqrt(alpha * q_sq))

    f = a+b
    coeff = np.zeros(order)
    """Use Lambdify to evaluate the term at a value of q and then use numpy
       to perform the sum over the n_vecs"""
    for i in range(len(coeff)):
        if i > 0:
            f = diff(f, q_sq)
        func = lambdify([q_sq, alpha], f, modules = ['numpy', 'scipy'])
        coeff[i] = func(pole, alp)
    
    return coeff

"""Coefficients for the simple part of the expansion"""
def get_coeffs(n, pole, order, alp):
    

    #Initial expression
    a = exp(alpha*(q_sq - n_sq))
    b = q_sq - n_sq
    
    f = a/b
    
    
    coeff = np.zeros(order)
    
    """Use Lambdify to evaluate the term at a value of q and then use numpy
       to perform the sum over the n_vecs"""
       
    for i in range(len(coeff)):
        if i > 0:
            f = diff(f, q_sq)
        func = lambdify([q_sq, alpha, n_sq], f, 'numpy')
        coeff[i] = np.sum(func(pole, alp, n))
    
    return coeff

"""This is my cheat code :)  These coeffs are also really small compared to the other contributions"""
def coeff_calc(order, c, alpha):
    
    small_n = np.arange(1, order+1)
    return (1/small_n) * c * np.power(alpha, small_n)

"""This and below are not strictly needed since we have the cheat code"""
def hopital(f, g, n):
    
    #Take the derivative of the numerator and denominator
    f_prime = diff(f, q_sq)
    g_prime = diff(g, q_sq)
    
    #Take the limit to n for the quotiant of f' and g' 
    lim = limit((f_prime/g_prime), q_sq, n).n()
   
    #If our expression is still infinite we must repeat l'hopital's rule
    if lim == np.inf or lim == -1*np.inf:
        lim = hopital(f_prime, g_prime, n)

    
    return lim

def main():
    #Set values and initial expression
    alpha = 1/4
    c_1 = 12

    a = c_1 * (exp(alpha*(q_sq - 2)) - 1)
    b = q_sq - 2

    A = a/b



    N = 10 #Number of orders to calculate to
    coeff = np.zeros(N) #Empty array to populate with values
    n = 2 #Pole to expand around


    for i in range(N):
        #Diffentiate if order > 0
        if i > 0:
            A = diff(A, q_sq)
        
        #Seperate the function into summed terms and take the limits individually
        terms = Add.make_args(A)
        lim_terms = np.zeros(len(terms))
        
        for j in range(len(terms)):
            
            #Seperate the function into num and denom
            a, b = fraction(terms[j])
        
            lim_terms[j] = hopital(a, b, n)
    
    
    
        #Calculate the coefficient
        coeff[i] = np.sum(lim_terms)
    

    print(coeff)







      