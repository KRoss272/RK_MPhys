import numpy as np
from scipy import special
import itertools as it


"""Calculates the Integral part of the zeta function"""
def integral(q_sq, alpha = 0.25):
    a  = -2.0 * np.sqrt(np.pi**3/alpha) * np.exp(alpha * q_sq)
    b = 2.0*(np.pi**2)*np.sqrt(q_sq) * special.erfi(np.sqrt(alpha * q_sq))
    return a+b

"""Derivative of the integral at the root"""
def integral_derivative(root, alpha = 0.25):
    return np.pi**2/(np.sqrt(root)) * (special.erfi(np.sqrt(alpha*root)))

"""Performs the summation part of the zeta function"""
def summation(q_sq, n_sq, alpha = 0.25):
        
    diff = q_sq - n_sq
    
    #Check for when diff = 0 to avoid divide by 0 
    for i in range(len(diff)):
    
        if diff[i] == 0:
        
            diff[i] = np.nan
    
    exponent = alpha*diff
    #print(f"Sum {np.sum((np.exp(exponent))/diff)}")
    return np.sum((np.exp(exponent))/diff) 

"""Derivative of the sum at the root"""
def summation_derivative(root, n_sq, alpha = 0.25):
    diff = root - n_sq
    return np.sum((alpha*np.exp(alpha*diff))/diff - (np.exp(alpha*diff))/(np.square(diff)))

""""The unmodified zeta function"""
def F(q_sq, n_sq, alpha = 0.25):
    return summation(q_sq, n_sq, alpha) - integral(q_sq, alpha)

"""Model for the quantisation condition up to O(p^4)"""
def model_func(q_sq, n_sq, L, a, r = 0, c = 0, alpha = 0.25):
    p_sq = q_sq2p_sq(q_sq, L)
    #print(q_sq)
    #print(p_sq**2*np.pi*L)
    return F(q_sq, n_sq, alpha) + np.pi * L * ((1/a) - 0.5*r*p_sq - c*(p_sq**2))

"""Energies from model up to O(p^4)"""
def model_energy(L, a, r = 0, c = 0, alpha = 0.25):
    n_sq = np.load("/home/ross/Documents/MPhys/Scripts/data/int_vectors.npy")
    bounds = np.array([[0.001, 0.999], [1.001, 1.999], [2.001, 2.999], [3.001, 3.999], [4.001, 4.999], [5.001, 5.999]])
    roots = []
    for i in range(len(bounds)):
        root = root_find(model_func, bounds[i], 1e-7, kwargs = [n_sq, L, a, r, c])
        roots.append(root)

    roots = np.array(roots)
    return 2*np.sqrt(q_sq2p_sq(roots, L) + 1)

""" scalar product of vector with itself """
def vdot(v):
    return v[0]*v[0]+v[1]*v[1]+v[2]*v[2]

""" Find the roots of some function F"""
def root_find(F, bound, tol, kwargs):
      
    if np.sign(F(bound[0], *kwargs)) == np.sign(F(bound[1], *kwargs)):

        raise Exception("No root in this bound")
        
    #Get midpoint of a and b  
    c = (bound[0] + bound[1])/2
    
    if np.abs(F(bound[0], *kwargs)) < tol:
        #c is a root
        return c
    
    elif np.sign(F(bound[0], *kwargs)) == np.sign(F(c, *kwargs)):
        new_bound = (c, bound[1])
        return root_find(F, new_bound, tol, kwargs)
    
    elif np.sign(F(bound[1], *kwargs)) == np.sign(F(c, *kwargs)):
        new_bound = (bound[0], c)
        return root_find(F, new_bound, tol, kwargs)  
    
""" Find the radius of convergence of an expansion of the zeta function"""
def convergance(point, poles):
    
    diff = abs(poles - point)
    radius = np.min(diff[diff != 0])
    
    return [(point - radius), (point + radius)]

""" Converts from dimensionless momenta to c.o.m momenta"""
def q_sq2p_sq(q_sq, L):
    return q_sq * np.square((2*np.pi)/(L))

"""Takes a central energy, desired mean variance and desired number of samples and generates a distribution"""
def gen_samples(E, mean_var, N, seed = None):
    rng = np.random.default_rng(seed)
    
    std = np.sqrt(mean_var * N) 
    arr = np.array(rng.normal(E, std, N))
    return arr
    
"""Used in below function"""    
def generate_perm_matrix(init_row, rows):
    
    matrix_row = np.zeros((8, 3, 3))
    matrix = np.zeros((3, 3))
    matrix[0] = init_row
    matrices = np.array(list(it.permutations(rows, 2)))

    j = 0
    for i in range(len(matrices)):
        current_matrix = matrices[i]
        
        #print(np.max((np.nonzero(current_matrix[0]))))
        if np.max(np.nonzero(current_matrix[0]) != np.max(np.nonzero(current_matrix[1]))):
            matrix[1] = current_matrix[0]
            matrix[2] = current_matrix[1]
    
      
            matrix_row[j] = matrix 
            j += 1 
    

    return matrix_row

"""Generates the octahedral symmetry group"""
def generate_sym_group():
    
    #These are the possible rows that will populate our rotation matrices
    rows = np.array([[1, 0, 0],
                     [0, 1, 0],
                     [0, 0, 1],
                     [-1, 0, 0],
                     [0, -1, 0],
                     [0, 0, -1]])
   
    group = np.zeros((8, 6, 3, 3))

    for i in range((len(rows))):
        mask = np.ones(len(rows), bool)
        mask[i] = False
        mask[(i+3) % len(rows)] = False
        masked_rows = rows
        group[:, i] = generate_perm_matrix(rows[i], masked_rows[mask])
   

    
    return group