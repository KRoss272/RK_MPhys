import numpy as np
import matplotlib.pyplot as plt
from utils import *


def slope(save, compare, roots = None):
    if roots == None:
        roots = np.load("/home/ross/Documents/MPhys/Scripts/data/zeta_roots.npy")
        #In this case we're only interested in the first 6 roots so we'll just cut the data
        #roots = roots[roots < 6]
    n_sq = np.load("/home/ross/Documents/MPhys/Scripts/data/int_vectors.npy")
    
    
    
    slope = np.zeros(len(roots))
    for i in range(len(slope)):
        slope[i] = summation_derivative(roots[i], n_sq) - integral_derivative(roots[i]) 
    print(slope)
    if save == True:
        np.save("/home/ross/Documents/MPhys/Scripts/data/slope_coefficent.npy", slope)

    """Now calculate the numeric derivative to compare"""
    if compare == True:
        slope_num = np.zeros(len(roots))
        epsilon = 1e-5
        for i in range(len(slope_num)):
            #Evaluate change in F about the root
            slope_num[i] = (F((roots[i] + epsilon), n_sq) - F((roots[i] - epsilon), n_sq))/(2*epsilon)

        
        plt.plot(roots, abs(1 - slope_num/slope))
        plt.show()

    return slope

#slope(save = False, compare = True)

"""Function which uses the known roots of the zeta function and a taylor expansion to solve the quantisation
condition without the need for root finding"""
def quick_energies(a, L, root, c):
    #if any(c) == 0:
    #W    c = slope(False ,roots = root, compare = False)
    q_sq = root - (np.pi*L)/(a*c)
    return 2*np.sqrt(q_sq2p_sq(q_sq, L) + 1)

def quick_energies2d(parameter, L, root, c):
    a = parameter[0]
    r = parameter[1]
    q_sq = (root - (np.pi*L)/(a*c)) * (c*L) / (c*L - r * 2 * np.pi**3)
    return 2*np.sqrt(q_sq2p_sq(q_sq, L) + 1)