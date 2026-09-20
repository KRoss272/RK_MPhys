import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar, minimize, fmin
from scipy.special import erfi
from tqdm import tqdm
from time import perf_counter, time
from utils import *
from expansion_slope import *

plt.rcParams['text.usetex'] = True
plt.rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})

"""Perform a bootstrap algorithm to find the error on a0"""
def bootstrap(energies, k, N, Fast):
    rng = np.random.default_rng()
    k = 1000
    a_min = np.zeros(k)
    L = np.array([4, 5, 6])

    for i in tqdm(range(k)):
        energies_sampled = rng.choice(energies, N, axis = 2)
        E_mean = np.mean(energies_sampled, axis = 2)
        #print(E_mean)
        E_std = np.std(energies_sampled, axis = 2)
        E_err = np.square(E_std)/N

        if Fast == True:
            a_min[i] =  minimize_scalar(chi2_calc, [0.1, 10], args = (L, E_mean, E_err, True)).x
        else:
            a_min[i] =  minimize_scalar(chi2_calc, [0.1, 10], args = (L, E_mean, E_err, False)).x

    a_avg = np.sum(a_min)/k #mean of a0
    a_sq_avg = np.sum(np.square(a_min))/k #mean of a0^2
    return np.sqrt(a_sq_avg - np.square(a_avg))


def bootstrap2d(energies, k, N):
    rng = np.random.default_rng()
    k = 1000
    parameter = np.zeros((k, 2))
    L = np.array([4, 5, 6])

    for i in tqdm(range(k)):
        energies_sampled = rng.choice(energies, N, axis = 2)
        E_mean = np.mean(energies_sampled, axis = 2)
        #print(E_mean)
        E_std = np.std(energies_sampled, axis = 2)
        E_err = np.square(E_std)/N

   
        parameter[i] =  minimize(fit_2d, x0 = [1, 0.1], args = (L, E_mean, E_err)).x


    a_avg = np.sum(parameter[:,0])/k #mean of a0
    a_sq_avg = np.sum(np.square(parameter[:,0]))/k #mean of a0^2
    a_err = np.sqrt(a_sq_avg - np.square(a_avg))

    r_avg = np.sum(parameter[:,1])/k
    r_sq_avg = np.sum(np.square(parameter[:,1]))/k
    r_err =  np.sqrt(r_sq_avg - np.square(r_avg))

    return [a_err, r_err]


def fit_2d(parameter, L = None, E_mean = None, E_err = None):
        E_model = np.zeros(E_mean.shape)

        roots = np.load("/home/ross/Documents/MPhys/Scripts/data/zeta_roots.npy")
        coeffs = np.load("/home/ross/Documents/MPhys/Scripts/data/slope_coefficent.npy")
        coeffs = coeffs[roots < 6]
        roots = roots[roots < 6]
        
        for i in range(len(L)):
            E_model[:,i] = quick_energies2d(parameter, L[i], roots, coeffs)

        return np.sum(np.square(E_mean - E_model)/E_err)

def chi2_calc(a, L, E_mean, E_err, Fast = True):

    E_model = np.zeros(E_mean.shape)
    
    if Fast == True:
        #Load in the known roots of the zeta function and it's first derivative @ the root
        roots = np.load("/home/ross/Documents/MPhys/Scripts/data/zeta_roots.npy")
        coeffs = np.load("/home/ross/Documents/MPhys/Scripts/data/slope_coefficent.npy")
        coeffs = coeffs[roots < 6]
        roots = roots[roots < 6]
        

        for i in range(len(L)):
            E_model[:,i] = quick_energies(a, L[i], roots, coeffs)
    else:
        for i in range(len(L)):
            E_model[:, i] = model_energy(L[i] ,a)

    return np.sum(np.square(E_mean - E_model)/E_err)

def chi2_minima(N):
    
    L = np.array([4, 5, 6])
    """Get the toy lattice data"""
    energies = np.load("/home/ross/Documents/MPhys/Scripts/data/E_sample.npy")
    E_mean = np.mean(energies, axis = 2)
    E_std = np.std(energies, axis = 2)
    E_err = np.square(E_std)/N
    
    #The calculation done with the expansion
    t1 = perf_counter()
    a0_min = minimize_scalar(chi2_calc, [0.1, 20], args = (L, E_mean, E_err, True)).x  
    t2 = perf_counter()
    #np.save("/home/ross/Documents/MPhys/Scripts/data/quickT_min.npy",(t2-t1))

    print(t2 - t1)

    #Bootstrap
    t1 = perf_counter()
    print(f"Approximation: a0 = {a0_min} +- {bootstrap(energies, N, N, True)}")
    t2 = perf_counter()
    #np.save("/home/ross/Documents/MPhys/Scripts/data/quickT_bootstrap.npy",(t2-t1))

    t1 = perf_counter()
    min2d = minimize(fit_2d, x0 = [1, 0.1], args = (L, E_mean, E_err)).x
    t2 = perf_counter()
    np.save("/home/ross/Documents/MPhys/Scripts/data/quickT_2dmin.npy",(t2-t1))
    print(t2 - t1)

    t1 = perf_counter()
    a_err, r_err = bootstrap2d(energies, N, N)
    t2 = perf_counter()
    np.save("/home/ross/Documents/MPhys/Scripts/data/quickT_2dbootstrap.npy",(t2-t1))
    print(f"Approx2D: a_0 = {min2d[0]} \pm {a_err}, r_0 = {min2d[1]} \pm {r_err}")
    print(t2 - t1)

    #The full calculation -'slow' mode
    t1 = perf_counter()
    a0_min_2 = minimize_scalar(chi2_calc, (0.1, 20), args = (L, E_mean, E_err, False)).x
    t2 = perf_counter()
    #np.save("/home/ross/Documents/MPhys/Scripts/data/slowT_min.npy",(t2-t1))

    print(t2-t1)
    print(a0_min_2)

    t1 = perf_counter()
    print(f"Full algorithm: a0 = {a0_min_2} +- {bootstrap(energies, N, N, False)}")
    t2 = perf_counter()
    #np.save("/home/ross/Documents/MPhys/Scripts/data/slowT_bootstrap.npy",(t2-t1))

    #print(a0_min - a0_min_2)
    a0 = np.linspace(0.5, 200, 10000)
    chi = np.zeros(len(a0))
    for i in tqdm(range(len(a0))):
        chi[i] = chi2_calc(a0[i], L, E_mean, E_err, Fast = True) 

    plt.plot(a0, chi)
    plt.plot(a0_min, chi2_calc(a0_min, L, E_mean, E_err, Fast = True), '.')
    plt.plot(a0[np.argmin(chi)], np.min(chi), 'x')
    plt.show()
    return a0_min

    
chi2_minima(N = 100)







