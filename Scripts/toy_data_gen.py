import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from utils import *


"""Takes a central energy, desired mean variance and desired number of samples and generates a distribution"""
def gen_samples(E, mean_var, N, seed = None):
    rng = np.random.default_rng(seed)
    
    std = np.sqrt(mean_var * N) 
    arr = np.array(rng.normal(E, std, N))

    #plt.hist(arr, label = f"E - mean = {np.round(abs(1 - np.mean(arr)/E), 4)}, mean _var ={np.round(mean_var, 4)} ")
    #plt.legend()
    #plt.show()

    return arr


"""Generate data for a0, r0, c0 - Note that the c0 term is quite an aggresive shift down as q^2 grows"""
def data_gen(N, save, a, r = 0.0, c = 0.0, seed = None, plot = False):
    rng = np.random.default_rng(seed)

    L = np.array([4, 5, 6])
    E_vals = np.zeros((6, len(L)))
    E_sample = np.zeros((6, len(L), N))

    #Generate random errors between 1% and 3%
    E_err = rng.uniform(0.001, 0.005, size = E_vals.shape)
    #print(f"E_err = {E_err}")



    for i in range(len(L)):
        #Calculate the 'real' data
        E_vals[:, i] = model_energy(L[i], a, r, c)
        print(model_energy(L[i], a, r, c))
        for j in range(len(E_vals)):
           #Generate some gaussian noise around that data
           E_sample[j,i] = gen_samples(E_vals[j, i], E_err[j, i], N, seed)
           #print(np.mean(E_sample[j, i]))
    #print(np.mean(E_sample, axis = 2))
    #print(f"E_vals = {E_vals}")

    """Plot for testing"""

    if plot == True:
        q_sq = np.load("/home/ross/Documents/MPhys/Scripts/data/momenta.npy")
        q_sq = q_sq[q_sq < 6]
        n_sq = np.load("/home/ross/Documents/MPhys/Scripts/data/int_vectors.npy")
        f = np.zeros(len(q_sq))

        for i in range(len(q_sq)):
            f[i] = model_func(q_sq[i], n_sq, L[0], a, r, c)

        E_vals = model_energy(L[0], a, r, c)
        #print(E_vals)

        E_sampled = np.zeros(len(E_vals))

        for i in range(len(E_vals)):
            E_sampled[i] = np.mean(gen_samples(E_vals[i], E_err[:, 0][i], N))
        

        plt.plot(2*np.sqrt(q_sq2p_sq(q_sq, L[0]) + 1), f)
        for i in range(len(E_vals)):  
            plt.vlines(E_vals[i], -1000, 1000, color = "firebrick", linewidth = 1.75, linestyle = 'dashed')
            plt.vlines(E_sampled[i], -1000, 1000, color = "green", linewidth = 1.75, linestyle = 'dashed')

        plt.grid()
        plt.show()

    if save == True:  
        np.save("/home/ross/Documents/MPhys/Scripts/data/E_sample.npy", E_sample)
    return E_sample

data_gen(N = 100, a = 2.0, r = 0.01, c = 0.0005, save = False, plot = False)