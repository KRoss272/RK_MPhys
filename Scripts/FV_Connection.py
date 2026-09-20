#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 27 10:22:53 2026

@author: ross
"""
import numpy as np
import matplotlib.pyplot as plt
from utils import *

plt.style.use('seaborn-v0_8-ticks')
plt.rcParams['text.usetex'] = True
plt.rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})

def Func(q_sq, v_sq, L):
    denom = np.pi*L*(q_sq - v_sq)
    return np.sum(1/denom)

def main(L = 4, m = 1):
    Z = np.load("/home/ross/Documents/MPhys/Scripts/data/zeta_func.npy")
    print(np.max(Z)/(np.pi*L))
    q_sq = np.load("/home/ross/Documents/MPhys/Scripts/data/momenta.npy")
    v_sq = np.load("/home/ross/Documents/MPhys/Scripts/data/int_vectors.npy")

    Z_corr = Z/(np.pi*L) 

    f = np.zeros(len(q_sq))
    for i in range(len(q_sq)):
        f[i] = Func(q_sq[i], v_sq, L)

    ylim = 1000
    xlim = 10

    q_sq = q_sq[f < ylim]
    Z = Z[f < ylim]
    f = f[f < ylim]

    q_sq = q_sq[f > -ylim]
    Z = Z[f > -ylim]
    f = f[f > -ylim]

    f = f[q_sq < xlim]
    Z = Z[q_sq < xlim]
    q_sq = q_sq[q_sq < xlim]
    
    fig, ax = plt.subplots()

    ax.plot(q_sq, f, color = "#2b7b7a", lw = 2.5, label = f"$\zeta_1(q^2, L = 4)$")
    ax.plot(q_sq, Z_corr, color = "#c73c41", lw = 2.5, label = f"$\zeta_0(q^2, L = 4)$")
    ax.set_xlim(6, 8)
    ax.set_ylim(-30, 30)
    ax.set_xlabel("$q^2$", fontsize = 'x-large')
    ax.set_ylabel("$\zeta_i(q^2, L)$", fontsize = 'x-large')
    plt.legend(fontsize = 'x-large')
    plt.savefig("/home/ross/Documents/MPhys/Plots/PIL_conversion.pdf")
    plt.show()
    
    fig, ax = plt.subplots(2)

    ax[1].plot(q_sq, f, color = '#0051BA', lw = 2.5, label = f"$Z_1(q^2)$")
    ax[1].plot(q_sq, Z_corr, color = 'firebrick', lw = 2.5, label = f"$Z_1(q^2)$")
    ax[1].set_xlim(6, 8)
    ax[1].set_ylim(-30, 30)
    

    ax[0].plot(q_sq, f, color = '#0051BA', lw = 2.5, label = f"$Z_1(q^2)$")
    ax[0].plot(q_sq, Z_corr, color = 'firebrick', lw = 2.5, label = f"$Z_1(q^2)$")
    ax[0].set_xlim(4, 5)
    ax[0].set_ylim(-30, 30)
    plt.show()

    plt.plot(q_sq, (Z_corr - f))
    plt.xlabel("q^2")
    plt.ylabel("$\zeta$ - f")
    plt.legend()
    plt.show()

main()

