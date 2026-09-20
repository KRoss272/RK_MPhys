import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from utils import *
import itertools as it

plt.style.use('seaborn-v0_8-ticks')
plt.rcParams['text.usetex'] = True
plt.rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})

def ELplot():

    quickT_min = np.round(np.load("/home/ross/Documents/MPhys/Scripts/data/quickT_min.npy"), 4)
    quickT_bootstrap =  np.round(np.load("/home/ross/Documents/MPhys/Scripts/data/quickT_bootstrap.npy"), 4)
    quickT_2dmin = np.round(np.load("/home/ross/Documents/MPhys/Scripts/data/quickT_2dmin.npy"), 4)
    quickT_2dbootstrap =  np.round(np.load("/home/ross/Documents/MPhys/Scripts/data/quickT_2dbootstrap.npy"), 4)
    slowT_min = np.round(np.load("/home/ross/Documents/MPhys/Scripts/data/slowT_min.npy"), 4)
    slowT_bootstrap =  np.round(np.load("/home/ross/Documents/MPhys/Scripts/data/slowT_bootstrap.npy"), 4)
    slowT_single =  np.round(np.load("/home/ross/Documents/MPhys/Scripts/data/slowT_single.npy"), 4)
    quickT_single =  np.round(np.load("/home/ross/Documents/MPhys/Scripts/data/quickT_single.npy"), 6)
    quickT_single2d =  np.round(np.load("/home/ross/Documents/MPhys/Scripts/data/quickT_single2d.npy"), 6)
    




    species = ("$1^{s t}$ Order", "$2^{n d}$ Order", "Root Finding")
    colors = ("#2b7b7a", "#f3464c")
    penguin_means = {
        'Single Energy' : (quickT_single, quickT_single2d, slowT_single),
        'Single Minimisation': (quickT_min, quickT_2dmin, slowT_min), 
        'Bootstrap': (quickT_bootstrap, quickT_2dbootstrap, slowT_bootstrap)
    }

    print(penguin_means.items)

    x = np.arange(len(species))  # the label locations
    width = 0.25 # the width of the bars
    multiplier = 0

    fig, ax = plt.subplots(layout='constrained')

    for attribute, measurement in penguin_means.items():
        offset = width * multiplier
        if attribute == 'Single Energy':
            rects = ax.bar(x + offset, measurement, width, label=attribute, color = "#48d9d7")
        elif attribute == 'Single Minimisation':
            rects = ax.bar(x + offset, measurement, width, label=attribute, color = "#EA8521")
        else:
            rects = ax.bar(x + offset, measurement, width, label=attribute, color = "#f44a50")
        ax.bar_label(rects, padding=3)
        multiplier += 1

    # Add some text for labels, title and custom x-axis tick labels, etc.
    ax.set_ylabel('Time (s)')
    ax.set_yscale("log", base = 10)
    #]ax.set_ylim(0, 18000)
    ax.set_xticks(x + width, species)
    ax.legend(loc='upper left', ncols=2, fontsize = 'large')
    plt.savefig("/home/ross/Documents/MPhys/Plots/time_histogram.svg", format = "svg", dpi = 2000)
    plt.show()

    #    plt.bar(1, quickT_min)
    #    plt.bar(3, quickT_bootstrap)
    #    plt.bar(5, slowT_min)
    #    plt.bar(7, slowT_bootstrap)
    #    plt.yscale("log", base = 10)
    #    plt.show()

ELplot()