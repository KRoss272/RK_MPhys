import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits import mplot3d

def main(a0 = 0.3):
    E_val = np.linspace(-20, 20, 1000)
    r = np.linspace(0, 1.0, len(E_val))

    def func(x, y):
        return x**2 + y**2
    
    def E2P(E):
        return 0.25*E**2 - 1

    def get_amplitude(E_val, p_sq, a0 ,r):
        amp_num = np.square(16*np.pi*E_val)
        #I will just square this myself 
        amp_denom = (a0**-2) + (p_sq) + (0.25 * r**2 * p_sq**2) - (r*p_sq)/a0
        return amp_num/amp_denom

    ee,rr = np.meshgrid(E_val, r)
    amplitude = get_amplitude(ee, E2P(ee), a0 ,rr)

    plt.pcolor(E_val, r, amplitude)
    plt.vlines(770/139.57, ymin = 0, ymax = r.max(), lw = 6.0, alpha = 0.5)
    plt.colorbar()
    plt.show()
 
main()