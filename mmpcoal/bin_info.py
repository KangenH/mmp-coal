import numpy as np

bin_size = 33
rho_water = 1e3
r_1 = 2e-6
m_1 = rho_water * 4 * np.pi / 3 * r_1**3
r_bin = r_1 * 2 ** (np.arange(bin_size) / 3)
m_bin = m_1 * 2 **  np.arange(bin_size)

CR_mask = lambda r_crt: 1. * np.stack([(r_bin <= r_crt), (r_bin >  r_crt)], axis=0).T
wf_mom = lambda alpha: m_bin ** (alpha - 1)