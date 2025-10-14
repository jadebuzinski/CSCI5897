# -*- coding: utf-8 -*-
"""
Created on Mon Oct 13 10:12:50 2025

@author: tbj12
"""

import numpy as np
import matplotlib.pyplot as plt

def SIS(s0,i0,beta,gamma,t_max,stepsize):
    T = np.arange(0,t_max+stepsize,stepsize)
    s = np.zeros(len(T))
    i = np.zeros(len(T))
    N = s0+i0 ## index N b/c it's now a fn of t
    for idx,t in enumerate(T):
        if idx==0:
            s[idx] = s0
            i[idx] = i0
        else:
            ds_dt = -beta*s[idx-1]*i[idx-1]+gamma*i[idx-1]
            di_dt = beta*s[idx-1]*i[idx-1]-gamma*i[idx-1]
            
            s[idx] = s[idx-1] + ds_dt * stepsize
            i[idx] = i[idx-1] + di_dt * stepsize
            
    return s, i, N, T

def SIS_analytic(i0,beta,gamma,t_max,stepsize):
    T = np.arange(0,t_max+stepsize,stepsize)
    R0 = beta/gamma
    recip = 1/R0
    i = np.zeros(len(T))
    for idx,t in enumerate(T):
        i[idx] = (1-recip)/((1+(1-recip-i0)/i0*np.e**(-t*(beta-gamma))))
    return i

s1,i1,N1,T1 = SIS(0.99,0.01,3,2,25,2)
s2,i2,N2,T2 = SIS(0.99,0.01,3,2,25,1)
s3,i3,N3,T3 = SIS(0.99,0.01,3,2,25,1/2)
analytic = SIS_analytic(0.01,3,2,25,1/2)

plt.plot(T1,i1,'r-',label='Forward Euler')
plt.plot(T3,analytic,'k--',label='Analytical Soln')
plt.title(r'$\Delta t = 2$')
plt.legend()
plt.ylim(0,0.5)
plt.savefig('euler_err1.png',dpi=300)

plt.figure()
plt.plot(T2,i2,'r-',label='Forward Euler')
plt.plot(T3,analytic,'k--',label='Analytical Soln')
plt.title(r'$\Delta t = 1$')
plt.legend()
plt.ylim(0,0.5)
plt.savefig('euler_err2.png',dpi=300)

plt.figure()
plt.plot(T3,i3,'r-',label='Forward Euler')
plt.plot(T3,analytic,'k--',label='Analytical Soln')
plt.title(r'$\Delta t = 0.5$')
plt.legend()
plt.ylim(0,0.5)
plt.savefig('euler_err3.png',dpi=300)

plt.figure()
dts = [2,1,1/2,1/4,1/8,1/16,1/32]

def err_comp(s0,i0,beta,gamma,t_max,dts):
    err = np.zeros(len(dts))
    for idx, dt in enumerate(dts):
        #euler= SIS(0.99,0.01,3,2,25,dt)[1]
        #analytic = SIS_analytic(0.01,3,2,25,dt)
        err[idx] = np.max(np.abs(SIS(s0,i0,beta,gamma,t_max,dt)[1]-SIS_analytic(i0,beta,gamma,t_max,dt)))
    return err

err = err_comp(0.99,0.01,3,2,25,dts)
plt.plot(dts,err,'-o')
plt.title('Euler Error')
plt.ylabel(r'$E(\Delta t)$')
plt.xlabel(r'$\Delta t$')
plt.savefig('euler_err4.png',dpi=300)

pemic = np.mat([[3.1,42.9],[4.76,25]])
uenza = np.mat([[3.0,42.25],[5.07,25.1]])