import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve


### problem 1
def SIR_growth(S0,I0,R0,beta,gamma,mu_birth,mu_death,t_max,stepsize):
    T = np.arange(0,t_max+stepsize,stepsize)
    S = np.zeros(len(T))
    I = np.zeros(len(T))
    R = np.zeros(len(T))
    N = np.zeros(len(T)) ## index N b/c it's now a fn of t
    for idx,t in enumerate(T):
        if idx==0:
            S[idx] = S0
            I[idx] = I0
            R[idx] = R0
            N[idx] = S0+I0+R0
        else:
            dS_dt = (-beta * S[idx-1] * I[idx-1] / N[idx-1])+mu_birth*N[idx-1]-mu_death*S[idx-1]
            dI_dt = (beta * S[idx-1] * I[idx-1] / N[idx-1]) - (gamma * I[idx-1])-mu_death*I[idx-1]
            dR_dt = (gamma * I[idx-1])-mu_death*R[idx-1]
            
            S[idx] = S[idx-1] + dS_dt * stepsize
            I[idx] = I[idx-1] + dI_dt * stepsize
            R[idx] = R[idx-1] + dR_dt * stepsize
            N[idx] = S[idx-1]+I[idx-1]+R[idx-1]
            
    return S, I, R, N, T

S, I, R, N, T = SIR_growth(999,1,0,1,0.5,0.01,0.005,100,0.1)
plt.plot(T,S,'r',label='Susceptibles')
plt.plot(T,I,'b',label='Infecteds')
plt.plot(T,R,'c',label='Recovereds')
plt.plot(T,N,'m',label='N (total population)')
plt.xlabel('Time')
plt.ylabel('# people')
plt.title('SIR With Population Growth - Buzinski')
plt.legend()
plt.savefig('hw1_p1.png',dpi=300)


#### problem 3 ###
plt.figure()
R0 = np.arange(0.9,1.3,0.1)

def f(x):
    return x

def g(x):
    return 1-np.e**(-r0*x)

def h(x): ##auxilary fn for fsolve
    return f(x)-g(x)

r_inf = np.arange(-2,2,0.1)

for idx, r0 in enumerate(R0):
    plt.plot(r_inf,f(r_inf),'k',label='f')  
    plt.plot(r_inf,g(r_inf),'r',label='g')
    intersection = fsolve(h,[-1,1])
    if idx == 0: ## choosing the nontrivial intersection pt
        intersection = intersection[0]
    else: intersection = intersection[1]
    ## add blue dot at intersection w/ a label
    plt.scatter(intersection,intersection)
    plt.annotate(f'({intersection:e},{intersection:e})',(intersection,intersection),xytext=(intersection,intersection-0.5))
    plt.xlabel(r'$r_\infty$')
    plt.legend()
    plt.title(fr'Solution to $r_\infty = 1-e^{{-R_0 r_\infty}}, R_0 = {r0}$')
    plt.savefig(f'hw1_p3_{idx}.png',dpi=300)
    plt.figure()
    

def SIR_standard(S0,I0,R0,beta,gamma,t_max,stepsize):
    T = np.arange(0,t_max+stepsize,stepsize)
    S = np.zeros(len(T))
    I = np.zeros(len(T))
    R = np.zeros(len(T))
    for idx,t in enumerate(T):
        if idx==0:
            S[idx] = S0
            I[idx] = I0
            R[idx] = R0
            N = S0+I0+R0
        else:
            dS_dt = (-beta * S[idx-1] * I[idx-1] / N)
            dI_dt = (beta * S[idx-1] * I[idx-1] / N) - (gamma * I[idx-1])
            dR_dt = (gamma * I[idx-1])
            
            S[idx] = S[idx-1] + dS_dt * stepsize
            I[idx] = I[idx-1] + dI_dt * stepsize
            R[idx] = R[idx-1] + dR_dt * stepsize
            
    return S, I, R, T

r0 = 2
plt.plot(r_inf,f(r_inf),'k',label='f')  
plt.plot(r_inf,g(r_inf),'r',label='g')
intersection = fsolve(h,[-1,1])
plt.scatter(intersection[1],intersection[1])
plt.annotate(f'({intersection[1]:.5f},{intersection[1]:.5f})',(intersection[0],intersection[0]))
plt.xlabel(r'$r_\infty$')
plt.legend()
plt.figure()
(S,I,R,T) = SIR_standard(999,1,0,1,0.5,100,0.1)
plt.plot(T,S,'r',label='Susceptibles')
plt.plot(T,I,'b',label='Infecteds')
plt.plot(T,R,'c',label='Recovereds')
## convert r_\infty to R_\infty by multiplying by N
plt.axhline(intersection[1]*1000,color='g',ls='--',label=r'$R_{\infty}$')
plt.title(r'Standard SIR with $r_{\infty}$ prediction')
plt.xlabel('Time')
plt.ylabel('# people')
plt.legend()
plt.savefig('hw_1_hw')
plt.figure()


### problem 4
N = 10**6
eps = 1/N

# no blowup
beta1 = 0.7
gamma1 = 0.9 
speak_thresh1 = gamma1/beta1
S1,I1,R1,T1 = SIR_standard(N-(1/N),1/N,0,beta1,gamma1,30,0.1)

# blowup
beta2 = 1.5
gamma2 = 0.5
speak_thresh2 = gamma2/beta2
S2,I2,R2,T2 = SIR_standard(N-(1/N),1/N,0,beta2,gamma2,30,0.1)

# blowup
beta3 = 1.5
gamma3 = 0.3
speak_thresh3 = gamma3/beta3
S3,I3,R3,T3 = SIR_standard(N-(1/N),1/N,0,beta3,gamma3,30,0.1)

# blowup
beta4 = 1.5
gamma4 = 0.1
speak_thresh4 = gamma4/beta4
S4,I4,R4,T4 = SIR_standard(N-(1/N),1/N,0,beta4,gamma4,30,0.1)

plt.plot(T1,I1,'g',label=fr'$1/R_0 = ${speak_thresh1:.4f}')
plt.plot(T1,I2,'r',label=fr'$1/R_0 = ${speak_thresh2:.4f}')
plt.plot(T1,I3,'b',label=fr'$1/R_0 = ${speak_thresh3:.4f}')
plt.plot(T4,I4,'c',label=fr'$1/R_0 = ${speak_thresh4:.4f}')
plt.title(r'Infected Population, $s_{peak}$ = 0.9999')
plt.ylabel('# people')
plt.xlabel('Time')
plt.legend()
plt.savefig('hw1_p4.png',dpi=300)
