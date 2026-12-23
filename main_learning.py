from pathlib import Path

import pyomo.environ as pyo
from pyomo.opt import TerminationCondition
import numpy as np

from LMPC_CS_Braking import LMPC_CS_Braking
from LMPC_CS_Running import LMPC_CS_Running
from cftoc_cruise import cftoc_cruise

from car_simulator import CAR_SIMULATOR
from obstacle import Obstacle

import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import MaxNLocator
from scipy.spatial import ConvexHull

from Common_Params import Common_Params
from Running_Params import Running_Params
from Braking_Params import Braking_Params
from Braking_Simulation_Params import Braking_Simulation_Params
from Running_Simulation_Params import Running_Simulation_Params

# ==========================================
# 1. PARAMETRI E SETUP
# ==========================================

#Parameters common to all modes (CRUISE, BRAKE, RUSH)
Ts = 0.1       # Tempo di campionamento
v_min= -10     # Velocità minima (m/s)
v_max = 35     # m/s
a_min = -12.0  # Accelerazione minima (frenata massima)
a_max = 12.0   # Accelerazione massima (corsa massima)
v_ref = 10.0   # Velocità di riferimento (m/s)
T_obstacle = 50    # Tempo di simulazione (s)

#d è la distanza dalla coda della macchina dal termine dell'ostacolo
A = np.array([
    [1, Ts, 0],  # d_{k+1} = d_k + Ts*v_k
    [0,  1, 0],  # v_{k+1} = v_k + ...
    [0,  0, 0]   # x3_{k+1} = 0 + ...
])

B = np.array([
    [0],
    [Ts],  # v_{k+1} = ... + Ts*u_k
    [1]    # x3_{k+1} = ... + 1*u_k
])


Common_params = Common_Params(Ts, v_min, v_max, a_min, a_max, A, B, v_ref, T_obstacle)

# ---- Parametri specifici per il modo BRAKE ----
N_LMPC_brake = 10   # LMPC prediction horizon length for braking
Q_d_LMPC_brake = 10.0   # Weight on distance state
Q_v_LMPC_brake = 10.0   # Weight on velocity state, set to zero if you don't want to weight it
R_delta_LMPC_brake = 100.0 # Weight on control input change for LMPC braking

N_seed_brake = 10 # Prediction horizon length for the seed trajectory
Q_d_seed_brake = 10.0 # Weight on distance state for the seed trajectory
Q_v_seed_brake = 10.0 # Weight on velocity state for the seed trajectory
R_delta_seed_brake = 0.1 # Weight on control input change for the seed trajectory

braking_params_seed = Braking_Params(N=N_seed_brake, Q_d=Q_d_seed_brake, Q_v=Q_v_seed_brake, R_delta=R_delta_seed_brake)
braking_params_LMPC = Braking_Params(N=N_LMPC_brake, Q_d=Q_d_LMPC_brake, Q_v=Q_v_LMPC_brake, R_delta=R_delta_LMPC_brake)

# Cambiamento di stato per il modello del BRAKE LEARNING
x_front_0 = 25.0 # Posizione iniziale del posteriore della macchina (asse x)
o_back_0 = 61.0 # Posizione iniziale della parte iniziale dell'ostacolo (asse x)
v0 = 10.0 # Velocità iniziale della macchina 
u0 = 0.0 # Accelerazione iniziale della macchina
x0_brake = np.array([x_front_0 - o_back_0, v0, u0]) # Stato iniziale completo (posizione, velocità, accelerazione)

# ---- Parametri specifici per il modo RUSH ----
N_LMPC_run = 10   # LMPC prediction horizon length for running
Q_d_LMPC_run = 10.0   # Weight on distance state
Q_v_LMPC_run = 10.0   # Weight on velocity state, set to zero if you don't want to weight it
R_delta_LMPC_run = 100.0 # Weight on control input change for LMPC running

N_seed_run = 10 # Prediction horizon length for the seed trajectory
Q_d_seed_run = 100.0 # Weight on distance state for the seed trajectory
Q_v_seed_run = 10.0 # Weight on velocity state for the seed trajectory
R_delta_seed_run = 0.1 # Weight on control input change for the seed trajectory

running_params_seed = Running_Params(N=N_seed_run, Q_d=Q_d_seed_run, Q_v=Q_v_seed_run, R_delta=R_delta_seed_run)
running_params_LMPC = Running_Params(N=N_LMPC_run, Q_d=Q_d_LMPC_run, Q_v=Q_v_LMPC_run, R_delta=R_delta_LMPC_run)

# Cambiamento di stato per il modello del RUSH LEARNING 
x_back_0 = 20.0 # Posizione iniziale del posteriore della macchina (asse x)
o_front_0 = 63.0 # Posizione iniziale della parte iniziale dell'ostacolo (asse x)
v0 = 10.0 # Velocità iniziale della macchina
u0 = 0.0 # Accelerazione iniziale della macchina
x0_rush = np.array([x_back_0 - o_front_0, v0, u0]) # Stato iniziale completo (posizione, velocità, accelerazione)


#Car initialization

l_car = 5.0 # Lunghezza della macchina
w_car = 2.0 # Larghezza della macchina
car = CAR_SIMULATOR(A, B, Ts, l_car, w_car)


# -------------- LEARNING BRAKING ---------------
braking_simulations_params = Braking_Simulation_Params(common_params=Common_params, 
                                            braking_params_seed=braking_params_seed, 
                                            braking_params_LMPC=braking_params_LMPC)
# 3.2 Initialize LMPC with the seed trajectory
lmpc_break = LMPC_CS_Braking(braking_simulations_params, car, verbose=False)

#Initialize the LMPC with the seed trajectory
mpc_brake_seed_trajectory = lmpc_break.generate_seed_trajectory(x0_brake)
storico_traiettorie_x_brake = [np.array(mpc_brake_seed_trajectory)] # Per fare il plot finale

totalIterations = 8   # number of learning iterations to run
print("Starting LMPC Learning for Braking")

for iter in range(0, totalIterations):

    # ---- Reset: start every iteration from the same initial state ----
    xcl  = [x0_brake]   # closed-loop state log for this iteration
    ucl  = []     # closed-loop input log for this iteration
    time = 0

    # ---- Time loop: run until convergence to d_max ----
    max_steps = T_obstacle
    # np.linalg.norm(zt) > 1e-2
    while time < max_steps:
        xt = xcl[time]                                      # (a) read current state
        lmpc_break.solve_pyomo(xt, verbose=False)                 # (b) solve LMPC QP
        ut = lmpc_break.uPred[:, 0][0] # (c) apply only first input (receding horizon)
        ucl.append(ut)
        xcl.append(car.sim(xcl[time], [ut])) # (d) simulate plant one step
        time += 1

    # ---- Update: add completed trajectory to Safe Set and Vfun ----
    lmpc_break.addTrajectory(xcl, ucl)
    storico_traiettorie_x_brake.append(np.array(xcl))
    print(f"Completed iteration: {iter+1}.  Iteration cost: {lmpc_break.it_cost[-1]:.4f}")

lmpc_break.save_state('lmpc_brake_data.npz')


#============================================================
# VISUALIZZAZIONE DEL LEARNING E SAFE SET brake
#============================================================

# ── 1. Grafico Traiettorie (Spazio delle Fasi distanza-velocità) ──
plt.figure()
# Traiettoria Seed
plt.plot(storico_traiettorie_x_brake[0][:, 0], storico_traiettorie_x_brake[0][:, 1], '-og', label='Seed (cftoc_break)')

# Traiettorie Intermedie
for i in range(1, len(storico_traiettorie_x_brake) - 1):
    lbl = 'Intermediate iterations' if i == 1 else ""
    plt.plot(storico_traiettorie_x_brake[i][:, 0], storico_traiettorie_x_brake[i][:, 1], '--', color='gray', alpha=0.5, label=lbl)

# Traiettoria Finale
plt.plot(storico_traiettorie_x_brake[-1][:, 0], storico_traiettorie_x_brake[-1][:, 1], '-sk', linewidth=2, label='Last LMPC iteration')

plt.plot(0, 0, 'xr', markersize=10, label='Desired Equilibrium')
plt.xlabel('Relative Distance [m]')
plt.ylabel('Velocity [m/s]')
title1 = 'Trajectory Evolution (Braking)'
plt.title(title1)
plt.legend()
plt.grid(True)
plt.tight_layout()
Path("img").mkdir(exist_ok=True)
plt.savefig(f'img/{title1}.pdf')
plt.close()

# ── 2. Grafico Safe Set ──
plt.figure()
# Utilizzo del nuovo registro per le colormap
colors = mpl.colormaps['tab10'](np.linspace(0, 1, len(storico_traiettorie_x_brake)))
punti_accumulati = []
hulls_to_plot = []

for i, traj in enumerate(storico_traiettorie_x_brake):
    # Prendiamo solo i primi due stati (distanza e velocità)
    punti_accumulati.extend(traj[:, 0:2]) 
    pts = np.array(punti_accumulati)
    pts = np.vstack((pts, [0, 0])) # L'origine è l'equilibrio del break
    pts = np.unique(pts, axis=0)
    
    if len(pts) >= 3:
        try:
            hull = ConvexHull(pts)
            hulls_to_plot.append((i, pts, hull))
        except Exception:
            pass

# Disegniamo a ritroso aggiungendo i più piccoli sopra ai più grandi
for i, pts, hull in reversed(hulls_to_plot):
    lbl = f'Iter {i}' if i > 0 else 'Seed'
    plt.fill(pts[hull.vertices, 0], pts[hull.vertices, 1], 
                color=colors[i], alpha=0.7, edgecolor='black', linewidth=1.5, label=lbl)

plt.plot(0, 0, 'xr', markersize=10, label='Desired Equilibrium')
plt.xlabel('Relative Distance [m]')
plt.ylabel('Velocity [m/s]')
title2 = 'Safe Set Convex Hull Expansion (Braking)'
plt.title(title2)
plt.legend(loc='lower left', fontsize='small')
plt.grid(True)
plt.tight_layout()
plt.savefig(f'img/{title2}.pdf')
plt.close()

# ── 3. Grafico Costo vs Iterazioni ──
plt.figure()
if len(lmpc_break.it_cost) > 1:
    iter_assi = np.arange(1, len(lmpc_break.it_cost))
    # Consideriamo solo i costi a partire dall'indice 1
    plt.plot(iter_assi, lmpc_break.it_cost[1:], '-ob', linewidth=2)

plt.xlabel('LMPC Iteration')
plt.ylabel('Total Maneuver Cost')
title3 = 'LMPC Cost Convergence (Braking)'
plt.title(title3)
# Forza l'asse X a mostrare solo numeri interi (1, 2, 3...)
plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
plt.grid(True)
plt.tight_layout()
plt.savefig(f'img/{title3}.pdf')
plt.close()





# -------------- LEARNING RUNNING ---------------


running_simulations_params = Running_Simulation_Params(common_params=Common_params, 
                                                       running_params_seed=running_params_seed, 
                                                       running_params_LMPC=running_params_LMPC)

lmpc_run = LMPC_CS_Running(running_simulations_params, car, verbose=False)
mpc_run_seed_trajectory = lmpc_run.generate_seed_trajectory(x0_rush)
totalIterations = 8   # number of learning iterations to run

print("Starting LMPC")
storico_traiettorie_x_run = [np.array(mpc_run_seed_trajectory)] # Per fare il plot finale

for it in range(0, totalIterations):

    # ---- Reset: start every iteration from the same initial state ----
    xcl  = [x0_rush]   # closed-loop state log for this iteration
    ucl  = []     # closed-loop input log for this iteration
    time = 0

    # ---- Time loop: run until convergence to d_max ----
    max_steps = T_obstacle
    # np.linalg.norm(zt) > 1e-2
    while time < max_steps:

        print(f"Iteration {it+1}, Step {time+1}/{max_steps}: Current state: d={xcl[time][0]:.2f}, v={xcl[time][1]:.2f}, a={xcl[time][2]:.2f}")
        passi_rimanenti = T_obstacle - time - 1
        xt = xcl[time]                                      # (a) read current state
        lmpc_run.solve_pyomo(xt, passi_rimanenti, verbose=False)                 # (b) solve LMPC QP
        ut = lmpc_run.uPred[:, 0][0] # (c) apply only first input (receding horizon) 
        ucl.append(ut)
        xcl.append(car.sim(xcl[time], [ut])) # (d) simulate plant one step
        time += 1

    # ---- Update: add completed trajectory to Safe Set and Vfun ----
    lmpc_run.addTrajectory(xcl, ucl)
    storico_traiettorie_x_run.append(np.array(xcl))
    print(f"Completed iteration: {it+1}.  Iteration cost: {lmpc_run.it_cost[-1]:.4f}")
lmpc_run.save_state('lmpc_run_data.npz')

#============================================================
# VISUALIZZAZIONE DEL LEARNING E SAFE SET run
#============================================================

# ── 1. Grafico Traiettorie (Spazio delle Fasi distanza-velocità) ──
plt.figure()
# Traiettoria Seed
plt.plot(storico_traiettorie_x_run[0][:, 0], storico_traiettorie_x_run[0][:, 1], '-og', label='Seed (cftoc_run)')

# Traiettorie Intermedie
for i in range(1, len(storico_traiettorie_x_run) - 1):
    lbl = 'Intermediate iterations' if i == 1 else ""
    plt.plot(storico_traiettorie_x_run[i][:, 0], storico_traiettorie_x_run[i][:, 1], '--', color='gray', alpha=0.5, label=lbl)

# Traiettoria Finale
plt.plot(storico_traiettorie_x_run[-1][:, 0], storico_traiettorie_x_run[-1][:, 1], '-sk', linewidth=2, label='Last LMPC iteration')

plt.plot(0, v_ref, 'xr', markersize=10, label='Desired Equilibrium')
plt.xlabel('Relative Distance [m]')
plt.ylabel('Velocity [m/s]')
title4 = 'Trajectory Evolution (Running)'
plt.title(title4)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f'img/{title4}.pdf')
plt.close()

# ── 2. Grafico Safe Set ──
plt.figure()
# Utilizzo del nuovo registro per le colormap
colors = mpl.colormaps['tab10'](np.linspace(0, 1, len(storico_traiettorie_x_run)))
punti_accumulati = []
hulls_to_plot = []

for i, traj in enumerate(storico_traiettorie_x_run):
    # Prendiamo solo i primi due stati (distanza e velocità) per il plot nel piano 2D
    punti_accumulati.extend(traj[:, 0:2]) 
    pts = np.array(punti_accumulati)
    pts = np.vstack((pts, [0, v_ref])) # L'equilibrio del run è d=0, v=v_ref
    pts = np.unique(pts, axis=0)
    
    if len(pts) >= 3:
        try:
            hull = ConvexHull(pts)
            hulls_to_plot.append((i, pts, hull))
        except Exception:
            pass

# Disegniamo per primo l'ultimo Safe Set (il più grande) e proseguiamo a ritroso
for i, pts, hull in reversed(hulls_to_plot):
    lbl = f'Iter {i}' if i > 0 else 'Seed' 
    plt.fill(pts[hull.vertices, 0], pts[hull.vertices, 1], 
                color=colors[i], alpha=0.7, edgecolor='black', linewidth=1.5, label=lbl)

plt.plot(0, v_ref, 'xr', markersize=10, label='Desired Equilibrium')
plt.xlabel('Relative Distance [m]')
plt.ylabel('Velocity [m/s]')
title5 = 'Safe Set Convex Hull Expansion (Running)'
plt.title(title5)
plt.legend(loc='lower left', fontsize='small')
plt.grid(True)
plt.tight_layout()
plt.savefig(f'img/{title5}.pdf')
plt.close()

# ── 3. Grafico Costo vs Iterazioni ──
plt.figure()
if len(lmpc_run.it_cost) > 1:
    # Partiamo da 1 per saltare il costo della prima traiettoria (Seed)
    iter_assi = np.arange(1, len(lmpc_run.it_cost))
    # Consideriamo solo i costi a partire dall'indice 1
    plt.plot(iter_assi, lmpc_run.it_cost[1:], '-ob', linewidth=2)

plt.xlabel('LMPC Iteration')
plt.ylabel('Total Maneuver Cost')
title6 = 'LMPC Cost Convergence (Running)'
plt.title(title6)
# Forza l'asse X a mostrare solo numeri interi
plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
plt.grid(True)
plt.tight_layout()
plt.savefig(f'img/{title6}.pdf')
plt.close()