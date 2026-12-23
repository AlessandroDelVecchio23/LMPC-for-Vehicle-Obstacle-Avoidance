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
T_sim = 120    # Tempo di simulazione (s)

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


Common_params = Common_Params(Ts, v_min, v_max, a_min, a_max, A, B, v_ref, T_sim)

# ---- Parametri specifici per il modo CRUISE ----
N_cruise = 10 
Q_cruise = 10.0 # penalizza la deviazione dalla velocità di riferimento
R_cruise = 0.0
P_cruise = 10.0 # penalizza la deviazione finale dalla velocità di riferimento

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


Braking=True
Running=True

#Car initialization

l_car = 5.0 # Lunghezza della macchina
w_car = 2.0 # Larghezza della macchina
car = CAR_SIMULATOR(A, B, Ts, l_car, w_car)

braking_simulations_params = Braking_Simulation_Params(common_params=Common_params, 
                                            braking_params_seed=braking_params_seed, 
                                            braking_params_LMPC=braking_params_LMPC)

running_simulations_params = Running_Simulation_Params(common_params=Common_params, 
                                                       running_params_seed=running_params_seed, 
                                                       running_params_LMPC=running_params_LMPC)

# -------------- SIMULAZIONE ---------------

x0 = np.array([0.0, 12.0, 0.0]) # Stato iniziale completo (posizione, velocità, accelerazione)

d_hist, v_hist, a_hist = [x0[0]], [x0[1]], [x0[2]] # Per raccogliere i dati per poi plottarli
x_curr = np.copy(x0) #memorizza lo stato corrente della macchina

pedone1 = Obstacle("pedone1", x_init=60.0, y_init=-8.0, y_final=10.0, vy=2.5, t_born=2.0) # Pedone che attraversa la strada a 2.0 m/s
#pedone1 = Obstacle("pedone1", x_init=90.0, y_init=-8.0, y_final=10.0, vy=1.5, t_born=5.0) # Pedone che attraversa la strada a 1.5 m/s
#pedone1 = Obstacle("pedone1", x_init=20.0, y_init=-8.0, y_final=10.0, vy=1.5, t_born=10.0) # Pedone che a
    
pedone1.get_predicted_trajectory(Ts) # Calcola la traiettoria prevista del pedone
all_obstacles = [pedone1]

vy_tag = f"vy{pedone1.vy}"

CRUISE_MODE = 0
EVASION_BRAKE_MODE = 1
EVASION_RUSH_MODE = 2

current_mode = CRUISE_MODE
mode_hist = [current_mode] # Per raccogliere i dati dei modi per poi plottarli

car_brake = LMPC_CS_Braking(braking_simulations_params, car, verbose=False)
car_brake.load_state('lmpc_brake_data.npz')

car_run = LMPC_CS_Running(running_simulations_params, car, verbose=False)
car_run.load_state('lmpc_run_data.npz')

k_detect = None
for k in range(T_sim):

    print(f" ------- Step {k},  Mode: {current_mode}")
    # PERCEPTION
    detected_obs = car.detect_nearest_obstacle(x_curr, all_obstacles,k*Ts)

    if detected_obs is not None and k_detect is None:
        k_detect = k

    if current_mode == CRUISE_MODE:
        if detected_obs is not None:
            x_obs_enter, x_obs_exit, t_enter, t_end_obs = car.get_info_from_obstacle(detected_obs)
            print("x_back_0:", x_curr[0] - car.length/2.0, "o_front_0:", x_obs_exit, "x_front_0:", x_curr[0] + car.length/2.0, "o_back_0:", x_obs_enter) 
            if t_end_obs is not None and k*Ts < t_end_obs:
                # chosen_strat = car.strat_selector(x_curr, t_enter, t_end_obs, x_obs_enter, x_obs_exit, mu, g)
                t_curr = k * Ts
                T_obstacle_appreso = len(car_run.next_terminal_controllable_set)
                chosen_strat = car.strat_selector(
                    x_curr=x_curr, 
                    t_curr=t_curr, 
                    t_enter=t_enter, 
                    x_obs_enter=x_obs_enter, 
                    x_obs_exit=x_obs_exit, 
                    dict_insiemi=car_run.next_terminal_controllable_set,
                    T_obstacle=T_obstacle_appreso
                )
                '''
                if chosen_strat == "BOTH":
                    # Solve entrambi per confrontare il costo di jerk predetto
                    z_brake = np.array([x_curr[0] + car.length/2.0 - x_obs_enter, x_curr[1], x_curr[2]])
                    car_brake.solve_pyomo(z_brake)

                    r_comp = max(0, int(round((t_enter - t_curr) / Ts)))
                    idx_comp = max(0, r_comp - 1)
                    idx_comp = min(idx_comp, len(car_run.next_terminal_controllable_set) - 1)
                    z_rush = np.array([x_curr[0] - car.length/2.0 - x_obs_exit, x_curr[1], x_curr[2]])
                    car_run.solve_pyomo(z_rush, car_run.next_terminal_controllable_set[idx_comp])

                    jerk_brake = car_brake.get_jerk_cost_estimate()
                    jerk_rush  = car_run.get_jerk_cost_estimate()
                    print(f"   [Jerk Comparison] BRAKE: {jerk_brake:.4f} | RUSH: {jerk_rush:.4f}")

                    if jerk_rush <= jerk_brake:
                        current_mode = EVASION_RUSH_MODE
                    else:
                        current_mode = EVASION_BRAKE_MODE
                '''
                if chosen_strat == "BRAKE":
                    current_mode = EVASION_BRAKE_MODE
                elif chosen_strat == "RUSH":
                    current_mode = EVASION_RUSH_MODE
                
    elif current_mode == EVASION_BRAKE_MODE:
        if t_end_obs is not None and k * Ts >= t_end_obs:
            current_mode = CRUISE_MODE
            active_obstacle = None
            t_end_obs = None

    elif current_mode == EVASION_RUSH_MODE:
        if t_end_obs is not None and ((x_curr[0] - car.length/2.0 > x_obs_exit) or (k * Ts >= t_end_obs)):
            print("CRUISE")
            current_mode = CRUISE_MODE
            active_obstacle = None
            t_end_obs = None
    
    if current_mode == CRUISE_MODE:
        cftoc_car = cftoc_cruise(A, B, N_cruise, Ts, Q_cruise, R_cruise, P_cruise, v_max, v_ref, a_max)
        cftoc_car.solve_pyomo(x_curr)
        if cftoc_car.uPred is None:
            print(f"Step {k}: Infeasible!")
            break
    
    if current_mode == EVASION_BRAKE_MODE:
        z_curr = np.array([x_curr[0] + car.length/2.0 - x_obs_enter, x_curr[1], x_curr[2]]) # Stato "relativo" alla posizione del bordo anteriore della macchina
        car_brake.solve_pyomo(z_curr)
        if car_brake.uPred is None:
            print(f"Step {k}: Infeasible!")
            break

    if current_mode == EVASION_RUSH_MODE:
        z_curr = np.array([x_curr[0] - car.length/2.0 - x_obs_exit, x_curr[1], x_curr[2]]) # Stato "relativo" alla posizione del bordo anteriore della macchina
        #passi_rimanenti = max(0, int((t_enter - k*Ts) / Ts))
        r = max(0, int(round((t_enter - k*Ts) / Ts)))
        idx_next = max(0, r - 1)
        idx_next = min(idx_next, len(car_run.next_terminal_controllable_set) - 1)
        print(f"Step {k}: idx_next = {idx_next}")
        car_run.solve_pyomo(z_curr, idx_next)

        idx_now = min(r, len(car_run.next_terminal_controllable_set) - 1)
        K_now = car_run.next_terminal_controllable_set[idx_now]
        K_next = car_run.next_terminal_controllable_set[idx_next]

        def max_violation(K, d, v):
            return np.max(K[:, 0] * d + K[:, 1] * v + K[:, 2])

        print("RUSH DEBUG")
        print("k =", k, "r =", r, "idx_now =", idx_now, "idx_next =", idx_next)
        print("z_curr =", z_curr)
        print("violation z_curr in K_now =", max_violation(K_now, z_curr[0], z_curr[1]))

        print("u0 =", car_run.uPred[0, 0])
        print("max uPred =", np.max(car_run.uPred))
        print("min uPred =", np.min(car_run.uPred))
        print("zN =", car_run.xPred[:, -1])

        if car_run.xPred is not None:
            z1 = car_run.xPred[:, 1]
            zN = car_run.xPred[:, -1]
            print("z1 pred =", z1)
            print("violation z1 in K_next =", max_violation(K_next, z1[0], z1[1]))
            print("zN pred =", zN)

        if car_run.uPred is None:
            print(f"Step {k}: Infeasible!")
            break


    if current_mode == CRUISE_MODE:
        u_opt = cftoc_car.uPred[:,0]
    elif current_mode == EVASION_BRAKE_MODE:
        u_opt = car_brake.uPred[:,0]
    elif current_mode == EVASION_RUSH_MODE:
        u_opt = car_run.uPred[:,0]

    # Applica al simulatore usando l'input del controllore prescelto
    a_hist.append(float(u_opt[0]))
    x_curr = car.sim(x_curr, u_opt)

    d_hist.append(x_curr[0])
    v_hist.append(x_curr[1])
    mode_hist.append(current_mode)

time_x = np.arange(len(d_hist))
time_u = np.arange(len(a_hist))

print("Simulation completed successfully.")


# ------------------- ANIMATUM / PLOTS -----------------------

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

def plot_history(max_k, filename):
    plt.figure(figsize=(10, 8))

    # Plot Distanza
    plt.subplot(4, 1, 1)
    plt.plot(time_x[:max_k], d_hist[:max_k], 'b-o', label='Car Position')
    plt.ylabel('Position [m]')
    plt.legend(loc='upper left', fontsize='small')
    plt.grid(True)

    # Plot Velocità
    plt.subplot(4, 1, 2)
    plt.plot(time_x[:max_k], v_hist[:max_k], 'g-o')
    plt.ylabel('Velocity [m/s]')
    plt.grid(True)

    # Plot Accelerazione
    plt.subplot(4, 1, 3)
    plt.step(time_u[:max_k], a_hist[:max_k], 'r', where='post')
    plt.ylabel('Accel. [m/s^2]')
    plt.xlabel('Time [s]')
    plt.grid(True)

    # Plot Modo
    plt.subplot(4, 1, 4)
    plt.step(time_x[:max_k], mode_hist[:max_k], 'k', where='post')
    plt.ylabel('MODE')
    plt.xlabel('Time [s]')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

# Plot history (full simulation)
Path("img").mkdir(exist_ok=True)
plot_history(len(time_x), f'img/Simulation_Plots_Full_{vy_tag}.pdf')

# Trajectory data
x_center = np.asarray(d_hist)
y_center = np.zeros_like(x_center)

fig, ax = plt.subplots(figsize=(10, 4))
ax.set_aspect('equal', adjustable='box')
ax.grid(True, alpha=0.3)

x_margin = 0.5 * car.length + 1.0
x_min = float(np.min(x_center) - x_margin)
x_max = float(np.max(x_center) + x_margin)

# Calcoliamo y_margin in proporzione alla lunghezza della x per riempire la figura (proporzioni 10:4)
y_margin = max(0.2 * (x_max - x_min), 1.5 * car.width)

ax.set_xlim(x_min, x_max)
ax.set_ylim(-y_margin, y_margin)
ax.set_xlabel('x [m]')
ax.set_ylabel('y [m]')
ax.set_title('Animation of car motion along the x-axis')

# Road centerline
ax.plot([x_min, x_max], [0, 0], '--', color='0.4', linewidth=1.5, label='Path line')

# Fixed coordinate reference in a corner
'''
ax_ref = inset_axes(ax, width='16%', height='28%', loc='upper right', borderpad=1.0)
ax_ref.set_xlim(-0.2, 1.0)
ax_ref.set_ylim(-0.2, 1.0)
ax_ref.axis('off')
ax_ref.arrow(0.15, 0.15, 0.65, 0.0, head_width=0.08, head_length=0.08, fc='black', ec='black', length_includes_head=True)
ax_ref.arrow(0.15, 0.15, 0.0, 0.65, head_width=0.08, head_length=0.08, fc='black', ec='black', length_includes_head=True)
ax_ref.text(0.86, 0.10, 'x', fontsize=10)
ax_ref.text(0.06, 0.86, 'y', fontsize=10)
ax_ref.set_title('Riferimento', fontsize=9)
'''
# Artists reused at every frame
path_line, = ax.plot([], [], color='tab:blue', linewidth=2.0, label='Car Center')
center_dot, = ax.plot([], [], 'o', color='tab:red', markersize=4)

# Zona di percezione (look-ahead)
lad = car.lad if 'car' in globals() else 32
perception_zone = Rectangle((0, 0), car.lad, 10.0, facecolor='yellow', edgecolor='none', alpha=0.45, label='Look-ahead')
ax.add_patch(perception_zone) 

car_body = Rectangle((0, 0), car.length, car.width, facecolor='green', edgecolor='black', alpha=0.85)
ax.add_patch(car_body)

# Optional heading marker on the front of the car
front_marker, = ax.plot([], [], color='black', linewidth=2.0)

# --- AGGIUNTA OSTACOLI ---
# Cerca tutti gli oggetti di tipo Obstacle definiti nello spazio globale (es. pedone1)
obstacles = [obj for name, obj in globals().items() if isinstance(obj, Obstacle)]
obs_patches = []

for obs in obstacles:
    # Creiamo un rettangolo per ogni ostacolo. Assumiamo che length sia la dimensione x, width la y
    rect = Rectangle((0, 0), obs.length, obs.width, facecolor='tab:purple', edgecolor='black', alpha=0.8, visible=False)
    ax.add_patch(rect)
    obs_patches.append((obs, rect))

ax.legend(loc='lower right')

def init():
    path_line.set_data([], [])
    center_dot.set_data([], [])
    car_body.set_xy((x_center[0] - car.length / 2.0, -car.width / 2.0))
    front_marker.set_data([], [])
    
    # Inizializza zona di percezione
    perception_zone.set_xy((x_center[0] + car.length / 2.0, -5.0))
    
    ret = [path_line, center_dot, car_body, front_marker, perception_zone]
    for obs, rect in obs_patches:
        # Imposta la posizione iniziale e rende l'ostacolo visibile fin dal primo frame
        rect.set_xy((obs.x_init - obs.length / 2.0, obs.y_init - obs.width / 2.0))
        rect.set_visible(True)
        ret.append(rect)
        
    return tuple(ret)

def animate(i):
    path_line.set_data(x_center[: i + 1], y_center[: i + 1])
    center_dot.set_data([x_center[i]], [0.0])
    car_body.set_xy((x_center[i] - car.length / 2.0, -car.width / 2.0))
    front_marker.set_data([x_center[i] + car.length / 2.0 - 0.1, x_center[i] + car.length / 2.0], [0.0, 0.0])
    
    # Aggiorna zona di percezione (parte dalla punta in avanti)
    perception_zone.set_xy((x_center[i] + car.length / 2.0, -5.0))
    
    # Aggiorna il colore in base al mode
    current_mode = mode_hist[i] if i < len(mode_hist) else mode_hist[-1]
    if current_mode == 0: # CRUISE_MODE
        car_body.set_facecolor('green')
    elif current_mode == 1: # EVASION_BRAKE_MODE
        car_body.set_facecolor('red')
    elif current_mode == 2: # EVASIONE_RUSH_MODE
        car_body.set_facecolor('blue')
    
    ret = [path_line, center_dot, car_body, front_marker, perception_zone]
    t_curr = i * Ts # tempo corrente calcolato a partire dal frame dell'animazione
    
    for obs, rect in obs_patches:
        if t_curr < obs.t_born:
            # Prima che il moto inizi, l'ostacolo è fisso nella posizione iniziale ed è visibile
            rect.set_xy((obs.x_init - obs.length / 2.0, obs.y_init - obs.width / 2.0))
            rect.set_visible(True)
        else:
            # Calcola in quale step della traiettoria prevista si trova l'ostacolo
            idx = int(round((t_curr - obs.t_born) / Ts))
            
            if idx < len(obs.y):
                cy = obs.y[idx]
                cx = obs.x_init
                # (cx, cy) è il centro dell'ostacolo, lo convertiamo in (x_min, y_min) per il rettangolo
                rect.set_xy((cx - obs.length / 2.0, cy - obs.width / 2.0))
                rect.set_visible(True)
            else:
                # L'ostacolo scompare quando termina la sua traiettoria
                rect.set_visible(False)
            
        ret.append(rect)
        
    return tuple(ret)

# Static snapshot at the detection frame (or last frame if no detection)
target_frame = k_detect if k_detect is not None else len(x_center) - 1
init()
animate(target_frame)
plt.tight_layout()
plt.savefig(f'img/Second_Picture_{vy_tag}.pdf')

anim = FuncAnimation(
    fig,
    animate,
    frames=len(x_center),
    init_func=init,
    interval=int(Ts * 1000),
    blit=True
)

try:
    writer = FFMpegWriter(fps=int(1 / Ts), metadata={'title': 'Car Simulation'})
    anim.save(f'img/Simulation_Animation_{vy_tag}.mp4', writer=writer)
    print(f"Video saved as img/Simulation_Animation_{vy_tag}.mp4")
except Exception:
    writer = PillowWriter(fps=int(1 / Ts))
    anim.save(f'img/Simulation_Animation_{vy_tag}.gif', writer=writer)
    print(f"Video saved as img/Simulation_Animation_{vy_tag}.gif (ffmpeg not available)")

plt.close()