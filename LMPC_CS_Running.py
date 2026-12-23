from pyexpat import model

import pyomo.environ as pyo
from pyomo.opt import TerminationCondition
import numpy as np
import idaes

import os
import pickle
from scipy.spatial import ConvexHull


from Running_Simulation_Params import Running_Simulation_Params
from car_simulator import CAR_SIMULATOR
from calcola_insieme_controllabile import calcola_insieme_controllabile 


# ==========================================
# 3. LMPC RUSH CLASS
# ==========================================
class LMPC_CS_Running(object):
    def __init__(self, param: Running_Simulation_Params , car: CAR_SIMULATOR,  verbose=False):

        self.Ts = param.common_params.Ts
        self.A = param.common_params.A  
        self.B = param.common_params.B
        self.v_min = param.common_params.v_min
        self.v_max = param.common_params.v_max
        self.a_min = param.common_params.a_min
        self.a_max = param.common_params.a_max
        self.T_obstacle = param.common_params.T_obstacle
        self.v_ref = param.common_params.v_ref

        self.car = car
        
        self.N_LMPC = param.running_params_LMPC.N
        self.R_delta_LMPC = param.running_params_LMPC.R_delta
        self.Q_d_LMPC = param.running_params_LMPC.Q_d
        self.Q_v_LMPC = param.running_params_LMPC.Q_v

        self.N_seed = param.running_params_seed.N
        self.Q_d_seed = param.running_params_seed.Q_d
        self.Q_v_seed = param.running_params_seed.Q_v
        self.R_delta_seed = param.running_params_seed.R_delta

        self.it_cost = []       # list of total costs, one per iteration
        self.n_x = self.A.shape[1]    # state dimension
        self.n_u = self.B.shape[1]    # input dimension
        
        self.next_terminal_controllable_set = {} # Dizionario per memorizzare gli insiemi di N-controllabilità per ogni N
        self.__evaluate_terminal_controllable_set() # Calcola o carica gli insiemi di N-controllabilità
        # Scegli un limite superiore "lontano" per la distanza, 
        # in modo da creare un segmento [d_min, d_far]
        d_far = 0.0 + 1000.0  # Valore arbitrariamente grande a seconda del tuo dominio

        # Inizializziamo il Safe Set con i due estremi del segmento desiderato.
        # Assumiamo che x3 sia l'accelerazione o un altro stato che a regime deve essere 0.
        self.SS = np.array([
            [0.0, d_far],  # x1: Distanza dal minimo al "lontano"
            [self.v_ref, self.v_ref],  # x2: La velocità deve essere esattamente v_ref
            [0.0,   0.0]     # x3: Accelerazione nulla a regime
        ])

        # Gli input associati a questi stati stazionari.
        # Se u è l'accelerazione comandata, per mantenere v_ref costante u = 0.
        # Se il sistema ha attrito, u dovrà essere il valore di equilibrio (u_eq) per vincere l'attrito.
        u_eq = 0.0
        self.uSS = np.array([
            [u_eq, u_eq]
        ])

        # La V-function associata a questi punti iniziali.
        # Se l'obiettivo è stare in questo set, il costo per rimanerci è 0.
        self.Vfun = np.zeros(2)
        self.Vfun_jerk = np.zeros(2)
        self.lambPred = None
        self.verbose = False

    def addTrajectory(self, x, u):
        """Append a completed trajectory to SS and update Vfun.

        After each successful task execution:
          1. Stack the new state & input sequences onto SS / uSS.
          2. Compute cost-to-go for every visited state (backward DP).
          3. Append those values to Vfun so the next iteration can use them
             as terminal cost weights.
        """
        # Append state columns: SS grows from (n x K) to (n x K+T+1)
        self.SS  = np.hstack((self.SS,  np.array(x).T))
        self.uSS = np.hstack((self.uSS, np.array(u).T.reshape(self.n_u, -1)))

        # Compute cost-to-go for every state along the new trajectory
        cost, jerk_cost = self.__computeCost(x, u)
        # Extend Vfun: Vfun[k] will be used as a weight in the terminal cost
        self.Vfun = np.append(self.Vfun, np.array(cost))
        self.Vfun_jerk = np.append(self.Vfun_jerk, np.array(jerk_cost))

        # Record total iteration cost (cost-to-go from the initial state)
        self.it_cost.append(cost[0])
        if self.verbose:
            print("Trajectory added to the Safe Set. Current Iteration: ", len(self.it_cost))
            print("Performance stored trajectories: \n", self.it_cost)

    def __computeCost(self, x, u):
        """
        Backward DP cost evaluation.
        Ritorna anche jerk_cost: solo il termine (x3 - u)^2
        """
        cost = []
        jerk_cost = []

        for i in range(0, len(x)):
            idx = len(x) - 1 - i
            x3_val = np.array(x[idx][2]).item()
            d = x[idx][0]
            v = x[idx][1]

            step_cost = self.Q_v_LMPC*(v - self.v_ref)**2 + self.Q_d_LMPC*max(0, 0.0 - d)**2

            if i == 0:
                cost = [step_cost]
                jerk_cost = [0.0]
            else:
                u_val = np.array(u[idx]).item()
                jerk_step = (x3_val - u_val)**2
                cost.append(step_cost + self.R_delta_LMPC*jerk_step + cost[-1])
                jerk_cost.append(jerk_step + jerk_cost[-1])

        return np.flip(cost).tolist(), np.flip(jerk_cost).tolist()

    def solve_pyomo(self, x0, passi_rimanenti, verbose=False):
        """Solve the LMPC QP:
           min  sum_{t} stage_cost(x_t, u_t)  +  sum_k λ_k Vfun_k
           s.t. dynamics, box constraints,
                x_N = SS λ   (terminal state in conv(SS))
                sum λ_k = 1, λ_k >= 0
        """
        model = pyo.ConcreteModel()

        # Local aliases for readability
        N = self.N_LMPC
        n_x = self.n_x
        n_u = self.n_u
        K = self.SS.shape[1]   # number of stored safe states
        a_min = self.a_min
        a_max = self.a_max

        # Index sets 
        model.T   = pyo.Set(initialize=range(0, N+1), ordered=True) # Time steps for states
        model.Tu  = pyo.Set(initialize=range(0, N),   ordered=True) # Time steps for controls
        model.Nx  = pyo.Set(initialize=range(0, n_x),   ordered=True) # Number of states
        model.Nu  = pyo.Set(initialize=range(0, n_u),   ordered=True) #Number of inputs 
        model.K   = pyo.Set(initialize=range(0, K),   ordered=True)

        # Decision variables 
        model.x       = pyo.Var(model.Nx,  model.T) #Matrix of state trajectory 
        model.u       = pyo.Var(model.Nu,  model.Tu, bounds=(a_min, a_max)) #Matrix of input trajectory
        # λ: convex combination weights for the terminal constraint
        # x_N = SS λ,  sum(λ)=1,  λ>=0  =>  x_N ∈ conv(SS)
        model.lambVar = pyo.Var(model.K,   domain=pyo.NonNegativeReals) # Moltiplicatori Safe Set
        model.s       = pyo.Var(model.Tu, domain=pyo.NonNegativeReals)

        # Objective function
        def cost_rule(m):
            cost = 0
            for t in m.Tu: 
                # m.x[1, t] è la velocità v
                # m.s[t] assumerà il valore di (d_min - d) se d < d_min, altrimenti 0
                cost += self.Q_v_LMPC*(m.x[1, t] - self.v_ref)**2 + self.R_delta_LMPC*(m.u[0,t] - m.x[2,t])**2 + self.Q_d_LMPC*(m.s[t])**1
            cost += pyo.quicksum(self.Vfun[k] * m.lambVar[k] for k in m.K)
            return cost 
        model.cost = pyo.Objective(rule=cost_rule, sense=pyo.minimize)

        # Constraints
        model.constraints = pyo.ConstraintList()



        #We need to limit the velocity to be within [v_min, v_max]
        model.v_lim = pyo.Constraint(model.T, rule=lambda m, t: (self.v_min, m.x[1, t], self.v_max)) # Limiti velocità

        # Vincolo per agganciare la variabile di slack alla distanza d (m.x[0, t])
        # s_t >= d_min - d_t  -->  d_t + s_t >= d_min (per noi d_min è zero, quindi s_t >= -d_t)
        model.slack_link = pyo.Constraint(model.Tu, rule=lambda m, t: m.s[t] >= -m.x[0, t])
        if x0[0] < 0:
            for j in range(1, N + 1):
                r_j = passi_rimanenti - j
                if r_j < 0:
                    break
                K_j = self.next_terminal_controllable_set[r_j]
                for i in range(len(K_j)):
                    A_c, B_c, C_c = K_j[i, 0], K_j[i, 1], K_j[i, 2]
                    model.constraints.add(A_c * model.x[0, j] + B_c * model.x[1, j] + C_c <= 0)

        # Initial condition
        for i in model.Nx:
                model.constraints.add(model.x[i, 0] == x0[i])

        # Dynamics
        for t in model.Tu:
                for i in model.Nx:
                        model.constraints.add(
                            model.x[i, t+1] ==
                            pyo.quicksum(self.A[i, j] * model.x[j, t] for j in model.Nx) +
                            pyo.quicksum(self.B[i, j] * model.u[j, t] for j in model.Nu)
                        )

        # ---- LMPC terminal constraint: x_N ∈ conv(SS) ----
        # x_N[i] = sum_k  SS[i,k] * λ_k   for each state component i
        for i in model.Nx:
                model.constraints.add(
                    pyo.quicksum(self.SS[i, k] * model.lambVar[k] for k in model.K)
                    == model.x[i, N]
                )
        # Convexity: λ >= 0 (already enforced by domain) and sum(λ) = 1
        model.constraints.add(pyo.quicksum(model.lambVar[k] for k in model.K) == 1)
 
        # Solve the optimization problem
        solver = pyo.SolverFactory('ipopt')
        result = solver.solve(model, tee=verbose)

        if result.solver.termination_condition != TerminationCondition.optimal:
                print("Solver status:", result.solver.termination_condition)

        # Store the optimal predicted trajectories
        self.xPred = np.array([[pyo.value(model.x[i, t]) for t in model.T]  for i in model.Nx])
        self.uPred = np.array([[pyo.value(model.u[i, t]) for t in model.Tu] for i in model.Nu]) 
        self.lambPred = np.array([pyo.value(model.lambVar[k]) for k in model.K])

    def save_state(self, filename='lmpc_rush_data.npz'):
        np.savez(filename, SS=self.SS, uSS=self.uSS, Vfun=self.Vfun, Vfun_jerk=self.Vfun_jerk)
        
    def load_state(self, filename='lmpc_rush_data.npz'):
        import numpy as np
        data = np.load(filename)
        self.SS = data['SS']
        self.uSS = data['uSS']
        self.Vfun = data['Vfun']
        self.Vfun_jerk = data['Vfun_jerk'] if 'Vfun_jerk' in data else np.zeros(len(self.Vfun))    

    def get_jerk_cost_estimate(self):
        """Stima del costo di jerk totale: stage (sull'orizzonte) + terminale (via Vfun_jerk e lambda*)."""
        if self.uPred is None or self.lambPred is None:
            return float('inf')
        N = self.uPred.shape[1]
        stage_jerk = sum((self.uPred[0, t] - self.xPred[2, t])**2 for t in range(N))
        terminal_jerk = float(np.dot(self.lambPred, self.Vfun_jerk))
        return stage_jerk + terminal_jerk


    def generate_seed_trajectory(self, x0):
        #self.__evaluate_terminal_controllable_set() # Calcola o carica gli insiemi di N-controllabilità
        def cftoc_run(x0, self, r):    # Creazione modello
            N_seed = self.N_seed
            Q_d_seed = self.Q_d_seed
            Q_v_seed = self.Q_v_seed
            R_delta_seed = self.R_delta_seed
            n_x = self.n_x
            n_u = self.n_u
            v_min = self.v_min
            v_max = self.v_max
            a_min = self.a_min
            a_max = self.a_max
            v_ref = self.v_ref
            A = self.A
            B = self.B
            model = pyo.ConcreteModel()

            # Index sets 
            model.T   = pyo.Set(initialize=range(0, N_seed+1), ordered=True) # Time steps for states 
            model.Tu  = pyo.Set(initialize=range(0, N_seed),   ordered=True) # Time steps for controls
            model.Nx = pyo.Set(initialize=range(0, n_x), ordered=True) # Number of states
            model.Nu  = pyo.Set(initialize=range(0, n_u),   ordered=True) # Number of inputs

            # Decision variables
            model.x = pyo.Var(model.Nx,  model.T) #Matrix of state trajectory (n x N+1) where n=number of states
            model.u = pyo.Var(model.Nu,  model.Tu) #Matrix of input trajectory (d x N) where d=number of inputs
            model.s = pyo.Var(model.Tu, domain=pyo.NonNegativeReals) # VARIABILE DI SLACK: non negativa per gestire la penalità su d < d_min

            # Objective function
            def cost_rule(m):
                cost = 0
                for t in m.Tu:
                    # m.x[1, t] è la velocità v
                    # m.s[t] assumerà il valore di (d_min - d) se d < d_min, altrimenti 0
                    cost += Q_v_seed*(m.x[1, t] - v_ref)**2 + Q_d_seed*m.s[t]**1 + R_delta_seed *(m.u[0,t] - m.x[2,t])**2 
                return cost
            model.cost = pyo.Objective(rule=cost_rule, sense=pyo.minimize)

            # Constraints
            model.constraints = pyo.ConstraintList()

            model.v_lim = pyo.Constraint(model.T, rule=lambda m, t: (v_min, m.x[1, t], v_max)) # Limiti velocità

            # Vincolo per agganciare la variabile di slack alla distanza d (m.x[0, t])
            # Slack logic VERA: s = max(0, -xtilde)
            # s_t >= d_min - d_t  -->  d_t + s_t >= d_min (per noi d_min è zero, quindi s_t >= -d_t)
            model.slack_link = pyo.Constraint(model.Tu, rule=lambda m, t: m.s[t] >= -m.x[0, t])
            
            if x0[0] < 0:
                for j in range(1, N_seed + 1):
                    r_j = r - j
                    if r_j < 0:
                        break
                    K_j = self.next_terminal_controllable_set[r_j]
                    for i in range(len(K_j)):
                        A_c, B_c, C_c = K_j[i, 0], K_j[i, 1], K_j[i, 2]
                        model.constraints.add(A_c * model.x[0, j] + B_c * model.x[1, j] + C_c <= 0)

            # Initial condition
            for i in model.Nx:
                    model.constraints.add(model.x[i, 0] == x0[i])

            # Dynamics
            for t in model.Tu:
                    for i in model.Nx:
                            model.constraints.add(
                                model.x[i, t+1] ==
                                pyo.quicksum(A[i, j] * model.x[j, t] for j in model.Nx) +
                                pyo.quicksum(B[i, j] * model.u[j, t] for j in model.Nu)
                            )

            model.a_lim = pyo.Constraint(model.Tu, rule=lambda m, t: (a_min, m.u[0, t], a_max))

            # Solve the optimization problem
            solver = pyo.SolverFactory('ipopt')

            

            results = solver.solve(model)           
            


            # Extract the optimal control and state trajectories
            d = 0; v = 0; a = 0; c = 0
            d = pyo.value(model.x[0,:])
            v = pyo.value(model.x[1,:])
            a = pyo.value(model.u[0,:])
            c = pyo.value(model.cost)

            return d, v, a, c

        mpc_x_run = [x0]
        mpc_u_run = []
        x_curr = np.copy(x0)
        for k in range(1,self.T_obstacle+1):
            #dunque l'MPC dovrà atterrare nell'insieme controllabile con 24 passi rimanenti
            #indice_vincolo_terminale = self.T_obstacle - k - 1
            indice_vincolo_terminale = self.T_obstacle - k
            d_pred, _, a_pred, _ = cftoc_run(x_curr, self, indice_vincolo_terminale)
            # Simulazione reale
            x_curr = self.car.sim(x_curr, [a_pred[0]]) 
            mpc_x_run.append(x_curr) 
            mpc_u_run.append(a_pred[0])
        self.addTrajectory(mpc_x_run, mpc_u_run)
        return mpc_x_run


    def __evaluate_terminal_controllable_set(self, nome_file_insiemi='insiemi_terminali_salvati.pkl'):

        # Risolve il percorso relativo alla cartella dello script, non alla cwd
        script_dir = os.path.dirname(os.path.abspath(__file__))
        nome_file_insiemi = os.path.join(script_dir, nome_file_insiemi)

        # Controllo se il file esiste già nella cartella
        if os.path.exists(nome_file_insiemi):
            print(f"File '{nome_file_insiemi}' trovato! Caricamento degli insiemi pre-calcolati...")
            with open(nome_file_insiemi, 'rb') as f:
                self.next_terminal_controllable_set = pickle.load(f)
            print("Insiemi caricati con successo in frazioni di secondo!")
            print("-" * 50)

        else:
            print(f"File '{nome_file_insiemi}' non trovato. Inizio calcolo intensivo degli insiemi...")
            self.next_terminal_controllable_set = {}

            # L'INSIEME 0 UFFICIALE: Matrice per l'MPC (d >= 0)
            self.next_terminal_controllable_set[0] = np.array([
                [-1.0,  0.0,  0.0]
            ])
            
            # I 4 ANGOLI DELL'INSIEME 0 (Per l'unione geometrica)
            punti_target_0 = np.array([
                [0.0, 0.0], 
                [0.0, self.v_max], 
                [1000.0, 0.0], 
                [1000.0, self.v_max]
            ])
            
            # Creazione degli assi della griglia
            d_grid_larga = np.linspace(-80, 0, 30)
            d_grid_complessiva = d_grid_larga
            v_grid_complessiva = np.linspace(self.v_min, self.v_max, 40)
            
            # NOVITÀ: Creazione del pool di punti iniziali da valutare (usiamo un set di tuple)
            punti_da_valutare = set()
            for d in d_grid_complessiva:
                for v in v_grid_complessiva:
                    punti_da_valutare.add((d, v))
            
            # Pool dei punti che si sono dimostrati fattibili (si riempie col tempo)
            punti_fattibili_cumulati = set()
            
            totale_punti_griglia = len(punti_da_valutare)
            insieme_saturo = False

            for passi_rimanenti in range(1, self.T_obstacle):
                print(f"-> Calcolo set per N = {passi_rimanenti}...")
                
                # 1. CONTROLLO SHORT-CIRCUIT: Se non ci sono più punti da valutare, lo spazio è saturo
                if len(punti_da_valutare) == 0 or insieme_saturo:
                    if not insieme_saturo:
                        print("   [!] WOW! Tutti i punti della griglia sono ora fattibili. Spazio Saturo.")
                        insieme_saturo = True
                        
                    print(f"   [+] Spazio saturo! Copio l'insieme N={passi_rimanenti-1}...")
                    self.next_terminal_controllable_set[passi_rimanenti] = self.next_terminal_controllable_set[passi_rimanenti - 1]
                    continue 
                
                # 2. CALCOLO IPOPT PER IL PASSO N SOLO SUI PUNTI RIMANENTI
                lista_punti_test = list(punti_da_valutare)
                
                nuovi_punti_N_corrente = calcola_insieme_controllabile(
                    N=passi_rimanenti, 
                    punti_da_testare=lista_punti_test, # <- ATTENZIONE: Firma modificata (vedi sotto)
                    v_min=self.v_min, 
                    v_max=self.v_max, 
                    a_min=self.a_min, 
                    a_max=self.a_max, 
                    Ts=self.Ts
                )
                
                # Aggiorniamo i set: rimuoviamo i punti trovati da quelli "da valutare" e li aggiungiamo ai "cumulati"
                for p in nuovi_punti_N_corrente:
                    p_tuple = tuple(p) # Assicuriamoci sia una tupla (d, v)
                    if p_tuple in punti_da_valutare:
                        punti_da_valutare.remove(p_tuple)
                    punti_fattibili_cumulati.add(p_tuple)

                print(f"   [INFO] Trovati {len(nuovi_punti_N_corrente)} nuovi punti. Punti rimanenti da esplorare: {len(punti_da_valutare)}")
                
                # 3. UNIONE TRA FATTIBILI CUMULATI e ANGOLI TARGET 0
                hull_eqs = None
                if len(punti_fattibili_cumulati) > 0:
                    # Convertiamo il set di nuovo in un array numpy per l'unione
                    array_fattibili = np.array(list(punti_fattibili_cumulati))
                    punti_unione = np.vstack((array_fattibili, punti_target_0))
                    
                    spessore_x = np.ptp(punti_unione[:, 0])
                    spessore_y = np.ptp(punti_unione[:, 1])
                    
                    if spessore_x > 1e-4 and spessore_y > 1e-4:
                        hull = ConvexHull(punti_unione)
                        hull_eqs = hull.equations
                    else:
                        print(f"   [!] Insieme unione degenerato.")
                
                # 4. SALVATAGGIO
                if hull_eqs is not None:
                    self.next_terminal_controllable_set[passi_rimanenti] = hull_eqs
                else:
                    print(f"   [!] Uso l'insieme precedente come fallback.")
                    self.next_terminal_controllable_set[passi_rimanenti] = self.next_terminal_controllable_set[passi_rimanenti - 1]

            # Salvataggio su file finale
            with open(nome_file_insiemi, 'wb') as f:
                pickle.dump(self.next_terminal_controllable_set, f)
                
            print(f"Calcolo completato e salvato nel file '{nome_file_insiemi}'.")
            print("-" * 50)

