import pyomo.environ as pyo
from pyomo.opt import TerminationCondition
import numpy as np
import idaes

from Braking_Simulation_Params import Braking_Simulation_Params
from car_simulator import CAR_SIMULATOR

# ==========================================
# 3. LMPC BRAKE CLASS
# ==========================================
class LMPC_CS_Braking(object):
    def __init__(self, param: Braking_Simulation_Params , car: CAR_SIMULATOR,  verbose=False):
        
        
        self.A = param.common_params.A  
        self.B = param.common_params.B
        self.v_min = param.common_params.v_min
        self.v_max = param.common_params.v_max
        self.a_min = param.common_params.a_min
        self.a_max = param.common_params.a_max
        self.T_obstacle = param.common_params.T_obstacle

        self.car = car

        self.N_LMPC = param.braking_params_LMPC.N
        self.R_delta_LMPC = param.braking_params_LMPC.R_delta
        self.Q_d_LMPC = param.braking_params_LMPC.Q_d
        self.Q_v_LMPC = param.braking_params_LMPC.Q_v

        self.N_seed = param.braking_params_seed.N
        self.Q_d_seed = param.braking_params_seed.Q_d
        self.Q_v_seed = param.braking_params_seed.Q_v
        self.R_delta_seed = param.braking_params_seed.R_delta

        self.it_cost = []       # list of total costs, one per iteration
        self.n_x = self.A.shape[1]    # state dimension
        self.n_u = self.B.shape[1]    # input dimension

        # --- INIZIALIZZAZIONE CORRETTA DEL SAFE SET ---
        # Il punto di equilibrio "sicuro" in cui vogliamo arrivare è x = [0, 0, 0]^T
        self.SS = np.array([[0],[0.0],[0.0]])

        # L'input associato allo stato stazionario (macchina ferma) è zero
        self.uSS = np.zeros((self.n_u, 1))
        # V-function: Vfun[k] = empirical cost-to-go from SS[:,k]
        # Initialised to 0 at the origin (zero cost when already there).
        self.Vfun = np.zeros(1)
        self.Vfun_jerk = np.zeros(1)
        self.lambPred = None
        self.verbose = verbose
    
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
        Backward DP cost evaluation
        Il costo al passo t è : (x[0])^2
        Ritorna anche jerk_cost: solo il termine (x3 - u)^2
        """
        cost = []
        jerk_cost = []
        for i in range(0, len(x)):
            idx = len(x) - 1 - i
            d_val = np.array(x[idx][0]).item()
            v_val = np.array(x[idx][1]).item()
            x3_val = np.array(x[idx][2]).item()
            if i == 0:
                step_cost = self.Q_d_LMPC*(d_val)**2 + self.Q_v_LMPC*(v_val)**2
                cost = [step_cost]
                jerk_cost = [0.0]
            else:
                u_val = np.array(u[idx]).item()
                step_cost = self.Q_d_LMPC*(d_val)**2 + self.R_delta_LMPC*(x3_val - u_val)**2 + self.Q_v_LMPC*(v_val)**2
                jerk_step = (x3_val - u_val)**2
                cost.append(step_cost + cost[-1])
                jerk_cost.append(jerk_step + jerk_cost[-1])
        return np.flip(cost).tolist(), np.flip(jerk_cost).tolist()
    
    def solve_pyomo(self, x0, verbose=False):
        """Solve the LMPC QP:
           min  sum_{t} stage_cost(x_t, u_t)  +  sum_k λ_k Vfun_k
           s.t. dynamics, box constraints,
                x_N = SS λ   (terminal state in conv(SS))
                sum λ_k = 1, λ_k >= 0
        """
        model = pyo.ConcreteModel()

        N_LMPC = self.N_LMPC

        # Index sets 
        model.T   = pyo.Set(initialize=range(0, N_LMPC+1), ordered=True) # Time steps for states
        model.Tu  = pyo.Set(initialize=range(0, N_LMPC),   ordered=True)# Time steps for controls
        model.Nx  = pyo.Set(initialize=range(0, self.n_x),   ordered=True) #Number of states
        model.Nu  = pyo.Set(initialize=range(0, self.n_u),   ordered=True) #Number of inputs 
        model.K   = pyo.Set(initialize=range(0, self.SS.shape[1]),   ordered=True)

        # Decision variables 
        model.x       = pyo.Var(model.Nx,  model.T) #Matrix of state trajectory 
        model.u       = pyo.Var(model.Nu,  model.Tu, bounds=(self.a_min, self.a_max)) #Matrix of input trajectory
        # λ: convex combination weights for the terminal constraint
        # x_N = SS λ,  sum(λ)=1,  λ>=0  =>  x_N ∈ conv(SS)
        model.lambVar = pyo.Var(model.K,   domain=pyo.NonNegativeReals) # Moltiplicatori Safe Set
 
        # Objective function
        def cost_rule(m):
          cost = 0
          for t in m.Tu:
            cost += self.Q_d_LMPC*(m.x[0, t])**2 + self.R_delta_LMPC*(m.u[0,t] - m.x[2,t])**2 + self.Q_v_LMPC*(m.x[1, t])**2
          cost += pyo.quicksum(self.Vfun[k] * m.lambVar[k] for k in m.K) # sum_k λ_k Vfun_k  approximates V*(x_N) from stored data
          return cost
        model.cost = pyo.Objective(rule=cost_rule, sense=pyo.minimize)

        # Constraints
        model.constraints = pyo.ConstraintList()

        model.v_lim = pyo.Constraint(model.T, rule=lambda m, t: (0, m.x[1, t], self.v_max)) # Limiti velocità

        # Avoid the obstacle breaking
        model.d_max_lim = pyo.Constraint(model.T, rule=lambda m, t: m.x[0, t] <= 0)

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

        # LMPC terminal constraint: x_N ∈ conv(SS) 
        # x_N[i] = sum_k  SS[i,k] * λ_k   for each state component i
        for i in model.Nx:
                model.constraints.add(
                    pyo.quicksum(self.SS[i, k] * model.lambVar[k] for k in model.K)
                    == model.x[i, N_LMPC]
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

    def save_state(self, filename='lmpc_brake_data.npz'):
        np.savez(filename, SS=self.SS, uSS=self.uSS, Vfun=self.Vfun, Vfun_jerk=self.Vfun_jerk)
        
    def load_state(self, filename='lmpc_brake_data.npz'):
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
    
    # Generate seed trajectory for LMPC and add it to the Safe Set
    # Return the seed trajectory for plotting purposes
    def generate_seed_trajectory(self, x0):
        mpc_x_brake = [x0]
        mpc_u_brake = []
        x_curr = np.copy(x0)

        def cftoc_break(x0, self):
            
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

            A = self.A
            B = self.B

            model = pyo.ConcreteModel()

            # Index sets 
            model.T   = pyo.Set(initialize=range(0, N_seed + 1), ordered=True) # Time steps for states 
            model.Tu  = pyo.Set(initialize=range(0, N_seed),   ordered=True) # Time steps for controls
            model.Nx = pyo.Set(initialize=range(0, n_x), ordered=True) # Number of states
            model.Nu  = pyo.Set(initialize=range(0, n_u),   ordered=True) # Number of inputs

            # Decision variables
            model.x = pyo.Var(model.Nx,  model.T) #Matrix of state trajectory (n x N+1) where n=number of states
            model.u = pyo.Var(model.Nu,  model.Tu) #Matrix of input trajectory (d x N) where d=number of inputs

            # Objective function
            def cost_rule(m):
                cost = 0
                for t in m.Tu:
                    # m.x[0, t] è la posizione d
                    # m.u[0, t] è l'accelerazione a_k
                    # m.x[2, t] è l'accelerazione a_{k-1}
                    cost += Q_d_seed*(m.x[0, t])**2 + R_delta_seed*(m.u[0,t] - m.x[2,t])**2 + Q_v_seed*(m.x[1, t])**2 
                return cost
            model.cost = pyo.Objective(rule=cost_rule, sense=pyo.minimize)


            # Constraints
            model.constraints = pyo.ConstraintList()

            # Collision avoidance constraint
            model.d_max_lim = pyo.Constraint(model.T, rule=lambda m, t: m.x[0, t] <= 0.0)

            # Initial condition
            for i in model.Nx:
                    model.constraints.add(model.x[i, 0] == x0[i])

            # Dynamics as a linear constraint: x_{k+1} = A*x_k + B*u_k
            for t in model.Tu:
                    for i in model.Nx:
                            model.constraints.add(
                                model.x[i, t+1] ==
                                pyo.quicksum(A[i, j] * model.x[j, t] for j in model.Nx) +
                                pyo.quicksum(B[i, j] * model.u[j, t] for j in model.Nu)
                            )


            model.v_lim = pyo.Constraint(model.T, rule=lambda m, t: (v_min, m.x[1, t], v_max)) # Limiti velocità
            model.a_lim = pyo.Constraint(model.Tu, rule=lambda m, t: (a_min, m.u[0, t], a_max)) # Limiti accelerazione

            # Solve the optimization problem
            solver = pyo.SolverFactory('ipopt')
            results = solver.solve(model)

            if results.solver.termination_condition != TerminationCondition.optimal:
                    raise ValueError("Optimization did not converge to an optimal solution")
            
            # Extract the optimal control and state trajectories
            d = 0; v = 0; a = 0; c = 0
            d = pyo.value(model.x[0,:])
            v = pyo.value(model.x[1,:])
            a = pyo.value(model.u[0,:])
            c = pyo.value(model.cost)

            return d, v, a, c

        # 3.1 Generate seed trajectory
        for k in range(self.T_obstacle):
            d_pred, _, a_pred, _ = cftoc_break(x_curr, self) # Chiamata MPC di base
            x_curr = self.car.sim(x_curr, [a_pred[0]]) # Simulazione reale con il primo input ottimo predetto
            mpc_x_brake.append(x_curr) # Salvo lo stato reale 
            mpc_u_brake.append(a_pred[0]) # Salvo l'input ottimo predetto


            #Here we define the function cftoc_break that is used to 
            # generate the seed trajectory for the LMPC braking controller. 
            # This function formulates and solves a finite-horizon optimal 
            # control problem using Pyomo.

        self.addTrajectory(mpc_x_brake, mpc_u_brake)
        return mpc_x_brake



