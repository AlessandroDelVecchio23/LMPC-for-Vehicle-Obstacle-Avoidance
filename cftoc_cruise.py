import pyomo.environ as pyo
from pyomo.opt import TerminationCondition
import numpy as np




class cftoc_cruise(object):
    def __init__(self, A, B, N, Ts, Q, R, P, v_max, v_ref, a_max):
        self.N = N # Prediction horizon length
        self.Ts = Ts # Sampling time
        self.Q = Q 
        self.R = R
        self.P = P
        self.v_max = v_max
        self.v_ref = v_ref
        self.a_max = a_max
        self.A = A 
        self.B = B
        self.nx = A.shape[1] # state dimension
        self.nu = B.shape[1] # control dimension
        self.xPred = []   # predicted state sequence (nx x N+1)
        self.uPred = []   # predicted control sequence (nu x N)

    def solve_pyomo(self, x0):
        model = pyo.ConcreteModel()

        # Index sets
        model.tidx = pyo.Set(initialize=range(0, self.N+1))  # time steps for states
        model.tidu = pyo.Set(initialize=range(0, self.N))    # time steps for controls

        # Decision variables
        model.x = pyo.Var(range(self.nx),model.tidx)  # state variables
        model.u = pyo.Var(range(self.nu), model.tidu)  # control variables

        model.constraints = pyo.ConstraintList()

        # initial condition
        model.constraint1 = pyo.Constraint(range(self.nx), rule=lambda model, i: model.x[i, 0] == x0[i])
        
        # Dynamics constraints
        # Dynamics
        for t in model.tidu:
                for i in range(self.nx):
                        model.constraints.add(
                            model.x[i, t+1] ==
                            pyo.quicksum(self.A[i, j] * model.x[j, t] for j in range(self.nx)) +
                            pyo.quicksum(self.B[i, j] * model.u[j, t] for j in range(self.nu))
                        )
        model.v_lim = pyo.Constraint(model.tidx, rule=lambda m, t: (0, m.x[1, t], self.v_max)) # Limiti velocità
        model.a_lim = pyo.Constraint(model.tidu, rule=lambda m, t: (-self.a_max, m.u[0, t], self.a_max)) # Limiti accelerazione

        # Objective function
        def objective_rule(model):
            cost = 0
            for t in model.tidx:
                cost += self.Q * (model.x[1, t] - self.v_ref)**2  # Penalizza deviazione dalla velocità di riferimento
            for t in model.tidu:
                cost += self.R * model.u[0, t]**2  # Penalizza l'uso del controllo
            cost += self.P * (model.x[1, self.N] - self.v_ref)**2  # Penalizza la deviazione finale
            return cost
        model.objective = pyo.Objective(rule=objective_rule, sense=pyo.minimize)

        # Solve the optimization problem
        opt = pyo.SolverFactory('ipopt')
        results = opt.solve(model, tee=False)

        if results.solver.termination_condition != TerminationCondition.optimal:
            raise ValueError("Optimization did not converge to an optimal solution")
        # Extract the optimal control and state trajectories
        self.xPred = np.array([[pyo.value(model.x[i, t]) for t in model.tidx] for i in range(self.nx)])
        self.uPred = np.array([[pyo.value(model.u[i, t]) for t in model.tidu] for i in range(self.nu)])
        
