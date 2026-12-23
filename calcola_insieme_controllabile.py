import pyomo.environ as pyo
from pyomo.opt import TerminationCondition
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
import time

def calcola_insieme_controllabile(N, punti_da_testare , v_min, v_max, a_min, a_max, Ts):
    """
    Verifica la fattibilità per una griglia di stati iniziali.
    """
    stati_controllabili = []
    
    # Configura il solver (nascondiamo l'output per non intasare il terminale)
    solver = pyo.SolverFactory('ipopt')
    
    print(f"Inizio test su {len(punti_da_testare)} punti. Potrebbe richiedere qualche minuto...")
    start_time = time.time()
    
    for d0, v0 in punti_da_testare:
            # 1. Creazione Modello
            model = pyo.ConcreteModel()
            model.N = pyo.RangeSet(0, N)
            
            # 2. Variabili di Stato e Controllo con i limiti
            model.d = pyo.Var(model.N)
            model.v = pyo.Var(model.N, bounds=(v_min, v_max))
            model.a = pyo.Var(pyo.RangeSet(0, N-1), bounds=(a_min, a_max))
            
            # 3. Condizioni Iniziali (Il punto della griglia che stiamo testando)
            model.d[0].fix(d0)
            model.v[0].fix(v0)
            
            # 4. Condizione Terminale (Il nostro target)
            # La distanza finale deve essere tra 0 e 100.
            # La velocità finale è già vincolata tra v_min e v_max dalla definizione della variabile.
            model.target_d_min = pyo.Constraint(expr=model.d[N] >= 0)
            model.target_d_max = pyo.Constraint(expr=model.d[N] <= 100000)
            
            # 5. Vincoli di Dinamica (DA SOSTITUIRE CON LE TUE EQUAZIONI ESATTE)
            def dynamics_d(model, k):
                return model.d[k+1] == model.d[k] + model.v[k] * Ts 
            model.dyn_d = pyo.Constraint(pyo.RangeSet(0, N-1), rule=dynamics_d)
            
            def dynamics_v(model, k):
                return model.v[k+1] == model.v[k] + model.a[k] * Ts
            model.dyn_v = pyo.Constraint(pyo.RangeSet(0, N-1), rule=dynamics_v)
            
            # 6. Funzione Obiettivo (Dummy: ci interessa solo la fattibilità)
            model.obj = pyo.Objective(expr=1.0)
            
            
            # 7. Risoluzione
            results = solver.solve(model, load_solutions=False)
            
            # Se il solver ha trovato una soluzione fattibile, il punto è controllabile!
            if results.solver.termination_condition == TerminationCondition.optimal:
                stati_controllabili.append([d0, v0])
                
    print(f"Completato in {time.time() - start_time:.2f} secondi. Trovati {len(stati_controllabili)} stati controllabili.")
    return np.array(stati_controllabili)

