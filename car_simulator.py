import numpy as np
import obstacle

# Funzione del sistema reale
class CAR_SIMULATOR(object):
    def __init__(self, A, B, Ts, l_car=5.0, w_car=2.0):
        self.Ts = Ts
        self.A = A
        self.B = B
        self.a_min = -12.0  # Accelerazione minima (frenata massima)
        self.a_max = 12.0   # Accelerazione massima (corsa massima)
        self.length = l_car # dimensione lungo l'asse x
        self.width = w_car # dimensione lungo l'asse y
        self.lad = 35 # look-ahead distance, distanza massima alla quale la macchina riesce a rilevare un ostacolo

    def sim(self, x, u):
        x_next = (np.dot(self.A, x) + np.squeeze(np.dot(self.B, u))).tolist()
        return x_next
    
    def detect_nearest_obstacle(self, x, obstacles_list, t_curr):
        sorted_obstacles = sorted(obstacles_list, key=lambda o: o.x_init)

        for o in sorted_obstacles:
            if (x[0] + self.length/2 < o.x_init - o.length/2) & ((o.x_init - o.length/2)-(x[0] + self.length/2) <=  self.lad): # se il bordo anteriore della macchina è prima del bordo posteriore dell'ostacolo ed è nel campo visivo
                if o.t_born <= t_curr:
                    return o
        return None
    
    def get_info_from_obstacle(self, obstacle):
        # Ottieni la traiettoria prevista dell'ostacolo passando il tempo di campionamento
        y_traj, t_traj = obstacle.get_predicted_trajectory(self.Ts) 

        t_enter = None # Tempo in cui l'ostacolo entra nella zona di collisione
        t_exit = None  # Tempo in cui l'ostacolo esce dalla zona di collisione
        
        # Posizione x (bordo anteriore) dell'ostacolo (da tenere "lontano" quando frena)
        x_obs_enter = obstacle.x_init - obstacle.length/2.0
        # Posizione x (bordo posteriore) dell'ostacolo (da superare senza urtare quando accelera)
        x_obs_exit = obstacle.x_init + obstacle.length/2.0

        # Calcolo ingombro della macchina lungo l'asse y
        car_y_min = -self.width/2.0
        car_y_max = self.width/2.0

        in_collision_zone = False

        for i in range(len(y_traj)):
            # Calcolo ingombro dell'ostacolo lungo l'asse y
            obs_y_min = y_traj[i] - obstacle.width/2.0
            obs_y_max = y_traj[i] + obstacle.width/2.0

            # Verifica se c'è sovrapposizione tra gli ingombri della macchina e dell'ostacolo
            overlap = (car_y_min <= obs_y_max) and (car_y_max >= obs_y_min)
            
            if overlap and not in_collision_zone:
                # Appena c'è overlap e prima non c'era, abbiamo trovato il tempo di "enter"
                t_enter = t_traj[i]
                in_collision_zone = True
                
            elif not overlap and in_collision_zone:
                # Appena l'overlap finisce, abbiamo trovato il tempo di "exit"
                t_exit = t_traj[i]
                break

        # Se l'ostacolo non è mai uscito dall'overlap nei tempi simulati, potremmo ritornare l'ultimo t per l'uscita
        if in_collision_zone and t_exit is None:
            t_exit = t_traj[-1]

        return x_obs_enter, x_obs_exit, t_enter, t_exit
    
    def strat_selector(self, x_curr, t_curr, t_enter, x_obs_enter, x_obs_exit, dict_insiemi, T_obstacle):
        """
        Sceglie la strategia migliore (BRAKE o RUSH) basandosi sulla fattibilità matematica e fisica.
        """
        # ====================================================
        # 1. TEST FEASIBILITY "BRAKE" (Fattibilità Cinematica)
        # ====================================================
        # Distanza fisica a disposizione: spazio tra muso auto e inizio ostacolo
        distanza_frontale = x_obs_enter - (x_curr[0] + self.length / 2.0)
        
        # Discrete stopping distance: d = v^2/(2|a|) + Ts*v/2  (continuous MRUA + Forward-Euler correction)
        spazio_frenata_minimo = ((x_curr[1] ** 2) / (2.0 * abs(self.a_min))) + ((self.Ts * x_curr[1]) / 2.0)
        
        # Possiamo frenare in tempo solo se lo spazio a disposizione è maggiore (con un piccolo margine di tolleranza)
        brake_feasible = distanza_frontale >= spazio_frenata_minimo + 0.1
        
        
        # ====================================================
        # 2. TEST FEASIBILITY "RUSH" (Fattibilità per LMPC)
        # ====================================================
        # Calcolo dei passi discreti prima che l'ostacolo occupi la strada
        passi_rimanenti = max(0, int((t_enter - t_curr) / self.Ts))
        
        # Costruisco lo stato relativo Z per il RUSH (distanza tra coda auto e fine ostacolo)
        z_curr_rush = np.array([x_curr[0] - self.length / 2.0 - x_obs_exit, x_curr[1], x_curr[2]])
        
        # Seleziono la mappa di Controllabilità corrispondente
        # Se abbiamo più tempo del massimo addestrato, usiamo l'ultimo set saturo disponibile
        idx_insieme = min(passi_rimanenti, T_obstacle - 1)
        insieme = dict_insiemi[idx_insieme]
        
        rush_feasible = True
        for A_c, B_c, C_c in insieme:
            # Controllo l'appartenenza all'H-Representation: A*d + B*v + C <= 0
            if A_c * z_curr_rush[0] + B_c * z_curr_rush[1] + C_c > 1e-4:
                rush_feasible = False
                break
                
        # ====================================================
        # 3. ALBERO DECISIONALE
        # ====================================================
        print(f"   [Strat Selector] BRAKE Feasible: {brake_feasible} | RUSH Feasible: {rush_feasible}")
        
        if rush_feasible and brake_feasible:
            return "RUSH"     
        elif rush_feasible:
            return "RUSH"   
        elif brake_feasible:
            return "BRAKE"  
        else:
            print("   [!] WARNING: Collisione matematica inevitabile!")
            return "BRAKE"