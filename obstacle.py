class Obstacle(object):
    def __init__(self, id_name, x_init, y_init, y_final, vy, width=5, length=2.0, t_born=0):
        self.id_name = id_name
        self.x_init = x_init
        self.y_init = y_init
        self.y_final = y_final
        self.vy = vy
        self.width = width # dimensione lungo l'asse y
        self.length = length # dimensione lungo l'asse x
        self.t_born = t_born
        self.y = [y_init] # Posizione iniziale dell'ostacolo
        self.time = [t_born] # Tempo iniziale dell'ostacolo

    def step(self, Ts):
        # Aggiorna la posizione dell'ostacolo
        new_y = self.y[-1] + self.vy * Ts
        self.y.append(new_y)
        self.time.append(self.time[-1] + Ts)


    def get_predicted_trajectory(self, Ts):
        time_steps = abs(self.y_final - self.y_init) / self.vy / Ts  # Tempo totale per attraversare la strada
        for k in range(1, int(time_steps) + 1):
            self.step(Ts)
        return self.y, self.time 
