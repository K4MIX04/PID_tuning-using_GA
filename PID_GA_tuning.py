import numpy as np
import random
import matplotlib.pyplot as plt
from scipy import signal
import copy
import math

# MODEL OBIEKTU
class SystemModel:
    def __init__(self, bounds, delay=59.7, pade_order=4):
        self.bounds = bounds
        # Parametry
        Kp_plant = 19.1
        Tp_plant = 762.6
        
        num_plant = [Kp_plant]
        den_plant = [Tp_plant, 1]
        
        if delay > 0:
            num_pade, den_pade = self.pade_coefficients(delay, pade_order)
            self.num = np.convolve(num_plant, num_pade)
            self.den = np.convolve(den_plant, den_pade)
        else:
            self.num = num_plant
            self.den = den_plant

        self.time = np.linspace(0, 4000, 4000)

    def pade_coefficients(self, T, n):
        num = []
        den = []
        for k in range(n + 1):
            fact_2n_k = math.factorial(2*n - k)
            fact_n = math.factorial(n)
            fact_k = math.factorial(k)
            fact_n_k = math.factorial(n - k)
            coeff = (fact_2n_k * fact_n) // (fact_k * fact_n_k)
            term = coeff * (T ** k)
            den.append(term)
            if k % 2 == 1: num.append(-term)
            else: num.append(term)
        return num[::-1], den[::-1]

    def run_simulation(self, pid_params):
        Kp, Ki, Kd = pid_params
        pid_num = [Kd, Kp, Ki]
        pid_den = [1, 0]
        
        open_loop_num = np.convolve(self.num, pid_num)
        open_loop_den = np.convolve(self.den, pid_den)
        closed_loop_num = open_loop_num
        closed_loop_den = np.polyadd(open_loop_den, open_loop_num)
        
        try:
            total_sys = signal.TransferFunction(closed_loop_num, closed_loop_den)
            t, y = signal.step(total_sys, T=self.time)
            return t, y
        except:
            return self.time, np.ones_like(self.time) * 100

    def calculate_metrics(self, t, y):
        setpoint = 1.0
        e = setpoint - y
        dt = t[1] - t[0]
        ise = np.sum(e**2 * dt)
        iae = np.sum(np.abs(e) * dt)
        itae = np.sum(t * np.abs(e) * dt)
        return ise, iae, itae

    def calculate_multiobjective_cost(self, t, y):
        # Bezpiecznik
        if np.max(np.abs(y)) > 10.0 or np.isnan(y).any(): 
            return 1e9

        max_val = np.max(y)
        
        # Kara za przeregluwanie
        if max_val > 1.0:
            overshoot = max_val - 1.0
            return 1e6 + (overshoot * 1e7)

        # Jesli bark overshootu, liczy się jakość
        ise, iae, itae = self.calculate_metrics(t, y)
        
        # Waga ITAE bardzo duża
        return (1.0 * ise) + (10.0 * itae)

    def get_ziegler_nichols_tuning(self):
        Ku = 0.0
        Tu = 0.0
        for k_test in np.arange(0.001, 5.0, 0.001):
            char_eq = np.polyadd(self.den, np.multiply(self.num, k_test))
            roots = np.roots(char_eq)
            if np.max(np.real(roots)) >= -1e-6:
                Ku = k_test
                imag_parts = np.imag(roots[np.abs(np.real(roots)) < 0.01])
                if len(imag_parts) > 0:
                    omega = np.max(np.abs(imag_parts))
                    Tu = 2 * np.pi / omega
                break
        if Ku == 0.0: return [0.1, 0.001, 1.0]
        Kp_zn = 0.6 * Ku
        Ki_zn = 2.0 * Kp_zn / Tu
        Kd_zn = Kp_zn * 0.125 * Tu
        return [Kp_zn, Ki_zn, Kd_zn]

    def print_transfer_function(self, num, den, name="Transmitancja"):
        print(f"Model: {name}")

# ALGORYTM GENETYCZNY

class EvolutionaryPIDTuner:
    def __init__(self, system_model, population_size=50, mutation_rate=0.1, crossover_rate=0.8):
        self.system = system_model
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.bounds_list = [
            self.system.bounds['Kp'], self.system.bounds['Ki'], self.system.bounds['Kd']
        ]

    def initialize_population(self):
        return [[random.uniform(b[0], b[1]) for b in self.bounds_list] 
                for _ in range(self.population_size)]

    def evaluate_solution(self, individual):
        try:
            t, y = self.system.run_simulation(individual)
            return self.system.calculate_multiobjective_cost(t, y)
        except:
            return 1e9

    def selection(self, population, scores, k=3):
        selection_ix = random.randint(0, len(population)-1)
        for ix in random.sample(range(len(population)), k-1):
            if scores[ix] < scores[selection_ix]:
                selection_ix = ix
        return population[selection_ix]

    def crossover(self, parent1, parent2):
        if random.random() > self.crossover_rate:
            return parent1, parent2
        alpha = random.random()
        c1 = [alpha*p1 + (1-alpha)*p2 for p1, p2 in zip(parent1, parent2)]
        c2 = [(1-alpha)*p1 + alpha*p2 for p1, p2 in zip(parent1, parent2)]
        return self.repair_solution(c1), self.repair_solution(c2)

    def mutation(self, individual):
        mutated = copy.deepcopy(individual)
        if random.random() < self.mutation_rate:
            idx = random.randint(0, 2)
            sigma = (self.bounds_list[idx][1] - self.bounds_list[idx][0]) * 0.1
            mutated[idx] += np.random.normal(0, sigma)
        return self.repair_solution(mutated)

    def repair_solution(self, individual):
        return [max(b[0], min(val, b[1])) for val, b in zip(individual, self.bounds_list)]

    def run(self, generations=50):
        population = self.initialize_population()
        best_overall_solution = None
        best_overall_score = float('inf')
        initial_best_solution = None
        history = []
        
        print(f"Start GA na {generations} generacji...")
        for gen in range(generations):
            scores = [self.evaluate_solution(ind) for ind in population]
            gen_min = min(scores)
            
            if gen == 0:
                idx = scores.index(gen_min)
                initial_best_solution = copy.deepcopy(population[idx])
            
            if gen_min < best_overall_score:
                best_overall_score = gen_min
                best_overall_solution = population[scores.index(gen_min)]
            
            history.append(best_overall_score)
            if gen % 10 == 0: print(f"Gen {gen}: Koszt = {best_overall_score:.2f}")
            
            new_pop = [best_overall_solution]
            while len(new_pop) < self.population_size:
                p1 = self.selection(population, scores)
                p2 = self.selection(population, scores)
                c1, c2 = self.crossover(p1, p2)
                new_pop.append(self.mutation(c1))
                if len(new_pop) < self.population_size: new_pop.append(self.mutation(c2))
            population = new_pop
        return best_overall_solution, initial_best_solution, history

    def visualize_result(self, best_solution, initial_solution, zn_solution, history):
        plt.style.use('bmh')
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        
        t_b, y_b = self.system.run_simulation(best_solution)
        lbl_b = f'GA (Optymalny)\nKp={best_solution[0]:.4f}, Ki={best_solution[1]:.5f}, Kd={best_solution[2]:.2f}'
        ax1.plot(t_b, y_b, color='green', linewidth=3, label=lbl_b, zorder=3)
        
        if zn_solution:
            t_zn, y_zn = self.system.run_simulation(zn_solution)
            lbl_zn = f'Ziegler-Nichols'
            ax1.plot(t_zn, y_zn, color='magenta', linewidth=2, label=lbl_zn, zorder=2)

        if initial_solution:
            t_i, y_i = self.system.run_simulation(initial_solution)
            lbl_i = f'Start (Losowy)'
            ax1.plot(t_i, y_i, color='orange', linewidth=2, alpha=0.7, label=lbl_i, zorder=1)

        ax1.axhline(y=1.0, color='red', linestyle=':')
        ax1.set_xlim(0, 4000)
        ax1.set_ylim(-0.1, 1.3)
        ax1.set_title(f"Porównanie Metod Strojenia (Gładki przebieg)")
        ax1.set_xlabel("Czas [s]")
        ax1.set_ylabel("Temperatura")
        ax1.legend(loc='lower right', fontsize='small', framealpha=0.9)
        
        ax2.plot(history, color='blue', linewidth=2)
        ax2.set_title("Postęp uczenia GA")
        ax2.set_xlabel("Generacja")
        ax2.set_ylabel("Koszt")
        ax2.set_yscale('log')
        ax2.grid(True)
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":

    bounds = {'Kp': (0.2, 0.5), 'Ki': (0.00025, 0.0015), 'Kd': (0.0, 10.0)}
    
    model = SystemModel(bounds, delay=59.7, pade_order=4)
    model.print_transfer_function(model.num, model.den, name="Obiekt Termiczny G(s)")

    zn_pid = model.get_ziegler_nichols_tuning()
    
    tuner = EvolutionaryPIDTuner(model, population_size=70, mutation_rate=0.25)
    best_pid, init_pid, history = tuner.run(generations=80)
    
    def get_metrics(pid):
        t, y = model.run_simulation(pid)
        return model.calculate_metrics(t, y)

    m_i = get_metrics(init_pid)
    m_zn = get_metrics(zn_pid)
    m_ga = get_metrics(best_pid)
    
    print("\n" + "="*85)
    print(f"{'METRYKA':<8} | {'LOSOWY':<20} | {'ZIEGLER-NICHOLS':<20} | {'GENETYCZNY':<20}")
    print("-" * 85)
    print(f"{'ISE':<8} | {m_i[0]:<20.4f} | {m_zn[0]:<20.4f} | {m_ga[0]:<20.4f}")
    print(f"{'IAE':<8} | {m_i[1]:<20.4f} | {m_zn[1]:<20.4f} | {m_ga[1]:<20.4f}")
    print(f"{'ITAE':<8} | {m_i[2]:<20.4f} | {m_zn[2]:<20.4f} | {m_ga[2]:<20.4f}")
    print("-" * 85)
    print(f"{'PID':<8} | {[round(x,5) for x in init_pid]} | {[round(float(x),5) for x in zn_pid]} | {[round(x,5) for x in best_pid]}")
    print("="*85)

    tuner.visualize_result(best_pid, init_pid, zn_pid, history)