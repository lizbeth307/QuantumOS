import torch
import math
import sys
import os

# Додамо шлях для коректного імпорту
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from quantum_core.ctc_solver import DeutschCTCSolver

def evaluate_circuit(params, solver):
    """
    Виконує параметризоване квантове коло, розв'язує Fixed Point CTC,
    і повертає ймовірність того, що "нормальний" кубіт (хронологічний) 
    перейшов у стан |1> завдяки взаємодії з часовою петлею.
    """
    def circuit_fn(sim):
        # Кубіт 0 = CTC (Часова петля), Кубіт 1 = CR (Звичайний час)
        sim.apply_ry(params[0], 0)
        sim.apply_ry(params[1], 1)
        sim.apply_cnot(control=1, target=0)
        sim.apply_rz(params[2], 0)
        sim.apply_rz(params[3], 1)
        sim.apply_cnot(control=0, target=1)
        sim.apply_rx(params[4], 0)
        sim.apply_rx(params[5], 1)
        
    # Знаходимо математичний розв'язок парадоксу (Fixed Point)
    rho_ctc = solver.compute_fixed_point(circuit_fn, max_iters=20, tol=1e-4)
    
    # Запускаємо коло востаннє із знайденим стабільним станом,
    # щоб виміряти результат на Кубіті 1.
    evals, evecs = solver.set_density_matrix_for_ctc(rho_ctc)
    
    prob_q1_is_1 = 0.0
    dim = 1 << len(solver.ctc_qubits)
    
    for k in range(dim):
        prob = evals[k].item()
        if prob < 1e-6: continue
        
        solver.reset_state()
        chunk0 = solver.sim.chunks[0].to(solver.device, non_blocking=True)
        chunk0[:dim] = evecs[:, k]
        solver.sim.chunks[0].copy_(chunk0, non_blocking=True)
        
        circuit_fn(solver.sim)
        
        # Обчислюємо ймовірність стану |1> через Z-очікування
        expvals = solver.sim.expval_z()
        p1 = (1.0 - expvals[1].item()) / 2.0
        prob_q1_is_1 += prob * p1
        
    return prob_q1_is_1

def train_spsa(epochs=150):
    print("=== AI RETROCAUSAL OPTIMIZER (SPSA ENGINE) ===")
    print("Objective: Force the Chronological qubit to 100% |1> via time loop manipulation.\n")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    solver = DeutschCTCSolver(num_qubits=2, ctc_qubits=[0], device=device)
    
    # ШІ починає з абсолютно випадкових 6 параметрів (квантовий хаос)
    params = torch.rand(6, device=device) * 2 * math.pi
    
    # Гіперпараметри SPSA (градієнтний спуск без похідних)
    c = 0.1  # Розмір розвідки (perturbation)
    a = 0.2  # Швидкість навчання (learning rate)
    
    for epoch in range(epochs):
        # Генеруємо вектор випадкових збурень (+1 або -1)
        delta = (torch.randint(0, 2, (6,), device=device) * 2 - 1).float()
        
        # Робимо мікро-кроки в двох напрямках
        params_plus = params + c * delta
        params_minus = params - c * delta
        
        # Цільова функція: Втрата = 1.0 - Ймовірність(|1>)
        loss_plus = 1.0 - evaluate_circuit(params_plus, solver)
        loss_minus = 1.0 - evaluate_circuit(params_minus, solver)
        
        # Оцінка градієнта по всьому багатовимірному ландшафту
        g = (loss_plus - loss_minus) / (2 * c) * delta
        
        # Оновлення ваг ШІ
        params = params - a * g
        
        current_loss = 1.0 - evaluate_circuit(params, solver)
        
        if epoch % 5 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch:03d} | Loss: {current_loss:.6f} | Probability(|1>): {(1.0 - current_loss)*100:.2f}%")
            
        if current_loss < 1e-3:
            print("\n[SUCCESS] AI has successfully synthesized a perfect retrocausal channel!")
            print(f"Optimized Quantum Gate Angles: \n{params.cpu().numpy()}")
            break

if __name__ == "__main__":
    train_spsa()
