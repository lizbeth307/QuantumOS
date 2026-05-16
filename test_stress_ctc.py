import torch
import math
import sys
import os
import time

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from quantum_core.ctc_solver import DeutschCTCSolver

def train_spsa_stress(num_qubits=28, epochs=100):
    print("=" * 60)
    print("=== HIGH-DIMENSIONAL RETROCAUSAL STRESS TEST ===")
    print(f"Universe Size: {num_qubits} Qubits")
    print(f"Total Quantum States: 2^{num_qubits} ({1 << num_qubits:,} dimensions)")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Hardware Acceleration: {device.upper()}")
    
    # 2 кубіти в часовій петлі, інші 26 кубітів - це середовище, яке вносить хаос
    ctc_qubits = [0, 1]
    
    print("[*] Allocating Quantum VRAM Heaps... (This may take a moment)")
    solver = DeutschCTCSolver(num_qubits=num_qubits, ctc_qubits=ctc_qubits, device=device)
    
    # ШІ матиме 10 параметрів (квантових кутів обертання)
    params = torch.rand(10, device=device) * 2 * math.pi
    
    def evaluate_circuit(p):
        def circuit_fn(sim):
            # 1. Взаємодія всередині самої петлі часу
            sim.apply_ry(p[0], 0)
            sim.apply_ry(p[1], 1)
            sim.apply_cnot(control=0, target=1)
            
            # 2. Відкриваємо петлю: заплутуємо її з макро-світом
            sim.apply_ry(p[2], 2)
            sim.apply_cnot(control=1, target=2)
            
            # 3. ГЕНЕРАТОР ХАОСУ: Каскад заплутувань через весь вектор
            # Цей цикл змусить систему обмінюватися гігабайтами даних між відеокартою і процесором
            for q in range(2, 18):
                sim.apply_ry(p[3] / (q+1), q)
                sim.apply_cnot(control=q, target=q+1)
                
            # 4. Цільовий кубіт знаходиться на самому кінці пам'яті (27 індекс)
            sim.apply_ry(p[4], 27)
            sim.apply_cnot(control=15, target=27)
            
            # 5. Спроба макро-світу вплинути назад на петлю часу
            sim.apply_rz(p[5], 27)
            sim.apply_cnot(control=27, target=0)
            
            # 6. Фінальні корекції ШІ для стабілізації петлі
            sim.apply_rx(p[6], 0)
            sim.apply_rx(p[7], 1)
            
        # Математичне згортання Всесвіту: пошук стабільності (Fixed Point)
        # Tol=1e-2 щоб не чекати вічність на ідеальну точність в такому хаосі
        rho_ctc = solver.compute_fixed_point(circuit_fn, max_iters=10, tol=1e-2)
        
        # Повторний прогін для вимірювання ймовірності на макро-кубіті 27
        evals, evecs = solver.set_density_matrix_for_ctc(rho_ctc)
        prob_q27_is_1 = 0.0
        dim = 1 << len(solver.ctc_qubits)
        
        for k in range(dim):
            prob = evals[k].item()
            if prob < 1e-6: continue
            
            solver.reset_state()
            chunk0 = solver.sim.chunks[0].to(solver.device, non_blocking=True)
            chunk0[:dim] = evecs[:, k]
            solver.sim.chunks[0].copy_(chunk0, non_blocking=True)
            
            circuit_fn(solver.sim)
            
            # Зчитуємо стан Кубіта 27 (найбільш віддаленого в пам'яті)
            expvals = solver.sim.expval_z()
            p1 = (1.0 - expvals[27].item()) / 2.0
            prob_q27_is_1 += prob * p1
            
        return prob_q27_is_1

    print("[*] Initiating Deep Tensor SPSA Loop.")
    print(">>> OPEN TASK MANAGER NOW. WATCH GPU 3D AND CPU SPIKE <<< \n")
    
    c = 0.15
    a = 0.3
    
    for epoch in range(epochs):
        t0 = time.time()
        
        delta = (torch.randint(0, 2, (10,), device=device) * 2 - 1).float()
        
        # Обчислюємо 2 відхилення (конкретне навантаження!)
        loss_plus = 1.0 - evaluate_circuit(params + c * delta)
        loss_minus = 1.0 - evaluate_circuit(params - c * delta)
        
        g = (loss_plus - loss_minus) / (2 * c) * delta
        params = params - a * g
        
        # Фінальна оцінка
        current_loss = 1.0 - evaluate_circuit(params)
        
        t1 = time.time()
        
        print(f"Epoch {epoch:03d} | Loss (Хаос): {current_loss:.4f} | Prob(|1>) at Macro-Edge: {(1.0 - current_loss)*100:.2f}% | Step Time: {t1-t0:.2f}s")
        
        if current_loss < 0.05:
            print("\n[SUCCESS] AI bypassed the chaotic environment and resolved the Macro-Universe Time Loop!")
            break

if __name__ == "__main__":
    train_spsa_stress()
