import torch
import math
import sys
import os

# Додамо шлях для коректного імпорту
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from quantum_core.ctc_solver import DeutschCTCSolver

def main():
    print("=== TEMPORAL ANOMALY SIMULATOR ===")
    print("Initiating the Grandfather Paradox Experiment...")
    
    # Використаємо 5 кубітів, щоб показати роботу в багатовимірному просторі,
    # але лише кубіт 0 знаходиться у часовій петлі (CTC).
    num_qubits = 5
    ctc_qubits = [0]
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Backend: {device.upper()}")
    
    solver = DeutschCTCSolver(num_qubits=num_qubits, ctc_qubits=ctc_qubits, device=device)
    
    # Взаємодія у часовій петлі: кубіт намагається змінити своє власне минуле (вбити дідуся).
    # Ми застосовуємо операцію Pauli-X (логічне НІ) всередині петлі.
    def grandfather_circuit(sim):
        # Pauli-X matrix
        X_matrix = torch.tensor([
            [0.0+0j, 1.0+0j],
            [1.0+0j, 0.0+0j]
        ], dtype=torch.complex64, device=sim.device)
        
        sim.apply_1q_gate(X_matrix, target=0)
        
        # Взаємодія з нормальним "хронологічним" всесвітом (заплутування)
        sim.apply_cnot(control=0, target=1)

    print("\n[!] Attempting to violate causality. Applying NOT gate to the past state...")
    
    # Шукаємо стабільний стан
    rho_ctc = solver.compute_fixed_point(grandfather_circuit, max_iters=50, tol=1e-5)
    
    print("\n=== RESOLUTION (FIXED POINT DENSITY MATRIX) ===")
    # Виводимо матрицю (округлено для краси)
    import numpy as np
    np.set_printoptions(precision=4, suppress=True)
    print(np.round(rho_ctc.cpu().numpy(), 4))
    
    # Аналіз ймовірностей
    prob_0 = rho_ctc[0, 0].real.item()
    prob_1 = rho_ctc[1, 1].real.item()
    
    print("\n--- CAUSALITY ANALYSIS ---")
    print(f"Probability of Being Alive (|0>): {prob_0 * 100:.2f}%")
    print(f"Probability of Being Dead  (|1>): {prob_1 * 100:.2f}%")
    
    if abs(prob_0 - 0.5) < 1e-4 and abs(prob_1 - 0.5) < 1e-4:
        print("\n[SUCCESS] The Universe protected itself! Causality is maintained by forcing a 50/50 state.")
    else:
        print("\n[ERROR] Paradox unresolved. Reality has collapsed.")

if __name__ == "__main__":
    main()
