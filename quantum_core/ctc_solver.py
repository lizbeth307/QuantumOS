import torch
import torch.nn as nn
from .chunked_simulator import PyTorchChunkedSimulator

class DeutschCTCSolver:
    """
    Solves for the Fixed Point density matrix of a Closed Timelike Curve (CTC)
    based on David Deutsch's kinematic consistency condition:
    rho_CTC = Tr_A [ U (rho_A \otimes rho_CTC) U^\dagger ]
    """
    def __init__(self, num_qubits, ctc_qubits, device='cuda'):
        self.num_qubits = num_qubits
        self.ctc_qubits = ctc_qubits
        self.device = device
        
        # Initialize the 30-qubit chunked simulator
        # For CTC, we map ctc_qubits to the lowest indices (0, 1, ...) for blazing fast partial traces.
        self.sim = PyTorchChunkedSimulator(num_qubits, chunk_bits=min(24, num_qubits), device=device)
        
    def reset_state(self):
        """Resets the simulator back to |0...0>"""
        for i in range(self.sim.num_chunks):
            self.sim.chunks[i].zero_()
        self.sim.chunks[0][0] = 1.0 + 0.0j
        
    def set_density_matrix_for_ctc(self, rho_ctc):
        """
        Since our simulator natively uses pure statevectors, we simulate the 
        mixed state `rho_ctc` using an ensemble approach (Eigen-decomposition).
        We return the probabilities (eigenvalues) and pure states (eigenvectors).
        """
        evals, evecs = torch.linalg.eigh(rho_ctc)
        return evals.real, evecs

    def compute_fixed_point(self, circuit_fn, max_iters=50, tol=1e-5):
        """
        Iteratively solves for the CTC fixed point density matrix.
        circuit_fn: A function that takes `sim` and applies the unitary U.
        """
        dim = 1 << len(self.ctc_qubits)
        # Initialize rho_ctc as maximally mixed state (infinite temperature)
        rho_ctc = torch.eye(dim, dtype=torch.complex64, device=self.device) / dim
        
        for iteration in range(max_iters):
            evals, evecs = self.set_density_matrix_for_ctc(rho_ctc)
            rho_out = torch.zeros((dim, dim), dtype=torch.complex64, device=self.device)
            
            # Run the circuit for each pure state in the ensemble
            for k in range(dim):
                prob = evals[k].item()
                if prob < 1e-7: # Skip impossible states
                    continue
                    
                pure_state = evecs[:, k]
                
                # 1. Reset simulator to |0...0>
                self.reset_state()
                
                # 2. Inject pure state into the CTC qubits (assumed to be lowest bits)
                chunk0 = self.sim.chunks[0].to(self.device, non_blocking=True)
                chunk0[:dim] = pure_state
                self.sim.chunks[0].copy_(chunk0, non_blocking=True)
                
                # 3. Apply the unitary evolution (The Time Loop interaction U)
                circuit_fn(self.sim)
                
                # 4. Trace out the chronology qubits (System A) to get new CTC state
                rho_k = self.sim.partial_trace(self.ctc_qubits)
                
                # Add to ensemble output
                rho_out += prob * rho_k
            
            # Check convergence (Frobenius norm or Trace distance)
            diff = torch.norm(rho_out - rho_ctc).item()
            rho_ctc = rho_out
            
            if diff < tol:
                print(f"[CTC Solver] Temporal Paradox Resolved at Iteration {iteration} (diff={diff:.6e})")
                break
                
        return rho_ctc
