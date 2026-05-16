import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import os

print("=== QUANTUM DATA EXTRACTION ===")
print("Analyzing temporal logs and extracting mathematical limits...\n")

# Точні дані з нашого 4.5-годинного логу
epochs = np.array([0, 1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 43, 44, 45, 46, 96, 97, 98, 99])
probs = np.array([51.54, 52.04, 52.54, 54.43, 54.84, 54.99, 55.56, 55.66, 55.98, 56.04, 56.54, 57.00, 57.30, 57.31, 68.35, 68.63, 68.63, 68.83, 69.60, 69.60, 69.60, 69.60])

# Функція для математичної апроксимації (експоненційне наближення до межі)
# Це класичний закон збереження: P(x) = Limit - A * e^(-kx)
def asymptotic_bound(x, L, A, k):
    return L - A * np.exp(-k * x)

# Використовуємо Scipy для витягування формули (Curve Fitting)
# p0 - це наші початкові припущення для оптимізатора
popt, _ = curve_fit(asymptotic_bound, epochs, probs, p0=[70.0, 18.0, 0.05])
L, A, k = popt

print("=== ЕМПІРИЧНА ФОРМУЛА ЗДОБУТА ===")
print(f"Фундаментальна межа (L): {L:.2f}%")
print(f"Початкове відхилення (A): {A:.2f}%")
print(f"Коефіцієнт темпорального опору (k): {k:.4f}")
print(f"\n[Формула пропускної здатності CTC]:")
print(f"P(epoch) = {L:.2f} - {A:.2f} * e^(-{k:.4f} * epoch)")

# Побудова кіберпанк-графіка
plt.style.use('dark_background')
plt.figure(figsize=(11, 6))

# Малюємо наші реальні точки з логів
plt.scatter(epochs, probs, color='#00ffcc', s=60, label='Empirical Data (Quantum SPSA Output)', zorder=5)

# Малюємо згладжену лінію формули, яку ми витягли
x_smooth = np.linspace(0, 100, 500)
y_smooth = asymptotic_bound(x_smooth, L, A, k)
plt.plot(x_smooth, y_smooth, color='#ff00ff', linestyle='--', linewidth=2, 
         label=f'Mathematical Fit:\n$P(x) = {L:.2f} - {A:.2f}e^{{{-k:.4f}x}}$')

# Малюємо непорушну межу Всесвіту (Асимптоту)
plt.axhline(y=L, color='#ff3333', linestyle=':', linewidth=2, 
            label=f'Theoretical Noise Bound (L ≈ {L:.2f}%)')

# Оформлення
plt.title('CTC Retrocausal Channel Capacity Optimization (28-Qubit Environment)', fontsize=15, color='#00ffcc', pad=15)
plt.xlabel('AI Optimization Epochs (Time Evolution)', fontsize=12)
plt.ylabel('Signal Survival Probability P(|1>) [%]', fontsize=12)
plt.grid(True, alpha=0.15)
plt.legend(loc='lower right', fontsize=11, framealpha=0.8)
plt.tight_layout()

# Збереження та відкриття
output_path = 'ctc_bound_plot.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\nГрафік успішно згенеровано та збережено як: {output_path}")

try:
    os.startfile(output_path)
except Exception:
    pass
