"""
Demo: In cross-entropy loss, spreading probability beats confident wrong predictions.
"""
import numpy as np
import matplotlib.pyplot as plt

V = 100  # vocab size

# Confidence in a WRONG token (0 to 0.99)
conf_wrong = np.linspace(0.01, 0.99, 100)

# Probability left for correct token when confident in wrong answer
# (remaining mass spread uniformly over V-1 other tokens including correct)
p_correct_confident = (1 - conf_wrong) / (V - 1)

# Uniform prediction: 1/V on every token
p_correct_uniform = 1 / V

# Cross-entropy losses
loss_confident_wrong = -np.log(p_correct_confident)
loss_uniform = -np.log(p_correct_uniform)

plt.figure(figsize=(8, 5))
plt.plot(conf_wrong, loss_confident_wrong, label="Confident in wrong token", color="red")
plt.axhline(loss_uniform, label=f"Uniform (1/{V} each)", color="blue", linestyle="--")
plt.xlabel("Probability mass on wrong token")
plt.ylabel("Cross-entropy loss")
plt.title("Spreading probability beats confident wrong predictions")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("ce_spread_demo.png", dpi=150)
plt.show()

print(f"Uniform loss: {loss_uniform:.2f}")
print(f"Loss at 50% confident wrong: {-np.log((1-0.5)/(V-1)):.2f}")
print(f"Loss at 90% confident wrong: {-np.log((1-0.9)/(V-1)):.2f}")
