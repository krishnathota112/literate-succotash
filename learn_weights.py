"""Minimal zero-dependency neural-net learning loop: watch weights learn.

Task: Learn the hidden rule y = 2 * x + 1 ONLY from data examples.
No PyTorch, no NumPy — just plain math you can trace by hand.
"""

# Training data: true rule is y = 2*x + 1
data = [
    (0, 1),
    (1, 3),
    (2, 5),
    (3, 7),
    (4, 9),
]

# Start with dumb random-like weights
w = 0.0
b = 0.0
learning_rate = 0.5
epochs = 40

print(f"Start: w={w:.3f}, b={b:.3f}\n")
print("Epoch |   Loss   |    w    |    b    | Curve")
print("------+----------+---------+---------+----------------------")

for epoch in range(1, epochs + 1):
    total_loss = 0.0
    grad_w = 0.0
    grad_b = 0.0

    for x, y_true in data:
        # 1. Forward pass (prediction)
        y_pred = w * x + b

        # 2. Error & squared loss: (y_pred - y_true)^2
        error = y_pred - y_true
        total_loss += error ** 2

        # 3. Gradients (derivative of loss w.r.t. w and b — chain rule!)
        grad_w += 2 * error * x
        grad_b += 2 * error

    n = len(data)
    avg_loss = total_loss / n
    grad_w /= n
    grad_b /= n

    # 4. Gradient Descent: nudge weights opposite to the slope
    w = w - learning_rate * grad_w
    b = b - learning_rate * grad_b

    if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
        bar = "#" * min(20, int(avg_loss))
        print(f"{epoch:5d} | {avg_loss:8.4f} | {w:7.4f} | {b:7.4f} | {bar}")

print(f"\nLearned rule: y = {w:.3f} * x + {b:.3f}  (True rule: y = 2.000 * x + 1.000)")
print(f"Test on unseen x=10 -> prediction={w * 10 + b:.3f} (True=21.000)")
