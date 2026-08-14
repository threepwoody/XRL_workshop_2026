"""Reference solutions for the workshop's three TODO blocks.

Reveal these with the `reveal()` helper in the notebook. Each block
is bounded by START/END markers.
"""

# === SOLUTION IG START ===
# Approximate the path integral by a sum: at each interpolation coefficient
# alpha, differentiate the logit of the chosen action with respect to the input.
# Then average the gradients and multiply by the difference between baseline and state.
def integrated_gradients(state, action, baseline, n_steps=64):
    """IG attributions for one state (numpy array, shape (8,)) and one action (int)."""
    state = torch.as_tensor(state, dtype=torch.float32)
    alphas = (torch.arange(n_steps, dtype=torch.float32) + 0.5) / n_steps
    grads = []
    for alpha in alphas:
        x = (baseline + alpha * (state - baseline)).requires_grad_(True)
        logit = wrapped.logits(x)[0, action]
        grads.append(torch.autograd.grad(logit, x)[0][0])
    avg_grad = torch.stack(grads).mean(0)
    return ((state - baseline)[0] * avg_grad).detach().numpy()
# === SOLUTION IG END ===


# === SOLUTION SHAP START ===
# For each feature i, sum over all subsets S of the other features, weighting
# each marginal contribution v(S + {i}) - v(S) by |S|! (n-|S|-1)! / n!.
def exact_shapley(state, action):
    """Exact Shapley value of every feature."""
    phi = np.zeros(8)
    for i in range(8):
        others = [j for j in range(8) if j != i]
        for size in range(8):
            for S in combinations(others, size):
                weight = factorial(size) * factorial(8 - size - 1) / factorial(8)
                phi[i] += weight * (coalition_value(S + (i,), state, action)
                                    - coalition_value(S, state, action))
    return phi
# === SOLUTION SHAP END ===


# === SOLUTION TREE START ===
# Fit one tree per depth. Deeper trees are more faithful, but bigger.
for depth in [1, 2, 4, 6, 8, 10, 12, None]:
    t = DecisionTreeClassifier(max_depth=depth, random_state=0)
    t.fit(X_pool, y_pool)
    print(f"{depth!s:>9s} {t.get_n_leaves():>7d} {t.score(X_pool, y_pool)*100:>8.1f}%")
# === SOLUTION TREE END ===
