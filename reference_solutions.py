"""Reference solutions for the workshop's three TODO blocks.

Reveal these with the `reveal()` helper in the notebook. Each block
is bounded by START/END markers.
"""

# === SOLUTION IG START ===
# For each selected state, build a tensor that requires gradients, then call
# Captum's ig.attribute() with the chosen action as the target.
for i, (s, a) in enumerate(zip(selected_states, selected_actions)):
    s_t = torch.as_tensor(s, dtype=torch.float32).unsqueeze(0)  # shape [1, 8]
    s_t.requires_grad_(True)
    attr = ig.attribute(
        s_t,
        baselines=baseline,
        target=int(a),
        n_steps=200,
    )
    ig_attributions[i] = attr.detach().numpy().squeeze()
# === SOLUTION IG END ===


# === SOLUTION SHAP START ===
# (a) Define a numpy-friendly prediction function. SHAP will call this with a
#     numpy array of shape [B, 8] and expects a numpy array of shape [B, 4]
#     back. We convert to torch internally, run the policy, and convert back.
def policy_probs_np(obs_np):
    obs_t = torch.as_tensor(obs_np, dtype=torch.float32)
    if obs_t.ndim == 1:
        obs_t = obs_t.unsqueeze(0)
    with torch.no_grad():
        return wrapped.probs(obs_t).numpy()

# (b) Build a background sample of 100 states from the pool. The background
#     defines what "remove this feature" means: it gets replaced with the
#     marginal distribution over the background.
bg_idx = rng.choice(len(X_pool), size=100, replace=False)
background = X_pool[bg_idx]

# (c, d) Build the explainer and compute SHAP values. nsamples=400 controls
#        how many coalitions of features KernelSHAP samples per state; more
#        samples = more accurate but slower.
explainer = shap.KernelExplainer(policy_probs_np, background)
shap_values_raw = explainer.shap_values(selected_states, nsamples=400)
# === SOLUTION SHAP END ===


# === SOLUTION TREE START ===
# TreeExplainer is exact and very fast for tree models.
tree_explainer = shap.TreeExplainer(tree)
tree_shap_raw = tree_explainer.shap_values(selected_states)

# TreeSHAP returns a value for every (state, feature, action) triple. Take the
# slice for the action the policy actually chose, so the comparison with IG and
# KernelSHAP works. Same line as the one given in the SHAP block.
tree_shap_for_chosen = np.array([
    tree_shap_arr[i, :, selected_actions[i]] for i in range(len(selected_actions))
])
# === SOLUTION TREE END ===
