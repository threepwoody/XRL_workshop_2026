# Understanding a Lunar Lander: Hands-on Explainable RL

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/threepwoody/XRL_workshop_2026/blob/main/workshop_notebook.ipynb)

Integrated Gradients, Shapley values, and decision-tree distillation applied to a
pretrained PPO agent on `LunarLander-v3`.

## Colab (recommended)

Click the badge, sign in to a Google account, run the cells from the top.

## Local

```
git clone https://github.com/threepwoody/XRL_workshop_2026.git
cd XRL_workshop_2026
python -m venv xrl
xrl\Scripts\activate       # Windows
source xrl/bin/activate    # macOS / Linux
pip install notebook
jupyter notebook
```

Open `workshop_notebook.ipynb` and run the cells from the top. The first cell installs
everything else.

- Python 3.10–3.13.
- On Linux, first uncomment and run the CPU-only PyTorch line in the first cell.
- Not PyCharm: its Jupyter markdown cells blank out when code cells run.
