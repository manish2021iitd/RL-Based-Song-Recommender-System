# Reinforcement Learning Based Song Recommendation System (Demo)

This is a compact end-to-end project demonstrating a reinforcement-learning-based
song recommender using a Deep Q-Network (DQN) with a synthetic environment.

**Contents**
- `data/generate_synthetic.py` - generate synthetic users and songs
- `src/env.py` - a simple RL environment simulating user-song interactions
- `src/agent.py` - DQN agent implementation (PyTorch)
- `train.py` - training script
- `evaluate.py` - evaluation script and simple metrics
- `app/ui_streamlit.py` - Streamlit demo UI to try the trained agent interactively
- `requirements.txt` - Python dependencies
- `notebooks/` - optional notebook (starter)

**How to run**
1. Create a virtualenv and install dependencies:
   ```
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Generate synthetic data (optional):
   ```
   python data/generate_synthetic.py
   ```
3. Train the agent (will run a small quick training loop by default):
   ```
   python train.py
   ```
4. Evaluate:
   ```
   python evaluate.py
   ```
5. Run the Streamlit demo:
   ```
   streamlit run app/ui_streamlit.py
   ```

This project is intentionally compact so it runs quickly on CPU for demo purposes.
