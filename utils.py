# small utilities (left intentionally simple)
def ensure_dirs():
    import os
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
