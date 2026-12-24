"""Adapter slot for team model 6."""
REASON = "Model 6 artifacts and inference instructions have not been supplied."

def load_model():
    raise RuntimeError(REASON)

def predict(image, model):
    raise RuntimeError(REASON)
