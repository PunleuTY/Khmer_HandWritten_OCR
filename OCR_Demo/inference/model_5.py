"""Adapter slot for team model 5."""
REASON = "Model 5 artifacts and inference instructions have not been supplied."

def load_model():
    raise RuntimeError(REASON)

def predict(image, model):
    raise RuntimeError(REASON)
