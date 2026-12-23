"""Adapter slot for team model 5."""
# Placeholder reason for the not-yet-supplied model 5 artifacts.
REASON = "Model 5 artifacts and inference instructions have not been supplied."

# Fail loudly until model 5 is implemented.
def load_model():
    raise RuntimeError(REASON)

# Fail loudly until model 5 is implemented.
def predict(image, model):
    raise RuntimeError(REASON)
