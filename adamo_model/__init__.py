from adamo_model import base, embodiment, policy
from adamo_model.trainer import Trainer


def load(spec, warm=None):
    return policy.load(spec, embodiment.base_checkpoint()) if "model_weights" in spec else base.load(spec, warm)
