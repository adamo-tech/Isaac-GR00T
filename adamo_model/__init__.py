from adamo_model import base, embodiment, policy
from adamo_model.trainer import Trainer


def load(spec, warm=None):
    is_hosted = "model_weights" not in spec and not spec.get("is_uploaded")
    return base.load(spec, warm) if is_hosted else policy.load(spec, embodiment.base_checkpoint())
