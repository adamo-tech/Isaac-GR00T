from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.state_action.droid_frame import compute_eef_9d
import numpy

from adamo_model import policy, trainer
from adamo_model.hosted import HostedPolicy, checkpoint_directory


class Droid(HostedPolicy):
    CHECKPOINT = "hf://nvidia/GR00T-N1.7-DROID@113eb584e6b4a0c3214483c53bce132cd0ddf5e7"
    EMBODIMENT_TAG = EmbodimentTag.OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT
    IMAGE_HEIGHT = 180
    IMAGE_WIDTH = 320
    ACTION_SIZE = 8
    refill_step_index = 15

    def state(self, state):
        return {
            "eef_9d": compute_eef_9d(state[8:14]).astype(numpy.float32),
            "gripper_position": state[7:8],
            "joint_position": state[:7],
        }

    def infer(self, observation, task, prefix=None, inference_delay=0):
        actions = self.get_action(observation, task)
        is_closed = actions["gripper_position"][0] > 0.5
        return numpy.concatenate([actions["joint_position"][0], is_closed], axis=1).astype(numpy.float32)


class Trainer(trainer.Trainer):
    base_model = "nvidia/GR00T-N1.7-DROID"

    @staticmethod
    def checkpoint():
        return checkpoint_directory(Droid.CHECKPOINT)


def load(spec, warm=None):
    is_hosted = "model_weights" not in spec and not spec.get("is_uploaded")
    return Droid.load(spec, warm) if is_hosted else policy.load(spec, Trainer.checkpoint())
