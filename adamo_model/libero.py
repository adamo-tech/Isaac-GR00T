from gr00t.data.embodiment_tags import EmbodimentTag
import numpy
from runtime.embodiment import action_parts, state_parts

from adamo_model import policy, trainer
from adamo_model.hosted import HostedPolicy, checkpoint_directory


POSE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


class Libero(HostedPolicy):
    CHECKPOINT = "hf://nvidia/GR00T-N1.7-LIBERO@658540327860f93dd2cb9c1ed3e3b10fb792a0eb/libero_10"
    EMBODIMENT_TAG = EmbodimentTag.LIBERO_PANDA
    IMAGE_HEIGHT = 256
    IMAGE_WIDTH = 256
    ACTION_SIZE = 7
    refill_step_index = 8

    def state(self, state):
        return {**{key: state[index : index + 1] for index, key in enumerate(POSE_KEYS)}, "gripper": state[6:8]}

    def action_prefix(self, prefix):
        return {**{key: prefix[:, index : index + 1] for index, key in enumerate(POSE_KEYS)}, "gripper": (1 - prefix[:, 6:]) / 2}

    def infer(self, observation, task, prefix=None, inference_delay=0, real_time_chunking=True):
        action_prefix = None if prefix is None or not real_time_chunking else self.action_prefix(prefix)
        actions = self.get_action(observation, task, action_prefix, inference_delay)
        gripper = -numpy.sign(2 * actions["gripper"][0] - 1)
        return numpy.concatenate([*[actions[key][0] for key in POSE_KEYS], gripper], axis=1).astype(numpy.float32)


def kind_sizes(parts):
    return [(part["kind"], part["size"]) for part in parts]


class Trainer(trainer.Trainer):
    base_model = "nvidia/GR00T-N1.7-LIBERO"

    @staticmethod
    def checkpoint():
        return checkpoint_directory(Libero.CHECKPOINT)

    def pretrained_start(self):
        if kind_sizes(state_parts(self.parts)) == [("controls", 6), ("gripper", 2)] and kind_sizes(action_parts(self.parts)) == [("controls", 6), ("gripper", 1)]:
            return "libero_sim", list(range(8)), list(range(7))

        return super().pretrained_start()


def load(spec, warm=None):
    is_hosted = "model_weights" not in spec and not spec.get("is_uploaded")
    return Libero.load(spec, warm) if is_hosted else policy.load(spec, Trainer.checkpoint())
