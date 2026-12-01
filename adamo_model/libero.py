from gr00t.data.embodiment_tags import EmbodimentTag
import numpy

from adamo_model.hosted import HostedPolicy


POSE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


class Libero(HostedPolicy):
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


load = Libero.load
