import pathlib
import tempfile

from gr00t.policy.gr00t_policy import Gr00tPolicy
from runtime import model_storage
import torch

from adamo_model import policy
from adamo_model.embodiment import letterbox


CHECKPOINT_CHECKSUMS = {
    "hf://nvidia/GR00T-N1.7-DROID@113eb584e6b4a0c3214483c53bce132cd0ddf5e7": {
        "config.json": "873097e912319b81886eb5cde7d55338d6d6b1b8b52508d99755af711f10c513",
        "embodiment_id.json": "0eee244207760b20daa1d4d0785a9a3276d06f438a445a4abe55f877738192ac",
        "model-00001-of-00002.safetensors": "525b7d1d2b4bfcdf38f35e7308e150a0e2f1e45352629f254d52c8aeeb3e3d47",
        "model-00002-of-00002.safetensors": "95613ad11fee0a45846c16d236cf869bcb553697ad40bf8d3de1d6e5b5eccf3c",
        "model.safetensors.index.json": "1a3cac2c16c63601c5b1b4c0475c409353c615425ca0aa664d41e77636eef5d5",
        "processor_config.json": "d0af1e27a231761f64c7ab49d3ef9f881a17dd217ec1b2ca12e07ebde0825a8c",
        "statistics.json": "e2b628bb8d4229d2a363de707355afd62ce0f68302c73fead6af146b543abbf7",
    },
    "hf://nvidia/GR00T-N1.7-LIBERO@658540327860f93dd2cb9c1ed3e3b10fb792a0eb/libero_10": {
        "config.json": "3359a3ac1707ccb71b8b6488fd7074a8f0d2dea2bd5cdb2f86f353c9afa36cd7",
        "embodiment_id.json": "68619f60fb00f0e4121ddfbcd864ba9e48070ac7f5286d013779daaa6350fa6e",
        "model-00001-of-00002.safetensors": "13f6f10d2ee79e37991876113c5cec63a7372c59704df5913ca76356f446b4b9",
        "model-00002-of-00002.safetensors": "c05d01dae8765e9cb38768ae49d50ab94a5db8a150522d86c8cbf127f68f1bbe",
        "model.safetensors.index.json": "1a3cac2c16c63601c5b1b4c0475c409353c615425ca0aa664d41e77636eef5d5",
        "processor_config.json": "bc25c5b4c879c042be4591069cdcbda533c452537b1d85334510671577b48036",
        "statistics.json": "a22736e124460041b4d875ffb70d7ea7d1b17945e4f311808efbaaac09932064",
    },
}


def checkpoint_directory(uri):
    directory = pathlib.Path(tempfile.mkdtemp())
    for name, checksum in CHECKPOINT_CHECKSUMS[uri].items():
        (directory / name).symlink_to(model_storage.fetch(f"{uri}/{name}", checksum) / name)
    return directory


def check_camera_count(modality_config, mapping):
    camera_count = len(modality_config["video"].modality_keys)
    if len(mapping["images"]) != camera_count:
        raise ValueError(f"This model takes {camera_count} images, and its mapping has {len(mapping['images'])}.")


class HostedPolicy:
    def __init__(self, fast, mapping):
        self.fast = fast
        self.mapping = mapping
        self.action_sizes = [self.ACTION_SIZE] if len(mapping["action"]) == 1 else None
        self.language_key = fast.mc["language"].modality_keys[0]
        self.image_keys = dict(zip(fast.mc["video"].modality_keys, mapping["images"]))

    def get_action(self, observation, task, action_prefix=None, inference_delay=0):
        gr00t_observation = {
            "video": {
                name: torch.stack([letterbox(tick["images"][key], self.IMAGE_HEIGHT, self.IMAGE_WIDTH) for tick in self.video_ticks(observation)])[None]
                for name, key in self.image_keys.items()
            },
            "state": {name: values[None, None] for name, values in self.state(observation["state"]).items()},
            "language": {self.language_key: [[task]]},
        }
        return self.fast.get_action(gr00t_observation, action_prefix, inference_delay)

    def video_ticks(self, observation):
        return [observation]

    @staticmethod
    def model_directory(spec):
        return checkpoint_directory(spec["checkpoint"])

    @classmethod
    def load(cls, spec, warm=None):
        mapping = spec["mapping"]

        if warm is not None:
            check_camera_count(warm.fast.mc, mapping)
            warm.fast.gen.manual_seed(0)
            return cls(warm.fast, mapping)

        model_directory = cls.model_directory(spec)
        gr00t_policy = Gr00tPolicy(cls.EMBODIMENT_TAG, str(model_directory), device="cuda:0")
        check_camera_count(gr00t_policy.get_modality_config(), mapping)
        fast = policy.fast_policy(gr00t_policy, model_directory, spec["base_model"], cls.IMAGE_HEIGHT, cls.IMAGE_WIDTH)
        return cls(fast, mapping)
