from adamo_model import embodiment
from adamo_model.droid import Droid


class Base(Droid):
    history_length = 15

    def video_ticks(self, observation):
        return [[*observation["history"], observation][0], observation]

    @staticmethod
    def model_directory(spec):
        return embodiment.base_checkpoint()


load = Base.load
