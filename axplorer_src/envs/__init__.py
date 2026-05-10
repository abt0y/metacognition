from axplorer_src.envs.cycle import SquareEnvironment
from axplorer_src.envs.isosceles import IsoscelesEnvironment
from axplorer_src.envs.sphere import SphereEnvironment

ENVS = {"square": SquareEnvironment, "isosceles": IsoscelesEnvironment, "sphere": SphereEnvironment}


def build_env(params):
    """
    Build environment.
    """
    env = ENVS[params.env_name](params)
    return env
