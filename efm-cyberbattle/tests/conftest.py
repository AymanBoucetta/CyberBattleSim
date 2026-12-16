import pytest

from efm.envs import ENV_PRESETS, make_env


@pytest.fixture(params=sorted(ENV_PRESETS))
def preset(request):
    return request.param


@pytest.fixture
def env():
    e = make_env("toyctf-small", defender="D0", max_steps=100)
    e.reset(seed=0)
    return e
