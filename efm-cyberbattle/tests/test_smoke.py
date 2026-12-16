import pytest

from efm.smoke import run


@pytest.mark.slow
def test_maskable_ppo_trains_without_error():
    result = run(timesteps=512)
    assert result["eval_steps"] > 0
