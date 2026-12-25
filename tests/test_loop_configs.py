import mjepa
import pytest
import yaml

from scripts.loop_diagnostics import CASES, configuration


@pytest.mark.parametrize("recipe", ["d", "f"])
def test_matched_configs(recipe):
    baseline = yaml.full_load(configuration(recipe, "a"))
    assert isinstance(baseline["jepa"], mjepa.JEPAConfig)
    for name, (depth, core, passes, policy) in CASES.items():
        cfg = yaml.full_load(configuration(recipe, name))
        block = cfg["backbone"]
        assert (block.depth, block.recurrent_blocks, block.recurrent_iterations) == (depth, core, passes)
        assert block.specialize_global_token_qkv_blocks == 4
        assert cfg["jepa"].student_iterations == policy
        assert cfg["optimizer"] == baseline["optimizer"]
        assert cfg["trainer"] == baseline["trainer"]
        assert block.attention_init == baseline["backbone"].attention_init
        assert cfg["jepa"].predictor_depth == baseline["jepa"].predictor_depth
