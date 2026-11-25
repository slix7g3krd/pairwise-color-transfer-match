import pytest
import imaging.color_transfer_match as mod

CASES = [
    ("stats_per_region", (1,)),
    ("chroma_clamp", (1,)),
    ("resample_before_stats", (1,)),
    ("batch_shared_params", (1,)),
    ("write_back_depth", (1,)),
    ("delta_e_check", (1,)),
    ("load", (1,)),
    ("match", (1,)),
    ("apply", (1,)),
    ("export", (1,)),
    ("validate_transfer", (1,)),
    ("metrics", (1,)),
    ("audit", (1,)),
    ("fallback", (1,)),
    ("determinism", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
