import yaml


def test_vae_start_config_compares_sample_and_mean():
    with open("configs/p0c_warp_vae_start.yaml") as f:
        methods = {m["name"]: m for m in yaml.safe_load(f)["methods"]}
    assert methods["B2_N4_sampled"].get("deterministic_start", False) is False
    assert methods["B2_N4_mean"]["deterministic_start"] is True
    assert methods["B2_N6_mean"]["deterministic_start"] is True
