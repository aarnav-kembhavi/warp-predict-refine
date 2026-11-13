import yaml


def test_warp_queue_contains_distinct_anchor_strengths():
    with open("configs/p0c_warp_queue.yaml") as f:
        methods = yaml.safe_load(f)["methods"]
    strengths = {
        method["anchor_strength"]
        for method in methods
        if "anchor_strength" in method
    }
    assert strengths == {0.25, 0.5, 0.75}


def test_noisy_latent_warp_config_uses_latent_noisy_mode():
    with open("configs/p0c_noisy_latent_warp.yaml") as f:
        methods = yaml.safe_load(f)["methods"]
    method = next(method for method in methods if method["name"] == "B2_N4_noisy_latent")
    assert method["mode"] == "latent_noisy"


def test_keyframe_config_contains_periodic_refresh_sweep():
    with open("configs/p0c_keyframe_sweep.yaml") as f:
        methods = yaml.safe_load(f)["methods"]
    intervals = {
        method["keyframe_interval"]
        for method in methods
        if "keyframe_interval" in method
    }
    assert intervals == {5, 10, 20}
