import yaml


def test_inference_queue_covers_requested_experiments():
    with open("configs/p0c_warp_inference_queue.yaml") as f:
        methods = {method["name"]: method for method in yaml.safe_load(f)["methods"]}
    assert methods["A_noise_warp_condition"]["kind"] == "noise"
    assert methods["A_noise_warp_condition"]["condition"] == "warped"
    assert methods["D_late_anchor"]["anchor_start_index"] == 8
    assert {methods[name]["controllora_scale"] for name in ("E_lora25", "E_lora50", "E_lora75")} == {
        0.25, 0.50, 0.75
    }
