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
