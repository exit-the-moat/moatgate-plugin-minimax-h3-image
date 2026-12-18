from pathlib import Path

import httpx


def test_manifest_valid():
    from moatgate.plugins.manifest import load_manifest

    m = load_manifest(Path(__file__).resolve().parents[2] / "moatgate.yaml")
    assert m.id == "minimax-h3-image" and m.licence.osi is False and m.licence.ai_disclosure is True
    assert m.models[0].repo == "MiniMaxAI/MiniMax-H3-Image"
    assert m.models[0].quantize is not None
    assert m.models[0].quantize.format == "bf8+bf4"
    assert [t.name for t in m.topologies] == ["1card", "2card", "4card", "4card-bf4", "4card-sparse"]


def test_image_gen_and_edit(runner):
    base, _ = runner
    r = httpx.post(
        base + "/v1/images/generations",
        json={"model": "minimax-h3-image", "prompt": "sourdough crust", "size": "2048x2048"},
        timeout=10,
    )
    assert r.status_code == 200 and r.json()["data"][0]["b64_json"]
    re = httpx.post(
        base + "/v1/images/edits",
        json={"model": "minimax-h3-image-edit", "prompt": "winter castle", "size": "4096x4096", "images_b64": []},
        timeout=10,
    )
    assert re.status_code == 200 and re.json()["data"][0]["b64_json"]
