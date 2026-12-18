"""Fake runner for MOATGATE_FAKE=1: serves /v1/images/generations & /v1/images/edits without cards."""

from moatgate_runner import Runner
from moatgate_runner.fakes import build_image, fake_load


def main() -> None:
    r = Runner("minimax-h3-image", close_marker="minimax-h3-image: mesh closed (fake)")
    build_image(r, ["2048x2048", "4736x3552", "4096x4096"])
    r.on_close(lambda: r.log("closing minimax-h3-image"))
    r.run(lambda rr: fake_load(rr, open_s=0.6, load_s=1.8, warm_s=1.0, cache_s=2.5))


if __name__ == "__main__":
    main()
