import argparse


def build_parser():
    parser = argparse.ArgumentParser(prog="thenoise")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve")
    for flag in ("--dit", "--vae", "--text-encoder", "--lora-dir", "--upscaler-dir", "--offload-device"):
        serve.add_argument(flag, default="")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--device", default="cuda")
    return parser
