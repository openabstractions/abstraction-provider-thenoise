from dataclasses import dataclass


@dataclass
class Settings:
    device: str = "cuda"
    host: str = "127.0.0.1"
    port: int = 8000
    upscaler_dir: str = ""
    offload_device: str = ""


@dataclass
class ModelPaths:
    dit_path: str
    vae_path: str
    text_encoder_path: str
    lora_dir: str = ""


class Runtime:
    model_name = None

    def __init__(self, settings):
        self.settings = settings

    def load(self, paths):
        raise RuntimeError("the stand-in loads no model")

    def available(self):
        return []
