"""Isolated adapters for Ultralytics and SAM 2.1 instance segmentation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ..schema import Prompt
from .base import BackendRequestError


def empty_masks(shape):
    return np.empty((0, *shape), dtype=bool), None, np.empty(0, dtype=np.float32)


def _yolo_arrays(result, shape, selected):
    if result.masks is None or not selected.any():
        return empty_masks(shape)
    masks = result.masks.data.detach().cpu().numpy()[selected].astype(bool)
    if masks.shape[1:] != shape:
        raise RuntimeError("YOLO retina mask shape differs from the source image")
    boxes = result.boxes.xyxy.detach().cpu().numpy()[selected]
    scores = result.boxes.conf.detach().cpu().numpy()[selected]
    return masks, boxes.astype(np.float32), scores.astype(np.float32)


class Yolo26SegAdapter:
    """Use the fixed class names in the checkpoint as text filters."""

    def __init__(self, *, checkpoint: str, device: str, imgsz: int = 640):
        from ultralytics import YOLO

        self.model = YOLO(checkpoint, task="segment")
        self.device = device
        self.imgsz = imgsz
        self.image = None
        self.result = None

    def set_image(self, image_rgb: np.ndarray, depth=None) -> None:
        self.image = np.ascontiguousarray(image_rgb[:, :, ::-1])
        self.result = None

    def _predict(self):
        return self.model.predict(
            self.image, device=self.device, imgsz=self.imgsz, conf=0.001,
            retina_masks=True, verbose=False,
        )[0]

    def segment(self, prompt: Prompt):
        name = prompt.text.strip().casefold()
        classes = [key for key, value in self.model.names.items() if value.casefold() == name]
        if not classes:
            return empty_masks(self.image.shape[:2])
        if self.result is None:
            self.result = self._predict()
        class_ids = self.result.boxes.cls.detach().cpu().numpy()
        return _yolo_arrays(self.result, self.image.shape[:2], np.isin(class_ids, classes))

    def close(self) -> None:
        self.result = self.image = self.model = None


class YoloE26Adapter(Yolo26SegAdapter):
    """Build YOLOE text embeddings with a locally verified MobileCLIP2 encoder."""

    def __init__(
        self, *, checkpoint: str, text_encoder: str, device: str,
        clip_source_dir: str, imgsz: int = 640,
    ):
        # Resolve the pinned tokenizer before Ultralytics checks its optional package.
        clip_source = Path(clip_source_dir).resolve()
        if not (clip_source / "clip/bpe_simple_vocab_16e6.txt.gz").is_file():
            raise RuntimeError(f"official CLIP tokenizer not prepared at {clip_source}")
        sys.path.insert(0, str(clip_source))
        import clip  # noqa: F401
        import torch
        from ultralytics import YOLOE
        from ultralytics.nn.text_model import MobileCLIPTS

        self.model = YOLOE(checkpoint, task="segment").to(device)
        self._inference_mode = torch.inference_mode
        self.device = device
        self.imgsz = imgsz
        self.encoder = MobileCLIPTS(torch.device(device), weight=text_encoder)
        self.image = None
        self._last_prompt = None
        self.result = None

    def segment(self, prompt: Prompt):
        name = prompt.text.strip()
        if name != self._last_prompt:
            with self._inference_mode():
                model = self.model.model
                param = next(model.parameters())
                features = self.encoder.encode_text(self.encoder.tokenize([name]))
                embeddings = model.model[-1].get_tpe(features.reshape(1, 1, -1).to(param.dtype))
                self.model.set_classes([name], embeddings)
            self._last_prompt = name
            self.result = None
        if self.result is None:
            self.result = self._predict()
        selected = np.ones(len(self.result.boxes), dtype=bool)
        return _yolo_arrays(self.result, self.image.shape[:2], selected)

    def close(self) -> None:
        self.encoder = None
        super().close()


class Sam2Adapter:
    """Use the official single-image SAM 2 predictor with a pinned local config."""

    def __init__(self, *, checkpoint: str, model_config: str, device: str, source_dir: str):
        import torch
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        source = Path(source_dir).resolve()
        if not (source / "sam2/sam2_image_predictor.py").is_file():
            raise RuntimeError(f"official SAM2 source not prepared at {source}")
        sys.path.insert(0, str(source))
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        config = Path(model_config)
        # SAM2's package initializes Hydra. Compose the configured local YAML instead.
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=str(config.parent), version_base="1.2"):
            cfg = compose(config_name=config.name, overrides=[
                "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
                "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
                "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
            ])
            OmegaConf.resolve(cfg)
            model = instantiate(cfg.model, _recursive_=True)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        self.predictor = SAM2ImagePredictor(model.to(device).eval())
        self.device = device
        self.image = None

    def set_image(self, image_rgb: np.ndarray, depth=None) -> None:
        self.image = image_rgb
        self.predictor.set_image(image_rgb)

    def segment(self, prompt: Prompt):
        height, width = self.image.shape[:2]
        if prompt.type == "point":
            u, v = prompt.point
            if not 0 <= u < width or not 0 <= v < height:
                raise BackendRequestError("point must be inside its source image")
            arguments = {
                "point_coords": np.asarray([[u, v]], dtype=np.float32),
                "point_labels": np.asarray([int(prompt.label)], dtype=np.int32),
                "multimask_output": True,
            }
        elif prompt.type == "box":
            if not prompt.label:
                raise BackendRequestError("SAM 2.1 accepts only positive box prompts")
            cx, cy, bw, bh = prompt.box
            arguments = {
                "box": np.clip(
                    [(cx - bw / 2) * width, (cy - bh / 2) * height,
                     (cx + bw / 2) * width, (cy + bh / 2) * height],
                    [0, 0, 0, 0], [width, height, width, height],
                ),
                "multimask_output": False,
            }
        else:
            raise BackendRequestError("SAM 2.1 expects a point or box prompt")
        masks, scores, _ = self.predictor.predict(**arguments)
        return masks.astype(bool), None, np.clip(scores, 0, 1).astype(np.float32)

    def close(self) -> None:
        self.predictor = self.image = None


class GroundedSam2Adapter(Sam2Adapter):
    """Use Grounding DINO on text then segment the detected boxes with SAM 2."""

    def __init__(self, *, detector_checkpoint: str, **sam_options):
        from transformers import AutoConfig, AutoModelForZeroShotObjectDetection, AutoProcessor

        super().__init__(**sam_options)
        snapshot = str(Path(detector_checkpoint).parent)
        detector_config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
        self.processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            detector_checkpoint, config=detector_config, local_files_only=True, use_safetensors=True,
        ).to(self.device).eval()

    def segment(self, prompt: Prompt):
        import torch

        shape = self.image.shape[:2]
        text = prompt.text.strip().lower().rstrip(".") + "."
        # The processor uses BLIP-style image conversion and will select the channel axis.
        # A PIL image makes that axis unambiguous for images with a three-pixel dimension.
        from PIL import Image

        inputs = self.processor(images=Image.fromarray(self.image), text=text, return_tensors="pt")
        inputs = inputs.to(self.device)
        with torch.inference_mode():
            predictions = self.detector(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            predictions, inputs.input_ids, threshold=prompt.min_score, text_threshold=0.25,
            target_sizes=[shape],
        )[0]
        raw_boxes = result["boxes"].detach().cpu().numpy()
        if not len(raw_boxes):
            return empty_masks(shape)
        height, width = shape
        boxes = np.clip(raw_boxes, [0, 0, 0, 0], [width, height, width, height]).astype(np.float32)
        scores = result["scores"].detach().cpu().numpy()
        masks = []
        for box in boxes:
            mask, _, _ = self.predictor.predict(box=box, multimask_output=False)
            masks.append(mask[0])
        return np.stack(masks).astype(bool), boxes, scores.astype(np.float32)

    def close(self) -> None:
        self.detector = self.processor = None
        super().close()
