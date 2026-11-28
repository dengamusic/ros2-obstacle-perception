"""Export a Cityscapes-trained SegFormer to ONNX with the post-processing inside the graph.

Graph: input  `image`  float32 [1, 3, H, W], RGB, ImageNet-normalised (done by the CUDA preprocessing)
       output `classes` int32  [1, H, W]   Cityscapes train ids (0..18), at input resolution
              `score`   float32 [1, H, W]  softmax probability of that class
Upsampling + softmax + argmax run in the engine, so the node copies back one small map instead of
19 logit channels. Weights: HuggingFace `nvidia/segformer-*-finetuned-cityscapes-1024-1024`
(NVIDIA Source Code License: research / non-commercial use).

    python export_segformer.py --variant b2 --dtype fp16 --height 384 --width 1248 --out segformer_b2_fp16.onnx
"""
import argparse

import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation


class WithPostprocessing(torch.nn.Module):
    """Model + upsample + softmax + argmax. With dtype=float16 the network runs in half precision but the
    graph inputs/outputs stay float32/int32 (TensorRT >= 10 builds strongly typed: precision is whatever the
    ONNX graph says, there is no --fp16 switch any more)."""

    def __init__(self, model, dtype):
        super().__init__()
        self.model = model.to(dtype)
        self.dtype = dtype

    def forward(self, image):
        logits = self.model(pixel_values=image.to(self.dtype)).logits  # [1, 19, H/4, W/4]
        logits = F.interpolate(logits, size=image.shape[-2:], mode="bilinear", align_corners=False)
        prob = torch.softmax(logits.float(), dim=1)
        score, classes = prob.max(dim=1)
        return classes.to(torch.int32), score


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="b2", choices=["b0", "b1", "b2", "b3", "b4", "b5"])
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=1248)
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    name = f"nvidia/segformer-{a.variant}-finetuned-cityscapes-1024-1024"
    dtype = torch.float16 if a.dtype == "fp16" else torch.float32
    model = WithPostprocessing(SegformerForSemanticSegmentation.from_pretrained(name).eval(), dtype)
    dummy = torch.randn(1, 3, a.height, a.width)
    torch.onnx.export(model, (dummy,), a.out, input_names=["image"], output_names=["classes", "score"],
                      opset_version=17, dynamo=False)
    print(f"exported {name} -> {a.out}")


if __name__ == "__main__":
    main()
