#!/usr/bin/env python3
"""Convert Inkling-2-Mini (HF safetensors) to an I2_G128 ternary GGUF.

Layout (aligned with the 2-bit G128 ternary recipe):
  - MoE experts (ffn_gate_up_exps / ffn_down_exps) and attention q/k/v/output/gate: I2_G128
    (ternary {-1,0,+1}, one BF16 scale per 128 weights, 2.125 bpw)
  - token_embd / output (LM head): Q8_0
  - router and loop controllers: BF16 (upstream keeps them F32, which doubles their read traffic)
  - other linear projections: BF16; norms, short conv, residual queries: F32

Reuses the llama.cpp Inkling2LoopModel converter (vocab, hparams, loop config and streaming
NVFP4/MXFP8 dequantization), so no intermediate BF16 GGUF is written.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

LLAMA_DIR = Path(__file__).resolve().parent.parent / "3rdparty" / "llama.cpp"
sys.path.insert(0, str(LLAMA_DIR / "gguf-py"))
sys.path.insert(0, str(LLAMA_DIR))

import torch  # noqa: E402
import gguf  # noqa: E402
from conversion.base import ModelBase  # noqa: E402
from conversion.inkling2 import Inkling2LoopModel  # noqa: E402

logger = logging.getLogger("inkling2-i2_g128")

TERNARY_RE = re.compile(r"\.(attn_(q|k|v|output|gate)|ffn_(gate_up|down)_exps)\.weight$")
BF16_RE    = re.compile(r"\.(ffn_gate_inp|loop_(q|k|v|ffn)_ctrl_(down|gain|forget))\.weight$")


class Inkling2LoopI2G128Model(Inkling2LoopModel):
    model_arch = Inkling2LoopModel.model_arch
    lm_head_type = gguf.GGMLQuantizationType.Q8_0

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if TERNARY_RE.search(new_name):
            return gguf.GGMLQuantizationType.I2_G128
        if new_name == "token_embd.weight":
            return gguf.GGMLQuantizationType.Q8_0
        if new_name == "output.weight":
            return self.lm_head_type
        if BF16_RE.search(new_name):
            return gguf.GGMLQuantizationType.BF16
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def prepare_tensors(self):
        super().prepare_tensors()
        # per-tensor types are fixed above; only the file type label changes
        self.ftype = gguf.LlamaFileType.MOSTLY_I2_G128


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Inkling-2-Mini HF model to I2_G128 GGUF")
    parser.add_argument("model", type=Path, help="HF model directory")
    parser.add_argument("--outfile", type=Path, default=None, help="output GGUF (default: <model>/inkling-2-mini-i2_g128.gguf)")
    parser.add_argument("--outtype", choices=["i2_g128"], default="i2_g128", help="output type")
    parser.add_argument("--lm-head-type", choices=["q8_0", "q4_0"], default="q8_0", help="LM head (output.weight) type; q4_0 cuts its decode traffic by ~47%%")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    if not (args.model / "config.json").is_file():
        sys.exit(f"ERROR: invalid HF model directory: {args.model}")
    hparams = ModelBase.load_hparams(args.model, False)
    arch = hparams.get("architectures", [None])[0]
    if arch not in ("Inkling2LoopForConditionalGeneration", "Inkling2LoopForCausalLM"):
        sys.exit(f"ERROR: expected an Inkling2Loop model, got {arch}")

    outfile = args.outfile or args.model / "inkling-2-mini-i2_g128.gguf"
    Inkling2LoopI2G128Model.lm_head_type = gguf.GGMLQuantizationType[args.lm_head_type.upper()]
    with torch.inference_mode():
        # BF16 is the base type for tensors not forced above
        model = Inkling2LoopI2G128Model(args.model, gguf.LlamaFileType.MOSTLY_BF16, outfile)
        model.write()
    logger.info(f"Model successfully exported to {outfile}")


if __name__ == "__main__":
    main()
