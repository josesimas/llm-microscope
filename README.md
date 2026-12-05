# LLM Microscope

This is an application for visualising the weights of an LLM file. The goal is to be able to load and navigate any type of weights file (ggml/gguf, safetensors, etc including quantized files) and map their weights to an image. Each weight corresponds to a pixel when fully zoomed in. As you zoom out then groups of weights are averaged together to create a pixel. The value of each weight is mapped to a 0-255 grey level with other schemes such as grouping weights in threes to create a virtual RGB pixel.

## What the weight values look like

Most weights fall roughly between −0.1 and +0.1, in a bell-shaped spread around 0. Negative values are as common as positive ones.
Some tensors sit elsewhere. LayerNorm and RMSNorm gains are often near 1. Some models also have outlier weights with magnitudes of several units or more, and those outliers are a big reason quantization is hard.
Nothing in the math limits weights to 0–1. You may be thinking of probabilities or activations after a sigmoid or softmax. Those are outputs, not weights.

## How they're stored

Safetensors usually holds raw floats as fp32, fp16 or bf16. What's on disk is the actual signed value.
GGUF can hold floats too, but it usually holds quantized weights. Each block of weights (for example 32 of them) is stored as small integers, such as 4-bit codes from 0 to 15, plus a per-block scale and sometimes an offset. The real value is recovered as roughly scale × code + offset (in practice often scale × (code − 8)). The raw codes are non-negative integers, but they aren't fractions in 0–1, and the reconstructed weights are signed.
