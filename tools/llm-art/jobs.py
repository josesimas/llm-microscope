"""The pictures of the LLM art page: which model, drawn how.

Each job is one run of LLM Microscope. `render.py` makes the pictures, `build.py` the page.
"""

LM = "D:/models/lmstudio/"
LORA = "D:/sage-is/loras/gep-lora/loras/"

# key: (name shown, what it is, file, size on disk)
MODELS = {
    "minicpm": ("MiniCPM5 2B", "GGUF · Q4_K_M", LM + "openbmb/MiniCPM5-2B-GGUF/MiniCPM5-2B-Q4_K_M.gguf"),
    "qwen3-4b": ("Qwen3 4B Thinking", "GGUF · Q4_K_M",
                 LM + "lmstudio-community/Qwen3-4B-Thinking-2507-GGUF/Qwen3-4B-Thinking-2507-Q4_K_M.gguf"),
    "nemotron": ("NVIDIA Nemotron 3 Nano 4B", "GGUF · Q4_K_M",
                 LM + "lmstudio-community/NVIDIA-Nemotron-3-Nano-4B-GGUF/NVIDIA-Nemotron-3-Nano-4B-Q4_K_M.gguf"),
    "embeddinggemma": ("EmbeddingGemma 2", "GGUF · Q8_0",
                       LM + "ggml-org/embeddinggemma-2-GGUF/embeddinggemma-2-Q8_0.gguf"),
    "bonsai": ("Bonsai 27B", "GGUF · Q1_0, one bit per weight",
               LM + "lmstudio-community/Bonsai-27B-GGUF/Bonsai-27B-Q1_0.gguf"),
    "amalia": ("AMALIA 9B", "GGUF · BF16", LM + "duarteocarmo/AMALIA-9B-0626-DPO-GGUF/AMALIA-9B-0626-DPO-BF16.gguf"),
    "qwen36-27b": ("Qwen3.6 27B", "GGUF · Q4_K_M", LM + "lmstudio-community/Qwen3.6-27B-GGUF/Qwen3.6-27B-Q4_K_M.gguf"),
    "qwen38-27b": ("Qwen3.8 27B", "GGUF · Q8_0", LM + "lmstudio-community/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q8_0.gguf"),
    "qwen38-27b-unc": ("Qwen3.8 27B Uncensored", "GGUF · Q8_0",
                       LM + "JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q8_0.gguf"),
    "glm47": ("GLM 4.7 Flash", "GGUF · Q4_K_M", LM + "lmstudio-community/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-Q4_K_M.gguf"),
    "muse": ("Muse Glimmer 30B", "GGUF · K-quant",
             LM + "lmstudio-community/Muse-Glimmer-30B-GGUF/muse-glimmer-30B-kquant-17gb.gguf"),
    "gemma4": ("Gemma 4 31B it", "GGUF · Q4_K_M",
               LM + "lmstudio-community/gemma-4-31B-it-GGUF/gemma-4-31B-it-Q4_K_M.gguf"),
    "inkling": ("Inkling 2 Mini", "GGUF · Q8_0",
                LM + "lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q8_0.gguf"),
    "qwen3-coder": ("Qwen3 Coder 30B A3B", "GGUF · Q8_0",
                    LM + "lmstudio-community/Qwen3-Coder-30B-A3B-Instruct-GGUF/Qwen3-Coder-30B-A3B-Instruct-Q8_0.gguf"),
    "qwen35-35b": ("Qwen3.5 35B A3B", "GGUF · Q4_K_M",
                   LM + "lmstudio-community/Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-Q4_K_M.gguf"),
    "qwen35-35b-unc": ("Qwen3.5 35B A3B Uncensored (HauhauCS Aggressive)", "GGUF · Q4_K_M",
                       LM + "HauhauCS/Qwen3.5-35B-A3B-Uncensored-HauhauCS-Aggressive/"
                            "Qwen3.5-35B-A3B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"),
    "qwen36-35b": ("Qwen3.6 35B A3B", "GGUF · UD-Q4_K_S",
                   LM + "unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_S.gguf"),
    "qwen4": ("Qwen4 35B A3B", "GGUF · Q8_0, two files",
              LM + "lmstudio-community/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"),
    "glm45": ("GLM 4.5 Air", "GGUF · Q4_K_M, two files",
              LM + "lmstudio-community/GLM-4.5-Air-GGUF/GLM-4.5-Air-Q4_K_M-00001-of-00002.gguf"),
    "qwen38-flash": ("Qwen3.8 Flash Next", "GGUF · UD-Q4_K_XL, four files",
                     LM + "unsloth/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"),
    "qwen3-235b": ("Qwen3 235B A22B Instruct", "GGUF · Q4_K_M, four files",
                   LM + "lmstudio-community/Qwen3-235B-A22B-Instruct-2507-GGUF/"
                        "Qwen3-235B-A22B-Instruct-2507-Q4_K_M-00001-of-00004.gguf"),
    "deepseek": ("DeepSeek V4 Flash", "GGUF · MXFP4, four files",
                 LM + "lmstudio-community/DeepSeek-V4-Flash-0731-GGUF/DeepSeek-V4-Flash-0731-MXFP4-00001-of-00004.gguf"),
    # Vision projectors that ship beside the language models.
    "mmproj-gemma4": ("Gemma 4 31B vision projector", "GGUF · BF16",
                      LM + "lmstudio-community/gemma-4-31B-it-GGUF/mmproj-gemma-4-31B-it-BF16.gguf"),
    "mmproj-muse": ("Muse Glimmer 30B vision projector", "GGUF · K-quant",
                    LM + "lmstudio-community/Muse-Glimmer-30B-GGUF/mmproj-kquant.gguf"),
    "mmproj-inkling": ("Inkling 2 Mini vision projector", "GGUF · BF16",
                       LM + "lmstudio-community/Inkling-2-Mini-GGUF/mmproj-Inkling-2-Mini-BF16.gguf"),
    # LoRA adapters.
    "lora-08b": ("LoRA r16 on Qwen3.5 0.8B (own template)", "safetensors adapter",
                 LORA + "Lora001/0.8b_own_template_lora_adapter/adapter_model.safetensors"),
    "lora-q25-05b": ("LoRA r16 on Qwen2.5 0.5B Instruct", "safetensors adapter",
                     LORA + "Lora001/QWen2.5-0.5b-lora_adapter/adapter_model.safetensors"),
    "lora-q25-15b-med": ("LoRA r4 on Qwen2.5 1.5B Instruct (medical)", "safetensors adapter",
                         LORA + "Lora001/Qwen2.5-1.5B-Instruct-medical-lora_adapter/adapter_model.safetensors"),
    "lora-bio-blend": ("LoRA r16 on Qwen3.5 0.8B (biology blend)", "safetensors adapter",
                       LORA + "trained/user1/biology_blend_primar-qwen3.5-0.8b-20260928-r16/adapter_model.safetensors"),
    "lora-bio-know": ("LoRA r8 on Qwen3.5 0.8B (biology knowledge)", "safetensors adapter",
                      LORA + "trained/user1/biology_knowledge_te-qwen3.5-0.8b-20261001-r8/adapter_model.safetensors"),
    "lora-science": ("LoRA r16 on Qwen3.5 0.8B (science tone)", "safetensors adapter",
                     LORA + "trained/user1/science_tone_seconda-qwen3.5-0.8b-20260926-r16/adapter_model.safetensors"),
    "lora-medical": ("LoRA r8 on Qwen3.5 0.8B (medical training)", "safetensors adapter",
                     LORA + "trained/user1/medical_training-r8/adapter_model.safetensors"),
    "lora-train": ("LoRA r16 on Qwen3.5 0.8B (train)", "safetensors adapter",
                   LORA + "trained/user1/train-r16/adapter_model.safetensors"),
}


def job(id, model, arrangement, colormap, display="values", aggregate="mean", background="dark", **extra):
    return dict(id=id, model=model, arrangement=arrangement, colormap=colormap, display=display,
                aggregate=aggregate, background=background, **extra)


# Smallest first, so that the first pictures arrive quickly.
JOBS = [
    # LoRA adapters
    job("lora-08b-round", "lora-08b", "round", "spectral"),
    job("lora-q25-05b-square", "lora-q25-05b", "square", "grey", aggregate="rms"),
    job("lora-q25-15b-med-square", "lora-q25-15b-med", "square", "bluered", aggregate="rms"),
    job("lora-bio-blend-round", "lora-bio-blend", "round", "turbo", aggregate="rms"),
    job("lora-bio-know-round-inverse", "lora-bio-know", "round-inverse", "magma", aggregate="rms"),
    job("lora-science-round", "lora-science", "round", "grey", background="white", aggregate="rms"),
    job("lora-medical-square", "lora-medical", "square-inverse", "grey", aggregate="rms"),
    job("lora-train-square", "lora-train", "square", "magma", aggregate="maxabs"),
    # Small models
    job("embeddinggemma-logical", "embeddinggemma", "logical", "grey", background="white"),
    job("embeddinggemma-blocks", "embeddinggemma", "block-spirals", "plasma", aggregate="rms"),
    job("minicpm-logical", "minicpm", "logical", "grey"),
    job("minicpm-sorted", "minicpm", "sorted", "bluered"),
    job("minicpm-attention", "minicpm", "logical", "grey", select="blk.0.attn_q", window=True),
    job("minicpm-stacked", "minicpm", "stacked", "viridis", screenshot=True),
    job("minicpm-columns", "minicpm", "logical", "inferno", select="blk.0.attn_q", screenshot=True, columns=True),
    job("mmproj-inkling-round", "mmproj-inkling", "round", "cividis", aggregate="rms"),
    job("mmproj-gemma4-logical", "mmproj-gemma4", "logical", "bluered", aggregate="rms"),
    job("mmproj-muse-square", "mmproj-muse", "square-inverse", "spectral", aggregate="rms"),
    job("qwen3-4b-round", "qwen3-4b", "round", "inferno", aggregate="rms"),
    job("qwen3-4b-logical", "qwen3-4b", "logical", "bluered", aggregate="rms"),
    job("nemotron-square", "nemotron", "square", "viridis", aggregate="rms"),
    job("minicpm-helix", "minicpm", "helix", "hot", aggregate="rms", screenshot=True),
    job("nemotron-helix", "nemotron", "helix", "bluered", aggregate="rms", screenshot=True),
    job("nemotron-physical", "nemotron", "physical", "grey", background="white"),
    # Medium models
    job("qwen36-27b-blocks", "qwen36-27b", "block-spirals", "turbo"),
    job("qwen36-27b-logical", "qwen36-27b", "logical", "grey"),
    job("glm47-round-inverse", "glm47", "round-inverse", "plasma", aggregate="rms"),
    job("glm47-logical", "glm47", "logical", "grey", aggregate="range", background="white"),
    job("bonsai-logical", "bonsai", "logical", "bluered", aggregate="rms"),
    job("muse-logical", "muse", "logical", "magma", aggregate="maxabs"),
    job("amalia-logical", "amalia", "logical", "plasma", aggregate="rms"),
    job("amalia-round", "amalia", "round", "turbo", aggregate="rms"),
    job("gemma4-blocks", "gemma4", "block-spirals", "viridis", aggregate="rms"),
    job("gemma4-logical", "gemma4", "logical", "grey"),
    job("qwen36-35b-round", "qwen36-35b", "round", "inferno", aggregate="rms"),
    job("qwen35-35b-round", "qwen35-35b", "round", "purple", aggregate="rms"),
    job("qwen35-35b-diff", "qwen35-35b", "logical", "bluered", display="diff", aggregate="maxabs",
        compare="qwen35-35b-unc"),
    job("inkling-round", "inkling", "round", "hot", aggregate="rms"),
    job("inkling-physical", "inkling", "physical", "cividis", aggregate="rms"),
    job("qwen38-27b-square", "qwen38-27b", "square", "spectral", aggregate="rms"),
    job("qwen38-27b-round-hot", "qwen38-27b", "round", "hot", aggregate="rms"),
    job("qwen38-27b-square-hot", "qwen38-27b", "square", "hot", aggregate="rms"),
    job("qwen38-27b-diff", "qwen38-27b", "logical", "bluered", display="diff", aggregate="maxabs",
        compare="qwen38-27b-unc"),
    job("qwen3-coder-square", "qwen3-coder", "square", "brown", aggregate="rms"),
    job("qwen3-coder-logical", "qwen3-coder", "logical", "grey", background="white"),
    # Large models
    job("qwen4-logical", "qwen4", "logical", "turbo", aggregate="rms"),
    job("glm45-logical", "glm45", "logical", "grey"),
    job("glm45-physical", "glm45", "physical", "spectral", aggregate="rms"),
    job("qwen38-flash-logical", "qwen38-flash", "logical", "viridis", aggregate="rms"),
    job("qwen3-235b-logical", "qwen3-235b", "logical", "inferno", aggregate="maxabs", screenshot=True),
    job("deepseek-logical", "deepseek", "logical", "grey", screenshot=True),
    job("deepseek-bluered", "deepseek", "logical", "bluered", aggregate="rms", screenshot=True),
]
