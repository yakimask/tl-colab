"""TransformerLens を Colab で触るための薄いヘルパー群。

ここを編集して push すれば、Colab 側は先頭セルの再実行だけで反映される。
"""

import torch
from transformer_lens import HookedTransformer

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B"


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(name: str = DEFAULT_MODEL, device: str | None = None) -> HookedTransformer:
    """HookedTransformer をロードする。Colab の T4 なら fp16 で十分収まる。"""
    device = device or pick_device()
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = HookedTransformer.from_pretrained(name, device=device, dtype=dtype)
    model.eval()
    return model


def top_tokens(model: HookedTransformer, logits: torch.Tensor, k: int = 10):
    """最終位置のロジットから上位 k 個を (token, prob) で返す。"""
    probs = logits[0, -1].softmax(dim=-1)
    values, indices = probs.topk(k)
    return [(model.to_string(i.unsqueeze(0)), v.item()) for i, v in zip(indices, values)]


def logit_lens(model: HookedTransformer, prompt: str, k: int = 5):
    """各層の residual stream を unembed して、予測が層ごとにどう変わるか見る。

    returns: [(layer_index, [(token, prob), ...]), ...]
    """
    _, cache = model.run_with_cache(prompt)
    results = []
    for layer in range(model.cfg.n_layers):
        resid = cache["resid_post", layer]
        resid = cache.apply_ln_to_stack(resid, layer=layer, pos_slice=-1)
        layer_logits = model.unembed(resid)
        probs = layer_logits[0, -1].softmax(dim=-1)
        values, indices = probs.topk(k)
        results.append(
            (layer, [(model.to_string(i.unsqueeze(0)), v.item()) for i, v in zip(indices, values)])
        )
    return results
