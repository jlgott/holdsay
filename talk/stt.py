"""Moonshine speech to text with onnxruntime. Greedy decoding, no KV cache."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
from tokenizers import Tokenizer

SAMPLE_RATE: int = 16000
TOKENS_PER_SECOND: int = 6
START_TOKEN: int = 1
END_TOKEN: int = 2


@dataclass(frozen=True, slots=True)
class Moonshine:
    encoder: ort.InferenceSession
    decoder: ort.InferenceSession
    tokenizer: Tokenizer
    num_layers: int
    num_heads: int
    head_dim: int


ONNX_DTYPES: dict[str, type[np.generic]] = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(int64)": np.int64,
    "tensor(bool)": np.bool_,
}


def find_onnx(model_dir: Path, pattern: str) -> Path:
    """The one file in model_dir/onnx matching the pattern; error if none or several."""
    found = sorted((model_dir / "onnx").glob(pattern))
    if len(found) != 1:
        names = [p.name for p in found]
        raise ValueError(
            f"{model_dir}: need exactly one onnx/{pattern}, found {len(found)} {names}"
        )
    return found[0]


def cast_inputs(
    session: ort.InferenceSession,
    inputs: dict[str, npt.NDArray[np.generic]],
) -> dict[str, npt.NDArray[np.generic]]:
    """Cast each input to the dtype the session declares (fp16 models need this)."""
    declared = {i.name: i.type for i in session.get_inputs()}
    return {
        name: array.astype(ONNX_DTYPES.get(declared.get(name, ""), array.dtype))
        for name, array in inputs.items()
    }


def load_model(model_dir: Path) -> Moonshine:
    encoder = ort.InferenceSession(
        str(find_onnx(model_dir, "encoder_model*.onnx")),
        providers=["CPUExecutionProvider"],
    )
    decoder = ort.InferenceSession(
        str(find_onnx(model_dir, "decoder_model_merged*.onnx")),
        providers=["CPUExecutionProvider"],
    )
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    config: dict[str, int] = json.loads(
        (model_dir / "config.json").read_text(encoding="utf-8")
    )
    num_heads = config["decoder_num_key_value_heads"]
    head_dim = config.get(
        "head_dim", config["hidden_size"] // config["decoder_num_attention_heads"]
    )
    return Moonshine(
        encoder,
        decoder,
        tokenizer,
        config["decoder_num_hidden_layers"],
        num_heads,
        head_dim,
    )


def normalise(samples: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Quiet audio (peak under 0.1) is scaled to a peak of 0.5."""
    peak = float(np.max(np.abs(samples))) if len(samples) > 0 else 0.0
    if peak == 0.0 or peak >= 0.1:
        return samples
    return (samples * (0.5 / peak)).astype(np.float32)


def empty_past(model: Moonshine) -> dict[str, npt.NDArray[np.float32]]:
    past: dict[str, npt.NDArray[np.float32]] = {}
    empty = np.zeros((1, model.num_heads, 0, model.head_dim), dtype=np.float32)
    for layer in range(model.num_layers):
        for side in ("decoder", "encoder"):
            for kind in ("key", "value"):
                past[f"past_key_values.{layer}.{side}.{kind}"] = empty
    return past


def next_token(
    model: Moonshine,
    hidden: npt.NDArray[np.float32],
    tokens: list[int],
) -> int:
    inputs: dict[str, npt.NDArray[np.generic]] = {
        "input_ids": np.array([tokens], dtype=np.int64),
        "encoder_hidden_states": hidden,
        "use_cache_branch": np.array([False], dtype=np.bool_),
    }
    inputs.update(empty_past(model))
    outputs = model.decoder.run(["logits"], cast_inputs(model.decoder, inputs))
    logits = np.asarray(outputs[0], dtype=np.float32)
    return int(np.argmax(logits[0, -1]))


def transcribe(model: Moonshine, samples: npt.NDArray[np.float32]) -> str:
    audio = normalise(samples.astype(np.float32)).reshape(1, -1)
    encoded = model.encoder.run(
        None, cast_inputs(model.encoder, {"input_values": audio})
    )
    hidden = np.asarray(encoded[0], dtype=np.float32)
    max_tokens = max(1, int(len(samples) / SAMPLE_RATE * TOKENS_PER_SECOND))
    tokens: list[int] = [START_TOKEN]
    for _ in range(max_tokens):
        token = next_token(model, hidden, tokens)
        if token == END_TOKEN:
            break
        tokens.append(token)
    return model.tokenizer.decode(tokens[1:], skip_special_tokens=True).strip()
