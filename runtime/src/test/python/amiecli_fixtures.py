"""ONNX models the initModOptim tests need that AmieCli's own writer doesn't make, made in AmieConversion's AOTI4onnx
environment through its worker (amieconv/worker.py)."""
import json

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

WORDS = ["[PAD]", "[UNK]", "hello", "is", "this", "on", "the", "model", "a", "text", ",", "?", ".", "!"]


def text_encoder(path: str, vocab: int = 50, hidden: int = 8) -> str:
    """Like mmBERT: input_ids and attention_mask (int64, [batch, sequence] open), an embedding table, the mask applied,
    LayerNormalization (opset 18), float16 weights and output last_hidden_state [batch, sequence, hidden]."""
    rng = np.random.default_rng(0)
    table = numpy_helper.from_array(rng.normal(size=(vocab, hidden)).astype(np.float16), "embeddings")
    weight = numpy_helper.from_array((rng.normal(size=(hidden, hidden)) * 0.3).astype(np.float16), "dense")
    scale = numpy_helper.from_array(np.ones(hidden, dtype=np.float16), "ln_scale")
    bias = numpy_helper.from_array(np.zeros(hidden, dtype=np.float16), "ln_bias")
    axes = numpy_helper.from_array(np.array([-1], dtype=np.int64), "axes")
    nodes = [
        helper.make_node("Gather", ["embeddings", "input_ids"], ["embedded"]),
        helper.make_node("Unsqueeze", ["attention_mask", "axes"], ["mask3"]),
        helper.make_node("Cast", ["mask3"], ["maskf"], to=TensorProto.FLOAT16),
        helper.make_node("Mul", ["embedded", "maskf"], ["masked"]),
        helper.make_node("MatMul", ["masked", "dense"], ["projected"]),
        helper.make_node("LayerNormalization", ["projected", "ln_scale", "ln_bias"], ["last_hidden_state"], axis=-1),
    ]
    graph = helper.make_graph(
        nodes, "text_encoder",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "sequence"]),
         helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch", "sequence"])],
        [helper.make_tensor_value_info("last_hidden_state", TensorProto.FLOAT16, ["batch", "sequence", hidden])],
        [table, weight, scale, bias, axes],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], producer_name="amiecli-tests")
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path


def tokenizer(path: str) -> str:
    """A word-level tokenizer.json over WORDS, as the Hugging Face tokenizers library writes one."""
    spec = {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [],
        "normalizer": {"type": "Lowercase"}, "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None, "decoder": None,
        "model": {"type": "WordLevel", "vocab": {w: i for i, w in enumerate(WORDS)}, "unk_token": "[UNK]"},
    }
    with open(path, "w") as f:
        json.dump(spec, f)
    return path


def custom_domain(path: str) -> str:
    """A model of an operator of com.microsoft (ONNX Runtime's contrib FastGelu): ONNX Runtime runs it, no converter takes it."""
    node = helper.make_node("FastGelu", ["input"], ["output"], domain="com.microsoft")
    graph = helper.make_graph([node], "custom", [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3])],
                              [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", 3])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)])
    model.ir_version = 10
    onnx.save(model, path)
    return path


def eight_bit(path: str) -> str:
    """x [1, 4] times a weight in 8-bit integers, as dynamic quantization writes it"""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    nodes = [
        helper.make_node("DynamicQuantizeLinear", ["x"], ["q", "s", "z"]), helper.make_node("MatMulInteger", ["q", "w", "z"], ["i"]),
        helper.make_node("Cast", ["i"], ["f"], to=TensorProto.FLOAT), helper.make_node("Mul", ["f", "s"], ["y"]),
    ]
    value = lambda name: helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 4])
    graph = helper.make_graph(nodes, "eight_bit", [value("x")], [value("y")], [numpy_helper.from_array(np.eye(4, dtype=np.int8), "w")])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), path)
    return path
