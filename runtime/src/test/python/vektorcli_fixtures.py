"""ONNX models the initModelOptimized tests need that AmieCli's own writer doesn't make, made in AmieConversion's AOTI4onnx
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
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], producer_name="vektorcli-tests")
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


def decoder(path: str, vocab: int = len(WORDS)) -> str:
    """A text generator of one layer with ONNX Runtime's own attention, its keys and values in and out"""
    rng = np.random.default_rng(1)
    weights = [numpy_helper.from_array(rng.normal(size=s).astype(np.float32) * np.float32(0.3), n) for n, s in (("words", (vocab, 32)), ("dense", (32, 32)), ("head", (32, vocab)))]
    weights += [numpy_helper.from_array(np.array(v, np.int64), n) for n, v in (("one", 1), ("ones", [1]))]
    cache = ["past_key_values.0.key", "past_key_values.0.value"]
    nodes = [
        helper.make_node("Gather", ["words", "input_ids"], ["x"]), helper.make_node("MatMul", ["x", "dense"], ["q"]),
        helper.make_node("ReduceSum", ["attention_mask", "ones"], ["count"], keepdims=0), helper.make_node("Sub", ["count", "one"], ["ends"]), helper.make_node("Cast", ["ends"], ["ends32"], to=TensorProto.INT32),
        helper.make_node("Shape", ["attention_mask"], ["ms"]), helper.make_node("Gather", ["ms", "one"], ["total"], axis=0), helper.make_node("Cast", ["total"], ["total32"], to=TensorProto.INT32),
        helper.make_node("GroupQueryAttention", ["q", "x", "x", *cache, "ends32", "total32"], ["seen", "present.0.key", "present.0.value"], domain="com.microsoft", num_heads=2, kv_num_heads=2),
        helper.make_node("Add", ["x", "seen"], ["h"]), helper.make_node("MatMul", ["h", "head"], ["logits"]),
    ]
    ids = [helper.make_tensor_value_info(n, TensorProto.INT64, ["batch", d]) for n, d in (("input_ids", "sequence"), ("attention_mask", "total"))]
    kept = [helper.make_tensor_value_info(n, TensorProto.FLOAT, ["batch", 2, d, 16]) for n, d in ((cache[0], "past"), (cache[1], "past"), ("present.0.key", "total"), ("present.0.value", "total"))]
    graph = helper.make_graph(nodes, "decoder", ids + kept[:2], [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", "sequence", vocab]), *kept[2:]], weights)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("com.microsoft", 1)])
    model.ir_version = 10
    onnx.save(model, path)
    return path
