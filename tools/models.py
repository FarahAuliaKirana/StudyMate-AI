"""
Model embedding dan reranker, versi ONNX 8-bit.

Dijalankan langsung dengan ONNX Runtime tanpa PyTorch, supaya muat di server
gratis yang memorinya terbatas. Revisi model dikunci supaya hasilnya tetap sama.
"""

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

EMBED = ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "e8f8c211226b894fcb81acc59f3b34ba3efd5f42")
RERANK = ("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "1427fd652930e4ba29e8149678df786c240d8825")
ONNX_FILE = "onnx/model_quint8_avx2.onnx"


class _Onnx:
    def __init__(self, source: tuple[str, str], max_tokens: int):
        repo, revision = source
        self.tokenizer = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json", revision=revision))
        self.tokenizer.enable_truncation(max_tokens)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.enable_cpu_mem_arena = False  # memori dilepas lagi setelah dipakai
        self.session = ort.InferenceSession(
            hf_hub_download(repo, ONNX_FILE, revision=revision), options,
            providers=["CPUExecutionProvider"],
        )
        self.inputs = {i.name for i in self.session.get_inputs()}

    def run(self, text) -> np.ndarray:
        """
        Satu teks per panggilan. Kuantisasi dinamis menghitung skala dari seluruh
        batch, jadi dalam batch skor sebuah teks ikut berubah oleh teks di sebelahnya.
        """
        enc = self.tokenizer.encode(*text) if isinstance(text, tuple) else self.tokenizer.encode(text)
        ids = np.array([enc.ids], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        return self.session.run(None, feed)[0]


class Embedder(_Onnx):
    def __init__(self):
        super().__init__(EMBED, max_tokens=256)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Rata-rata token (mean pooling), lalu dinormalkan."""
        out = np.stack([self.run(t)[0].mean(axis=0) for t in texts])
        return out / np.linalg.norm(out, axis=1, keepdims=True)


class Reranker(_Onnx):
    def __init__(self):
        super().__init__(RERANK, max_tokens=512)

    def predict(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """Skor 0 sampai 1: seberapa cocok potongan teks dengan pertanyaannya."""
        logits = np.array([float(self.run(tuple(p)).reshape(-1)[0]) for p in pairs])
        return 1 / (1 + np.exp(-logits))
