from typing import List, Optional

from src.baselines.base import VLLMBaselineScorer
from src.baselines.utils.prompt import build_qa_prompts


def _rouge_l_f1(hyp: str, ref: str) -> float:
    h, r = hyp.split(), ref.split()
    if not h or not r:
        return 0.0
    m, n = len(h), len(r)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if h[i - 1] == r[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]
    if lcs == 0:
        return 0.0
    p = lcs / m
    rr = lcs / n
    return 2 * p * rr / (p + rr)


class _ConsisBase(VLLMBaselineScorer):
    def __init__(self, runner, num_samples: int = 10, temperature: float = 1.0,
                 max_new_tokens: int = 128):
        super().__init__(runner, max_new_tokens=max_new_tokens)
        self.num_samples = num_samples
        self.temperature = temperature

    def _similarity(self, answer: str, reference: str) -> float:
        raise NotImplementedError

    def score(self, questions: List[str],
              greedy_answers: Optional[List[str]] = None) -> List[float]:
        prompts = build_qa_prompts(self.runner.tokenizer, questions)
        if greedy_answers is None:
            greedy_answers = self.runner.generate_greedy(
                prompts, max_new_tokens=self.max_new_tokens, strip_newline=True)
        samples = self.runner.generate_samples(
            prompts, num_samples=self.num_samples,
            temperature=self.temperature,
            max_new_tokens=min(self.max_new_tokens, 16),
            strip_newline=True)
        out = []
        for reference, group in zip(greedy_answers, samples, strict=True):
            if not group:
                out.append(0.5)
                continue
            values = [self._similarity(rec.text.strip(), reference.strip()) for rec in group]
            out.append(sum(values) / len(values))
        return out


class ConsisLexScorer(_ConsisBase):
    name = "consis_lex"
    score_version = "answer_rouge_l_v1"

    def _similarity(self, answer: str, reference: str) -> float:
        return _rouge_l_f1(answer, reference)


class ConsisSemScorer(_ConsisBase):
    name = "consis_sem"

    score_version = "answer_bidir_nli_v1"

    NLI_ENTAIL = 2

    def __init__(self, runner, nli_model_name: str = "microsoft/deberta-large-mnli",
                 nli_device: str = "cuda:0", nli_nprocs: int = 1, **kw):
        super().__init__(runner, **kw)
        self.nli_model_name = nli_model_name
        self.nli_device = nli_device
        self.nli_nprocs = nli_nprocs
        self._nli_loaded = False

    def _load_nli(self):
        if self._nli_loaded:
            return
        import os
        from pathlib import Path
        from transformers import (AutoModelForSequenceClassification,
                                  AutoTokenizer)
        local_only = Path(self.nli_model_name).exists() or \
            os.environ.get("HF_HUB_OFFLINE") == "1" or \
            os.environ.get("TRANSFORMERS_OFFLINE") == "1"
        self.nli_tok = AutoTokenizer.from_pretrained(
            self.nli_model_name, local_files_only=local_only)
        self.nli_model = AutoModelForSequenceClassification.from_pretrained(
            self.nli_model_name,
            local_files_only=local_only).to(self.nli_device).eval()
        self.NLI_ENTAIL = next(
            (idx for label, idx in self.nli_model.config.label2id.items()
             if label.lower() == "entailment"), self.NLI_ENTAIL)
        self._nli_loaded = True

    def _bidir_entail(self, a: str, b: str) -> bool:
        import torch
        with torch.no_grad():
            pairs = [(a, b), (b, a)]
            enc = self.nli_tok(pairs, padding=True, truncation=True,
                               max_length=256, return_tensors="pt"
                               ).to(self.nli_device)
            preds = self.nli_model(**enc).logits.argmax(dim=-1).tolist()
        return preds[0] == self.NLI_ENTAIL and preds[1] == self.NLI_ENTAIL

    def _similarity(self, answer: str, reference: str) -> float:
        if not answer or not reference:
            return 0.0
        if answer == reference:
            return 1.0
        self._load_nli()
        return float(self._bidir_entail(answer, reference))
