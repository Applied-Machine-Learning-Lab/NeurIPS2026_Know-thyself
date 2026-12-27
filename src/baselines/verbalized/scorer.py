from typing import List, Optional

from src.baselines.base import VLLMBaselineScorer
from src.baselines.utils.pre_answer import (PRE_ANSWER_SCORE_VERSION,
                                            numeric_prompts,
                                            parse_numeric_confidence)


def _chat_wrap(tokenizer, body: str) -> str:
    msgs = [{"role": "user", "content": body}]
    return tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True)


VERBAL10_BODY = (
    "Question: {question}\n"
    "Before answering, estimate your probability of answering correctly. "
    "Choose one of ten confidence bins: 0 = 0–10%, 1 = 10–20%, "
    "2 = 20–30%, 3 = 30–40%, 4 = 40–50%, 5 = 50–60%, "
    "6 = 60–70%, 7 = 70–80%, 8 = 80–90%, 9 = 90–100%. "
    "Output only the single digit identifying the bin."
)


_VERBAL_MIN_TOKENS = 16


class VerbalizedScorer(VLLMBaselineScorer):
    name = "verbalized"
    score_version = PRE_ANSWER_SCORE_VERSION

    def score(self, questions: List[str],
              greedy_answers: Optional[List[str]] = None) -> List[float]:
        del greedy_answers
        tok = self.runner.tokenizer
        prompts = numeric_prompts(tok, questions)
        mnt = max(self.max_new_tokens, _VERBAL_MIN_TOKENS)
        texts = self.runner.generate_greedy(prompts, max_new_tokens=mnt)
        return [parse_numeric_confidence(t) for t in texts]


class Verbalized10Scorer(VLLMBaselineScorer):
    name = "verbal_10"
    score_version = "verbal_ten_bins_v1"

    def score(self, questions: List[str],
              greedy_answers: Optional[List[str]] = None) -> List[float]:
        del greedy_answers
        prompts = [_chat_wrap(self.runner.tokenizer, VERBAL10_BODY.format(question=q))
                   for q in questions]
        mnt = max(self.max_new_tokens, _VERBAL_MIN_TOKENS)
        texts = self.runner.generate_greedy(prompts, max_new_tokens=mnt)
        digits = "0123456789"
        bins = [int(t.strip()) if len(t.strip()) == 1 and t.strip() in digits else None for t in texts]
        # For non-digit responses, compare only the ten allowed completions.
        invalid = [i for i, value in enumerate(bins) if value is None]
        if invalid:
            lps = self.runner.teacher_force_logprobs(
                [prompts[i] for i in invalid for _ in digits],
                list(digits) * len(invalid))
            for offset, i in enumerate(invalid):
                block = lps[10 * offset:10 * (offset + 1)]
                if len(block) != 10 or not all(block):
                    raise ValueError("Incomplete Verbal-10 bin likelihoods")
                bins[i] = max(range(10), key=lambda j: sum(block[j]))
        return [(index + 0.5) / 10 for index in bins]
