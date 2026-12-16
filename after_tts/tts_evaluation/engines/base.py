"""Evaluator implementations own validation and loading; aggregation is shared."""

from abc import ABC, abstractmethod


class EvaluatorEngine(ABC):
    @abstractmethod
    def validate(self, semantics): ...

    @abstractmethod
    def load(self, weights, semantics, device): ...


class ASREngine(EvaluatorEngine):
    decoding_fields = frozenset()
    languages = frozenset({"en", "zh"})

    def validate(self, semantics):
        from ..seedtts_asr import NORMALIZATIONS

        d = semantics["decoding"]
        if semantics["normalization"] not in NORMALIZATIONS or not isinstance(d, dict):
            raise ValueError("ASR normalization and explicit decoding required")
        if (
            set(d) - {"window_seconds"} != self.decoding_fields
            or d["language"] not in self.languages
        ):
            raise ValueError("Explicit engine decoding fields required for supported language")
        for field in (
            "max_symbols",
            "max_inference_batch_size",
            "max_new_tokens",
            "window_seconds",
        ):
            if field in d and (type(d[field]) is not int or d[field] < 1):
                raise ValueError("Positive integer decoding field required: " + field)
        if "dtype" in d and d["dtype"] not in {"float32", "float16", "bfloat16"}:
            raise ValueError("Explicit supported evaluator dtype required")
        self.validate_decoding(d)

    def validate_decoding(self, decoding):
        pass

    def load(self, weights, semantics, device):
        from ..seedtts_asr import normalize_pair

        d = semantics["decoding"]
        transcribe = self.transcriber(
            str(weights["checkpoint"]),
            {k: v for k, v in d.items() if k != "window_seconds"},
            device,
        )

        def evaluate(task, audio):
            if task["language"] != d["language"]:
                raise ValueError("Evaluator decoding language differs from the Dataset sample")
            if "window_seconds" in d:
                from ..asr_windows import transcribe_windows

                evidence = transcribe_windows(
                    audio, transcribe, seconds=d["window_seconds"], language=task["language"]
                )
            else:
                evidence = {"hypothesis": transcribe(audio)}
            hypothesis = evidence["hypothesis"]
            hyp, ref = normalize_pair(
                hypothesis,
                task["text"],
                task["language"],
                normalization=semantics["normalization"],
            )
            import jiwer

            counts = jiwer.process_words(ref, hyp)
            return dict(
                evidence,
                hyp_norm=hyp,
                ref_norm=ref,
                errors=counts.substitutions + counts.deletions + counts.insertions,
                reference_units=counts.hits + counts.substitutions + counts.deletions,
            )

        return evaluate

    @abstractmethod
    def transcriber(self, checkpoint, d, device): ...
