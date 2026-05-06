from transformers import PreTrainedTokenizerBase


if not hasattr(PreTrainedTokenizerBase, "all_special_tokens_extended"):
    # vLLM 0.11.0 reads this attribute in both the API process and the
    # EngineCore subprocess. `sitecustomize` is imported automatically by
    # Python startup, so this patch applies to all child processes as well.
    PreTrainedTokenizerBase.all_special_tokens_extended = property(  # type: ignore[attr-defined]
        lambda self: self.all_special_tokens
    )
