import sys

from transformers import PreTrainedTokenizerBase


def patch_tokenizer_compat() -> None:
    if hasattr(PreTrainedTokenizerBase, "all_special_tokens_extended"):
        return

    # vLLM 0.11.0 reads this property when wrapping the tokenizer cache.
    # In the current transformers 5.x stack this attribute is missing, but
    # `all_special_tokens` is available and sufficient for this access path.
    PreTrainedTokenizerBase.all_special_tokens_extended = property(  # type: ignore[attr-defined]
        lambda self: self.all_special_tokens
    )


def main() -> None:
    patch_tokenizer_compat()

    from vllm.entrypoints.cli.main import main as vllm_main

    sys.argv = [sys.argv[0], "serve", *sys.argv[1:]]
    vllm_main()


if __name__ == "__main__":
    main()
