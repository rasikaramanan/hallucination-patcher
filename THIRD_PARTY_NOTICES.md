# Third-party notices

## TriviaQA

Authors: Mandar Joshi, Eunsol Choi, Daniel S. Weld, Luke Zettlemoyer.

Source: https://github.com/mandarjoshi90/triviaqa

Dataset distribution: https://huggingface.co/datasets/mandarjoshi/trivia_qa

The upstream README states that Apache-2.0 applies to code and data. The original license text, including its copyright notice, is retained in `licenses/TriviaQA-LICENSE`.

This handoff selects source question/answer rows, adds frozen paraphrases and quality flags, and distributes separate experiment-output annotations. The evaluation JSONL files retain their frozen bytes; the original question and paraphrase records remain exact byte prefixes of the renamed, expanded datasets. The 2,000-question expansion uses the same pinned TriviaQA source and adds 1,500 selected questions with 7,500 Luna paraphrases; its selection, raw generation, and review records are retained locally in gitignored `runs/expansion_2000/` and are not distributed in Git. Selected IDs, provenance metadata, and quality flags remain in the committed `data/` files. The original TriviaQA questions and aliases are not corrected or rewritten.

## Qwen3.5-0.8B

Source: https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17

Model authors: Qwen team. License identified by the pinned model card: Apache-2.0.

License: https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/LICENSE

No model weights or tokenizer files are redistributed in Git. The downloader obtains the original checkpoint and tokenizer separately. Preserve the model's license and any applicable upstream notices if redistributing those artifacts.

## Software

Dependencies are resolved in `uv.lock`; this repository does not vendor their source or binaries. MLX/MLX-LM, PyTorch, Transformers, NumPy, Matplotlib, and Hugging Face Hub retain their respective upstream licenses. No new project-wide license is assigned to project-authored code, frozen paraphrase additions, or experiment annotations by these third-party notices.
