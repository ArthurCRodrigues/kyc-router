# Vision-language models as document readers

Contract v2 adds a third way to read the card: ask a general **vision-language
model (VLM)** for the seven fields as JSON. This note explains what such a
model is, how the project uses it, and why its accuracy needs more careful
reading than OCR's or Donut's. Rules: [contract section 22.3](../../EXPERIMENT_DESIGN.md#223-third-pipeline-an-instruction-following-vision-language-model).
Code: [`vlm.py`](../../src/kyc_router/vlm.py). Evidence:
[VLM selection report](../experiments/vlm-selection.md).

## What a VLM is

**What it is.** A VLM is a large language model that can also "see". An image
encoder (a vision transformer, the same idea as Donut's encoder; see
[OCR-free extraction](ocr-free.md)) turns the image into a sequence of vectors.
A projector maps those vectors into the language model's token space, and the
language model then reads them like extra words placed before the text prompt.
The answer is generated one token at a time, exactly like TrOCR and Donut
([generation](ocr-generation-and-timing.md)).

```text
card pixels --> vision encoder --> projector --> [image tokens] + [prompt tokens]
                                                         |
                                            language model generates
                                                         v
                                   {"surname": "Bardici", "sex": "F", ...}
```

**How it differs from the two earlier paths.**

| | OCR (TrOCR) | Donut | VLM |
|---|---|---|---|
| Sees | one field crop at a time | the whole card | the whole card |
| Task given by | crop position | training on our 7-field grammar | a natural-language prompt |
| Trained on our cards | yes (fine-tuned) | yes (fine-tuned) | no (zero-shot first) |
| Parameters | ~60 M | ~200 M | billions |
| Hardware | consumer GPU or CPU | consumer GPU | data-centre GPU |

Donut had to *learn* our field grammar from 70 training identities. A VLM
already learned to read text and follow instructions from enormous pretraining
data, so it can be told what to do instead.

## Why it appears here

Phase 5 found that Donut, the "expensive" path, was not more accurate than
OCR on unseen cards, so routing could not save cost while keeping accuracy.
It also found that most of the routing headroom came from *content*, such as a
name OCR misreads on every view of a card, not from image damage. A much stronger
general reader attacks exactly those errors. That makes it a meaningful
expensive path: better, slower, and costlier, which is the situation routing
is designed for ([contract 22.1](../../EXPERIMENT_DESIGN.md#221-why-a-new-version)).

## How the project uses it

1. **Chat template.** Instruction-tuned VLMs expect a conversation. The
   processor's `apply_chat_template` wraps the image and the prompt into the
   exact token layout the model was trained with. Writing that layout by hand
   is a classic source of silent accuracy loss.
2. **A frozen prompt with a JSON skeleton.** The prompt lists the seven
   canonical keys (`build_prompt` fills `{schema}`) and asks for values *exactly
   as printed*. Normalization (case folding, date formats) is done afterwards by
   the same code that scores OCR and Donut. The model must not "helpfully"
   reformat dates, because that would hide its reading errors behind our
   normalizer, or invent new ones.
3. **Greedy decoding** (`do_sample=False`): the same image gives the same
   answer, which keeps results reproducible and routing labels stable.
4. **Strict parsing, no repair.** `parse_json_fields` accepts one JSON object,
   optionally inside one Markdown code fence, and nothing else. A truncated or
   chatty reply is a *structural failure*, scored as seven wrong fields, just
   like a malformed Donut sequence. Repairing it would make the model look better
   than it is.
5. **Selection without test data.** Prompts were revised only after reading
   *training* outputs; the model was chosen on validation; the test split stayed
   sealed ([selection config](../../configs/vlm_selection_v1.json)).
6. **Frozen like the others.** `vlm_v1`'s manifest pins the Hugging Face
   revision, prompt text, decoding, precision, and the SHA-256 of every weight
   file. `load_vlm_pipeline` refuses altered weights.

## Zero-shot first, fine-tuning only if needed

*Zero-shot* means using the pretrained model with only a prompt. It costs no
training and uses no labelled data, so all 70 training identities remain
**out-of-sample for the VLM**. Fine-tuning (for example with LoRA adapters,
which train a small number of extra weights) is allowed by the contract only if
zero-shot does not beat OCR on validation. It would then make training rows
in-sample for the VLM too, the same optimism measured in Phase 5
([benchmark evidence](benchmark-evidence.md)).

## What can go wrong or be misinterpreted

- **Contamination.** MIDV-2020 has been public since 2021. A model pretrained
  on web-scale data may have seen these mock cards. We cannot check its
  pretraining data, so every VLM accuracy claim carries this caveat. Mock
  identities limit the damage: memorizing a fake name gives no advantage on
  real documents, but it can still inflate *this* benchmark.
- **Confident hallucination.** A language model prefers plausible text. On a
  blurred name it may write a common real name instead of the printed one.
  Exact Match catches the error, but the validators often do not, because a
  plausible name is a *valid* name.
- **Prompt overfitting.** Tuning the prompt while looking at validation scores
  turns validation into training. That is why prompt work is limited to
  training identities and every revision is logged.
- **Different hardware.** The VLM needs a 24 GB GPU (an NVIDIA L4), so its latency
  is not directly comparable with OCR on a GTX 1650. Reports always state
  the hardware next to a latency.
- **Licence and provenance.** Model licences (Apache-2.0, MIT) and exact
  revisions are recorded in the manifest. A model card can change; a revision
  hash cannot.

## Where to see it executed

- Implementation and tests: [`vlm.py`](../../src/kyc_router/vlm.py),
  [`test_vlm.py`](../../tests/test_vlm.py).
- Selection procedure and runs: [`vlm_selection_v1.json`](../../configs/vlm_selection_v1.json),
  [`vlm_selection.py`](../../experiments/vlm_selection.py),
  [VLM selection report](../experiments/vlm-selection.md).
- Frozen manifest: [`vlm_pipeline_v1.json`](../../configs/vlm_pipeline_v1.json).
- Background reading: the [Qwen3-VL technical report](https://arxiv.org/abs/2511.21631)
  and the [GLM-OCR technical report](https://arxiv.org/abs/2603.10910);
  Hugging Face's [guide to OCR with open models](https://huggingface.co/blog/ocr-open-models).
