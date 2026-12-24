# Intended architecture

## Layers

1. **Input representation (`brain/tokenizer/`)** maps text to integer IDs. The included whitespace tokenizer and vocabulary are teaching examples, not production tokenizers.
2. **Model components (`brain/`)** contain embedding lookup, neural-network basics, attention, positional encoding, feed-forward blocks, and a compact decoder-only language model. Components are composed without external pretrained weights.
3. **Training (`training/`)** owns datasets, batching, optimization, loss, evaluation, and eventually a reproducible training loop. The initial helpers are intentionally minimal.
4. **Character behavior (`personality/`)** expresses fictional identity and bounded behavior as configuration, not as a guarantee that a model will obey it.
5. **Memory (`memory/`)** starts as simple in-process examples. It has no persistence or privacy guarantees and must not be used to store sensitive data.
6. **Integration adapters (`voice/`, `avatar/`)** are future-facing notes only. They should communicate through stable interfaces rather than importing internals across layers.

## Data flow (intended)

Text → tokenizer → token IDs → token + positional embeddings → Transformer blocks → vocabulary logits → decoding. A future application layer may apply character instructions and retrieve approved memory, then route optional speech or avatar output. The current model only returns logits; it has no generation, trained weights, or chat orchestration.

## Design constraints

- Keep architecture configurable and tensor shapes explicit.
- Prefer small components with unit tests over a monolithic model.
- Separate training data and artifacts from source control.
- Treat identity and behavior prompts as guidance rather than hard safety enforcement.
- Make any later memory persistence opt-in, inspectable, and deletable.
- Avoid presenting a fictional character as a real human.

## Current implementation boundary

The current Transformer is a minimal, randomly initialized decoder-style model for shape and composition exercises. It is not a complete GPT training stack: no tokenizer training, data corpus, sampling/generation API, checkpoint lifecycle, or trained capability is provided.
