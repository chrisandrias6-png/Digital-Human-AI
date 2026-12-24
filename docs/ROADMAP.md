# Development roadmap

Each phase should produce a small implementation, an explanation of its assumptions and limitations, and focused tests or experiments. Advance only when the current foundations are understood.

## Phase 1 — Python, NumPy, and PyTorch foundations

Practice Python modules, arrays, tensor shapes, autograd, and reproducible random seeds. Implement small numerical examples and compare NumPy calculations with PyTorch.

## Phase 2 — Neural networks and backpropagation

Study linear layers, nonlinearities, loss functions, gradients, and optimization. Build tiny examples and verify gradients against finite differences where useful.

## Phase 3 — Tokenization, vocabulary, and embeddings

Improve the starter whitespace tokenizer; study normalization, unknown tokens, special tokens, and subword-tokenizer tradeoffs. Implement and test vocabulary and embedding lookup.

## Phase 4 — RNN, LSTM, and GRU educational implementations

Implement small recurrent examples, explain gating and sequence-state behavior, and compare their limitations with attention-based models.

## Phase 5 — Attention mechanisms

Implement scaled dot-product attention, masking, and multi-head attention; test shapes, causal masking, and numerical stability.

## Phase 6 — Transformer architecture

Add positional information, residual paths, normalization, feed-forward layers, and stacked blocks. Document the decoder-only and encoder/decoder distinctions.

## Phase 7 — Small GPT-style language model from scratch

Assemble a compact decoder-only model with randomly initialized parameters. Train only on appropriately licensed, documented data that the project owner provides. Add a transparent training script and checkpoint format; never load pretrained weights.

## Phase 8 — Evaluation and optimization

Create held-out evaluation, baselines, loss/perplexity reporting, and reproducible performance measurements. Profile before optimizing, and state what each metric does and does not establish.

## Phase 9 — Memory and fictional personality systems

Define identity and behavior constraints separately from model weights. Prototype short-term and long-term memory behind explicit interfaces; specify consent, deletion, retention, privacy, and retrieval evaluation before persisting personal data.

## Phase 10 — Voice and digital-human integration

Explore speech input/output as optional adapters. Document latency, consent, accessibility, and synthetic-voice disclosure requirements. Keep this layer independently testable.

## Phase 11 — Future Unreal Engine 5 integration

Define a stable interface between the Python service and a future Unreal Engine client. Prototype only after core inference behavior and privacy boundaries are documented; measure latency and failure behavior.

## Ongoing quality gates

- No pretrained weights; document any external data and its license.
- Tests cover shapes, edge cases, and deterministic behavior where applicable.
- Do not claim capabilities unsupported by evaluation.
- Clearly disclose that the character is fictional and AI-generated.
