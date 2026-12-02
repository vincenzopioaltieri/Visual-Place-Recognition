# Unit Tests

Each owner is responsible for testing their own modules.

## Responsibilities

- P1: Dataset loading, split reproducibility and SALAD.
- P2: Contrastive Loss, Training Engine, checkpointing and NetVLAD.
- P3: Retrieval and evaluation metrics.
- P4: Backbone, fine-tuning strategies and GeM.

## Testing Guidelines

- Use synthetic inputs whenever possible.
- Avoid dependencies on real datasets or trained models.
- Verify tensor shapes, numerical stability and gradient propagation where applicable.
- Ensure that each module can be tested independently.

## Testing Framework

Test runner: pytest (to be configured).
