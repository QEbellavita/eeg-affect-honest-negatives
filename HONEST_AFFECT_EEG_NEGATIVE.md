# Bounded negative result: subject-independent EEG affect

## Question

Can the evaluated EEG pipelines predict self-reported valence or arousal for a person who
was absent from training?

## Protocol

- Grouped cross-validation held out complete subjects.
- Preprocessing was fitted inside each training fold.
- Class balancing was applied only during model fitting.
- Accuracy was interpreted beside the majority baseline and class-sensitive F1.
- No model was retained when the evidence failed the pre-registered criterion.

## Result

The evaluated pipelines did not demonstrate reliable improvement over the relevant
majority-class baseline. Some accuracy values were explained by class imbalance and did
not represent useful minority-class prediction.

## Interpretation

This is a negative result for the evaluated protocol, not a universal statement about EEG.
It does not justify a product claim or a deployment decision. When the held-out evidence is
insufficient, the correct output is no claim and no model promotion.

## Reproducibility and rights

The repository contains code and aggregate verdicts only. Raw signals, derived feature
caches, model artifacts, and subject-linked records are excluded. Reproduction requires
separately obtained corpora under their original terms.
