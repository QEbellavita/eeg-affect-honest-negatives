# Bounded negative result: larger-corpus EEG affect evaluation

## Question

Does a larger EEG corpus establish reliable prediction of self-reported affect for unseen
subjects when stimulus identity is also controlled?

## Protocol

- A public control checked that the data and label alignment were usable.
- Evaluation held out complete subjects.
- The decisive condition also held out stimulus identities.
- Preprocessing was fitted inside training data.
- Accuracy, majority baseline, and class-sensitive F1 were reported together.

## Result

The decisive held-out condition did not establish reliable improvement over the majority
baseline for the primary outcome. No trained model is distributed.

## Interpretation

The result supports a narrow conclusion: the evaluated protocol did not demonstrate
subject-independent felt-affect prediction under the stated controls. It does not identify
the next experiment, endorse a calibration strategy, or support a product claim.

## Limitations

The conclusion is bounded by the corpus, labels, preprocessing, model family, and
evaluation design. An unavailable corpus or incomplete run must produce an inconclusive
status, not a reconstructed or guessed result.

## Reproducibility and rights

Source data and derived caches remain local. This repository publishes the procedure and
aggregate verdict only. Subject-linked rows and licensed artifacts must not enter commits or
release archives.
