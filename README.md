<p align="center">
  <img src="./assets/header.svg" alt="EEG affect evaluation with honest negatives" width="100%">
</p>

# EEG affect: honest negative results

This repository documents a bounded scientific result: the evaluated EEG pipelines did
not provide reliable subject-independent prediction of self-reported affect under held-out
subject controls.

The public record contains the evaluation method, aggregate verdicts, limitations, and
data-rights guidance. It intentionally excludes product implications, private paths,
calibration comparisons, promotion criteria, and future experiment choices.

## Evidence policy

- Split by subject so one person's trials cannot appear in both training and test sets.
- Fit preprocessing only on training folds.
- Compare performance with the relevant majority-class baseline.
- Report class-sensitive metrics when accuracy can hide majority collapse.
- Reproduce a known control before interpreting a negative experimental result.
- Decline to claim predictive value when held-out evidence does not exceed the baseline.

## Public conclusion

Across the evaluated corpora, the tested subject-independent pipelines did not establish
reliable prediction of felt affect for unseen people. No trained model is distributed.

This conclusion is limited to the published protocols. It is not evidence that every EEG
representation, learning method, or deployment context will fail.

See [HONEST_AFFECT_EEG_NEGATIVE.md](HONEST_AFFECT_EEG_NEGATIVE.md) and
[HONEST_AFFECT_FACED.md](HONEST_AFFECT_FACED.md) for the bounded reports.

## Run the tests

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
PYTHONPATH=spikes .venv/bin/python -m pytest spikes/
```

Corpus-dependent tests skip when licensed data is unavailable. A clean test result without
those corpora verifies only the synthetic and structural checks, not the published finding.

## Data rights

No raw EEG, feature cache, model weight, or per-subject record is redistributed. Obtain
each corpus from its owner and comply with its access terms. DEAP requires its official
agreement and must not be redistributed. Locally generated feature caches are derived data
and must remain outside public releases.

## Public-data boundary

Do not publish subject-linked rows, private storage paths, licensed data, feature caches,
exact product decision rules, chosen future levers, or comparisons framed as a product
roadmap.

## Licence

MIT. See [LICENSE](LICENSE). The licence covers this repository only and does not grant
rights to external datasets.
