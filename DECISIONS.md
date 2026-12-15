# Decisions

## D1: pure Python, no libraries (Dec 15)
Adding scikit-learn or numpy needs approval. At a few thousand short texts pure Python runs in 15 seconds, so the cost is small. Writing the pieces also shows how they work.

## D2: TF-IDF and logistic regression, not a fine-tuned transformer (Dec 15)
The issue says fine-tune. That needs libraries and likely GPU time that costs money. The README says this is not a fine-tuned language model.

## D3: two datasets, both with a licence tag checked (Dec 15)
jackhhao/jailbreak-classification and deepset/prompt-injections, both showing apache-2.0 on the Hugging Face page. Two other candidates were looked at and not used: one has only positive examples and one shows no licence tag.

## D4: raw data is not committed (Dec 15)
Apache-2.0 would allow it, but the repo stays small and the manifest holds hashes so a re-download can be checked.

## D5: cross-dataset test and leakage check are part of the result (Dec 15)
In-dataset accuracy alone would look excellent and mislead. The cross test and the near-duplicate count show how far it holds.

## D6: anomaly data is synthetic and labeled so (Dec 15)
The only real logs on hand have 74 events. The synthetic set includes a stealthy kind on purpose, so the method can fail visibly. The z-score baseline sits beside the forest.

## D7: 2D SVG map, no 3D (Dec 15)
The 3D map was marked optional. An SVG needs no script and is safe to open anywhere.

## D8: fixes found while building (Dec 15)
Reading JSONL with splitlines() broke on a Unicode line separator inside a prompt, so lines are split on newline only. The first k-means start picked random points and could start two centres in one group, so it uses a farthest-point start that skips empty vectors. A test caught a "stealthy" anomaly that left the normal range, so its shift was reduced and the test pins the limits.
