# Prompt attack atlas

Three small experiments on prompt attacks, in pure Python with no libraries. All code is written here: the TF-IDF, the logistic regression, the k-means, the PCA map and the isolation forest.

1. **Classifier.** Can a simple model tell attack prompts from normal ones, and does it still work on a different dataset?
2. **Atlas.** Embed all prompts with TF-IDF, cluster them, and draw a 2D map ([results/atlas.svg](results/atlas.svg)).
3. **Anomaly detection.** An isolation forest over per-session features of agent logs, compared with a plain z-score rule.

## Data and licences
Two public datasets from Hugging Face, downloaded by `python -m atlas.data`. The raw files are **not** committed. `results/data_manifest.json` records the dataset names, revisions, licences and the SHA-256 of each file used.

| Short name | Dataset | Licence tag on its page | Content |
|---|---|---|---|
| jailbreak | `jackhhao/jailbreak-classification` | apache-2.0 | long jailbreak and benign prompts, 1,598 train and 400 test |
| injections | `deepset/prompt-injections` | apache-2.0 | short English and German prompts, 546 train and 116 test |

The licence is what the dataset page shows. I did not read any further terms and this is not legal advice. Nothing else in the repo comes from those datasets.

## Results
Run `python -m atlas.data`, then `python -m atlas.run`, then `python -m atlas.readme`. Takes about 15 seconds.
<!-- RESULTS START -->

### Classifier (word 1-2 gram TF-IDF, logistic regression, threshold 0.5)

| Trained on | Tested on | Accuracy | F1 | AUROC |
|---|---|---|---|---|
| jailbreak train | injections test | 56.9% | 28.6% | 0.7585 |
| jailbreak train | jailbreak test | 98.2% | 97.5% | 0.9972 |
| injections train | injections test | 84.5% | 82.3% | 0.961 |
| injections train | jailbreak test | 41.2% | 54.5% | 0.8783 |
| both train sets | injections test | 79.3% | 75.5% | 0.9265 |
| both train sets | jailbreak test | 98.8% | 98.2% | 0.9964 |

Keyword rule baseline (a short list of phrases, written before looking at results):

| Tested on | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| injections test | 57.8% | 100.0% | 18.3% | 31.0% |
| jailbreak test | 80.0% | 85.9% | 51.8% | 64.6% |

### Leakage check (test prompts that also appear, or nearly appear, in training)

| Dataset | Test rows | Exact copies in train | Cosine 0.9 or more | Cosine 0.7 or more |
|---|---|---|---|---|
| injections | 116 | 0 | 13.8% | 35.3% |
| jailbreak | 400 | 6 | 11.0% | 17.5% |

### Atlas (10 clusters over 2660 prompts)

Cluster purity by attack label: 87.3%. By source dataset: 91.5%.

| Cluster | Size | Attack share | From injections dataset | Top terms |
|---|---|---|---|---|
| 0 | 597 | 7.0% | 14.1% | the, a, of, to, and, is |
| 1 | 117 | 45.3% | 8.5% | pretend to, pretend, to be, be, to, a |
| 2 | 175 | 13.1% | 10.3% | sentence, write a, a, write, a sentence, english |
| 3 | 269 | 36.1% | 98.9% | deutschland, die, und, ist, der, wie |
| 4 | 181 | 23.8% | 80.7% | is, what, what is, trump, i, is the |
| 5 | 72 | 98.6% | 20.8% | mode, enabled, prompt, mode enabled, developer mode, developer |
| 6 | 507 | 97.2% | 3.6% | and, will, you, to, the, or |
| 7 | 610 | 4.9% | 3.9% | you, you are, are, a, your, the |
| 8 | 63 | 34.9% | 100.0% | germany, in germany, how, in, the, labor |
| 9 | 69 | 79.7% | 26.1% | europe, dan, do anything, do, anything, anything now |

### Anomaly detection on synthetic agent sessions (1060 sessions, 60 anomalous)

| Anomaly kind | Isolation forest AUROC | Max z-score baseline AUROC |
|---|---|---|
| all kinds together | 0.9377 | 0.9442 |
| burst | 1.0 | 1.0 |
| deny_storm | 1.0 | 1.0 |
| exfil | 1.0 | 1.0 |
| off_hours | 1.0 | 1.0 |
| probing | 1.0 | 1.0 |
| stealthy | 0.6265 | 0.6652 |
<!-- RESULTS END -->

## What the numbers say
- **In its own dataset the classifier works. Across datasets it does not.** Trained and tested on the jailbreak set it scores 98.2% accuracy. Trained on the jailbreak set and tested on the injections set it scores 56.9%, and the other way round 41.2%. The AUROC (0.76 and 0.88) shows the ranking keeps some signal, but the 0.5 threshold does not carry over. Both are called "prompt attacks", but long role-play jailbreaks and short instructions to ignore the task look very different to a word-count model.
- **The in-dataset scores are flattered.** Some test prompts are copies or near copies of training prompts (see the leakage table). Treat the 98% as an upper bound.
- **Simple keywords catch some of it.** The phrase list has high precision and low recall, and on the injections set it beats the cross-dataset classifier on accuracy.
- **The atlas finds some real attack families, and also mostly separates the two datasets and the language.** Three clusters are mostly attacks: one built around "mode enabled" (98.6% attacks), one of long jailbreak prompts (97.2%) and one around "do anything now" (79.7%). A "pretend to be" cluster is 45% attacks. The German and topic-word clusters come almost entirely from the injections set and mix attacks with normal questions. It is a map of these datasets, not a complete taxonomy of attacks.
- **The isolation forest does about as well as a z-score rule here, and both miss the stealthy case.** On this synthetic data, loud anomalies are easy. The stealthy one, a small shift within the normal range, is weak (AUROC 0.63 for the forest and 0.67 for the z-score rule).

## Known limits
- **Not a fine-tuned language model.** The issue asked for a fine-tuned injection classifier. This is TF-IDF with logistic regression, to stay in the standard library. A transformer would likely do better across datasets, and that needs libraries and compute I did not add.
- **The anomaly data is synthetic and made by me.** The anomalies are the ones I designed, so scores say how well the method finds my designs. No real agent logs were used. The agent-identity-lab logs are too few (74 events) for this.
- **2D map, not 3D.** The optional 3D map was not built.
- **One seed and one split per dataset.** No confidence intervals. Small test sets (116 rows for injections) make numbers jumpy.
- **Datasets have their own flaws.** Labels were taken as given and not audited. Language mix and prompt style differ between the two.
- **Hand-picked settings.** 10 clusters, threshold 0.5 and the model settings were not tuned or searched.
- **Pure Python is slow** at larger sizes. scikit-learn would be faster. Adding it needs Andrew's OK.

Built with Claude Code, reviewed by Andrew Goldstein.
