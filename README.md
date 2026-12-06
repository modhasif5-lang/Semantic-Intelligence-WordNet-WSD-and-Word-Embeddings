# Lexical Semantics with WordNet

In this project, I map the WordNet noun taxonomy, implement and evaluate five semantic similarity measures from scratch, disambiguate SemCor noun and verb senses, and investigate the ability of GloVe embeddings to capture hypernymy relationships and semantic similarity.

## Author Information

- **Name:** Mohd Asif
- **Roll Number:** MSD25009
- **Programme:** M.Sc. Data Science
- **Institute:** Indian Institute of Information Technology, Lucknow

## Run

Use Python 3.12. Allow at least 4 GB of available RAM and 1 GB of free disk space for the compulsory workflow.

I conducted the experiments using only the CPU. The first run downloads approximately 450 MB of resources, including 376 MiB for GloVe. The optional Hindi embedding download requires approximately 400 MiB of additional storage.

From the `WordNetLab` directory, execute:

```shell
python -m pip install -r requirements.txt
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=2400 WordNet_Lab_Assignment.ipynb
python -m pytest -q
```

The original LaTeX report can be rebuilt from the `report/` directory using:

```shell
tectonic report.tex
```

Tectonic retrieves its TeX bundle during the first build. The ACL style and bibliography style are bundled with the original report source, which records the observed experimental results and includes the accompanying figures.

The revised PDF report incorporates additional analysis and language corrections. Its formatting differs from the original ACL-style LaTeX report.

## Sources and Cache

| Resource | Purpose |
|---|---|
| [Princeton WordNet and NLTK data](https://www.nltk.org/nltk_data/) | WordNet 3.0 graph, SemCor, OMW 1.4, tokenizer resources, and the `ic-semcor.dat` verification reference |
| [SimLex-999, Hill et al.](https://fh295.github.io/simlex/) | Human judgments of noun semantic similarity |
| [WordSim-353 splits, Agirre et al.](https://aclanthology.org/N09-1003/) | Semantic similarity and relatedness judgments. The notebook retrieves the authors' split files from a [pinned mirror](https://github.com/wtimkey/rogue-dimensions/tree/84f4009/word_sim) |
| [wordfreq, Speer et al.](https://github.com/rspeer/wordfreq) | English surface-word frequency rankings filtered to exact WordNet noun lemmas |
| [GloVe, Pennington et al.](https://nlp.stanford.edu/projects/glove/) | 300-dimensional Wikipedia/Gigaword embeddings obtained from the [Gensim registry](https://github.com/RaRe-Technologies/gensim-data/releases/tag/glove-wiki-gigaword-300) |
| [Hindi-WS](https://github.com/syedsarfarazakhtar/Word-Similarity-Datasets-for-Indian-Languages/blob/master/Hindi-WS.txt) and [fastText Wiki vectors](https://fasttext.cc/docs/en/pretrained-vectors.html) | Optional Hindi semantic similarity experiment |

The notebook verifies the GloVe registry checksum and retains the required vectors in memory.

Downloaded resources are cached under `data/raw/`. The submission ZIP excludes this cache to reduce its size.

If direct GitHub raw downloads are unavailable, the setup uses the NLTK data CDN mirror and retrieves the OMW archive through the GitHub blob API.

If a required resource cannot be downloaded, the affected compulsory computation terminates and reports the resource name or failing URL.

## Outputs

| Path | Contents |
|---|---|
| `WordNet_Lab_Assignment.ipynb` | Executed notebook containing implementations, methodologies, experimental results, figures, and interpretations |
| `results.csv` | Unified results for Parts A–D, with non-applicable fields left blank |
| `results/part_[a-d]_results.csv` | Individual results for each assignment part |
| `results/similarity_verification.csv` | Verification of the five implemented similarity measures against NLTK using 200 synset pairs |
| `results/similarity_disagreements.csv` | Five ranked WordSim disagreements with error classifications |
| `results/wsd_error_analysis.csv` | Ten observed WSD errors, supporting evidence, and diagnoses |
| `results/supplemental_wsd/` | Independently fitted and evaluated POS-inclusive supplemental WSD experiments |
| `results/execution_times.csv` | Recorded wall-clock execution times for each part and WSD system |
| `data/processed/` | Noun depths, frequency–polysemy observations, classification pairs, and dataset split memberships |
| `figures/` | Saved experimental visualizations |
| `report/` | Academic report, original LaTeX source, and bibliography |

## Reproducibility and Interpretation

### General Experimental Settings

I use 41 as the default random seed. Inputs are sorted wherever iteration order may influence experimental decisions.

The random WSD baseline uses five random seeds, ranging from 41 to 45. Bootstrap confidence intervals are calculated using 1,000 resamples. Ties in WSD predictions are resolved using WordNet sense order.

### Part A: WordNet Taxonomy

Graph edges are directed from child synsets to parent synsets. Consequently, direct hyponym counts correspond to node in-degrees rather than out-degrees.

The 25 ranked semantic regions exclude the special `noun.Tops` category, although its statistics are reported separately.

The power-law comparison applies only to the fitted positive-degree tail. The likelihood-ratio test does not establish that the power-law distribution is superior to the log-normal distribution.

The wordfreq resource provides surface-word frequency rankings that may include non-noun uses of homographs. This limitation should be considered when interpreting the relationship between frequency rank and noun polysemy.

### Part B: Semantic Similarity

I implement five semantic similarity measures from scratch:

- Path similarity
- Wu–Palmer similarity
- Leacock–Chodorow similarity
- Resnik similarity
- Jiang–Conrath similarity

The implementations are verified against NLTK using 200 randomly selected noun synset pairs.

Both maximum-over-senses and average-over-senses aggregation are evaluated using SimLex-999 and the WordSim-353 similarity and relatedness subsets.

Jiang–Conrath achieves the highest observed Spearman correlations on the two semantic similarity benchmarks, obtaining 0.5903 on SimLex-999 nouns and 0.6613 on the WordSim-353 similarity subset.

### Part C: Word Sense Disambiguation

The primary WSD holdout follows the assignment's prescribed split of sorted SemCor file IDs.

Because the final 20% of files belong to the verb-only subcorpus, the prescribed test set contains no tagged noun tokens. Therefore, noun evaluation metrics under this protocol are undefined.

To address this limitation, I conduct a separate supplemental experiment that applies an 80/20 split independently within each SemCor subcorpus. This approach preserves file-level separation between development and test sets while enabling noun and verb evaluation.

Sense frequencies, similarity measure selection for the supplemental experiment, context-window sizes, and combined-system thresholds are fitted separately for each protocol.

Inner tuning partitions are stratified by subcorpus to ensure that both parts of speech are represented.

The manifest located at `data/processed/semcor_file_splits.csv` records each file and its assigned role under both evaluation protocols.

The supplemental results are reported separately and are not presented as results obtained from the assignment's prescribed holdout.

### Part D: Distributional Evidence

The hypernymy classification experiments use 5,000 word pairs distributed equally across four relationship categories:

- Positive hyponym–hypernym pairs
- Reversed negative pairs
- Co-hyponym negative pairs
- Random negative pairs

Although the dataset is balanced across these four categories, the binary classification task contains 25% positive examples and 75% negative examples.

Consequently, an always-negative classifier achieves a majority-class baseline accuracy of 75%.

The lexically disjoint evaluation protocol ensures that no word appears in both training and testing datasets, regardless of its position within a word pair.

The hybrid semantic similarity experiment uses standardization and weight selection based exclusively on WordSim-353, with benchmark overlap removed. WordNet, GloVe, and hybrid similarity scores are evaluated using the same covered SimLex-999 noun pairs.

The hybrid achieves a Spearman correlation of 0.5659, compared with 0.5903 for standalone WordNet and 0.3968 for standalone GloVe.

Although the hybrid significantly outperforms GloVe, it does not outperform both individual components.

The Williams test applied to tied ranks is approximate. Furthermore, repeated words across benchmark pairs may introduce dependence between observations.

## Recorded Execution Times

The following execution times were recorded using a warm cache and CPU-only computation.

| Part | Wall-clock time (seconds) |
|---|---:|
| Part A — WordNet taxonomy | 49.72 |
| Part B — Semantic similarity | 53.38 |
| Part C — Word sense disambiguation | 57.07 |
| Part C — Supplemental WSD | 54.54 |
| Part D — Distributional evidence | 11.27 |
| **Total** | **225.98** |

The total recorded execution time is approximately 3 minutes and 46 seconds, excluding initial resource downloads, environment setup, and the optional Hindi experiment.

## Hindi Bonus Experiment

The `pyiwn` version 0.0.5 initialization process returned an invalid archive, while the direct Dropbox download endpoint returned an HTTP 404 error.

To address this issue, the previously reported experiment used the published [Hindi WordNet headword projection](https://github.com/uhh-lt/hindi-wordnet-extension/tree/f7ded01) as an alternative resource.

This fallback representation merges distinct synsets that share the same headword, which may reduce semantic precision.

The previously reported Hindi experimental results are:

| Measure | Reported result |
|---|---:|
| Jointly covered holdout pairs | 55 |
| Joint vocabulary coverage | 47.0% |
| WordNet Spearman correlation | 0.056 |
| fastText Spearman correlation | 0.454 |
| Hybrid Spearman correlation | 0.445 |

These results have not been independently verified against the saved outputs of the latest notebook.

The Hindi experiment is optional and disabled by default. To attempt the original IndoWordNet implementation, install `pyiwn` version 0.0.5:

```shell
python -m pip install pyiwn==0.0.5
```

Enable the optional experiment by executing the following code before the Hindi experiment cell:

```python
import os

os.environ["WORDNETLAB_HINDI"] = "1"
```

The Hindi experiment should be executed and its outputs verified before the previously reported numerical results are treated as reproduced findings.

## Limitations

The principal limitations of this project include:

- Uneven taxonomic granularity across WordNet semantic regions.
- Part-of-speech ambiguity in surface-word frequency rankings.
- The absence of tagged noun tokens in the prescribed SemCor test split.
- Binary class imbalance in the hypernymy classification dataset.
- Dependence between benchmark observations caused by repeated words.
- Evaluation using a single seeded lexical partition.
- Unverified Hindi bonus results and the use of an alternative Hindi WordNet representation.

Future work may investigate contextual word embeddings, class-balanced classifiers, multiple lexical partitions, alternative sense aggregation strategies, and more robust statistical evaluation protocols.

## Submission

The assignment submission archive is named:

`MSD25009_WordNetLab.zip`

The archive contains the implementation, experimental results, visualizations, report, documentation, and supporting files required for reproducing the compulsory experiments.

Downloaded datasets, pretrained embedding caches, virtual environments, and unnecessary temporary files are excluded from the submission archive.
