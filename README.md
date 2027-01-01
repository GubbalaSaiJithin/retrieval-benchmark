# Hybrid Search Benchmark

Does a second search engine help you find evidence, or just change the order of the results? This project compares keyword search (BM25), embedding search (MiniLM) and a combination of the two on **300 test queries against 5,183 documents** in BEIR SciFact.

The combined search recovered **95.43%** of known relevant documents on average in the first 100 results, compared with **88.59%** for BM25. The advantage was smaller in the first ten positions. On 33 queries the combined ranking actually got worse by nDCG@10.

[Try the search playground](https://gubbalasaijithin.github.io/#lab) · [Explore all 300 queries](https://gubbalasaijithin.github.io/search-report.html) · [Case study](https://gubbalasaijithin.github.io/#hybrid-search) · [Portfolio](https://gubbalasaijithin.github.io/)

In the playground, switch between BM25 and Hybrid with three results per search. Hybrid finds a relevant paper for 220 queries, up from 210, but the only relevant paper for query 303 drops from rank 2 to rank 17.

For offline use, open [the interactive HTML report](results/index.html), choose **Download raw file** on GitHub and open the downloaded file in a browser. You can also inspect [the aggregate measurements](results/summary.json) and [all 300 query rows](results/queries.csv).

![Report showing the three rankers, aggregate scores and query outcomes](results/preview.png)

## What the numbers say

| Search method | nDCG@10 | MRR@10 | Recall@10 | Recall@100 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.6617 | 0.6276 | 0.7909 | 0.8859 |
| MiniLM | 0.6451 | 0.6047 | 0.7833 | 0.9250 |
| Reciprocal rank fusion | 0.6834 | 0.6471 | 0.8106 | 0.9543 |

The score to prioritize depends on what happens next. If a separate reranker can read 100 candidates, fusion is worth testing for its higher recall. If a person reads only the first few results, this experiment offers less reason to pay for a second index. The mean paired difference in nDCG@10 between fusion and BM25 was **+0.0217**. Its 95% bootstrap interval was **[−0.0004, +0.0438]**, which includes zero.

The report starts with the biggest losses so those cases are easy to inspect. Choose a method, filter by outcome, or sort by gain or query ID.

| Test query | First relevant rank with BM25 | MiniLM | Fusion | What happened |
| --- | ---: | ---: | ---: | --- |
| 72 | 8 | 1 | 1 | The dense index found the target early enough for fusion to promote it. |
| 660 | 1 | Outside top 100 | 8 | The relevant document received a single vote. Documents appearing in both lists overtook it. |
| 303 | 2 | Outside top 100 | 17 | A strong lexical result dropped out of the first page. |

Fusion improved nDCG@10 for **64** queries, tied BM25 for **203**, and worsened it for **33**. A tie can also mean that neither system retrieved a relevant result at that cutoff.

## Reproduce the comparison

Use Python 3.10 or 3.11 in the repository root. Start in an isolated environment.

```sh
python -m venv .venv
# macOS or Linux
source .venv/bin/activate
# Windows PowerShell, instead of the preceding line
# .\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
python -m unittest -v
python verify_results.py
```

These checks run offline once the dependencies are installed. The 16 tests use small fixtures. A separate audit recomputes aggregate scores and paired comparisons from the archived CSV and checks the interactive HTML. Neither step reruns the transformer.

For the full experiment, install the dense dependencies and run the benchmark. A CPU is sufficient. On Linux and Windows, the first command selects a CPU build of PyTorch. On macOS, skip that first command.

```sh
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dense.txt
python benchmark.py --out .cache/reproduction
```

The initial run downloads roughly 94 MB of data and model assets in addition to Python packages. Encoding can take several minutes on a laptop. The script checks SHA-256 digests before using the downloads and caches normalized vectors under `.cache/`. Only public benchmark files and model assets are requested. There are no API keys or remote inference calls.

```sh
# Inspect query text, relevant IDs, short excerpts and retrieved positions.
python -X utf8 benchmark.py --offline --inspect 660
python -X utf8 benchmark.py --offline --inspect 72

# Run again without network access, ignoring the cached embeddings.
python benchmark.py --offline --rebuild --threads 4 --out .cache/fresh

# Run BM25 alone with the base dependencies and no model download.
python benchmark.py --lexical-only
```

With no arguments, the full run writes to `results/`. The lexical run defaults to `results-bm25/`. Use `--out` to keep the archived report intact. The saved run used Python 3.10, NumPy 2.2.6, PyTorch 2.6.0 CPU and Transformers 4.56.2. Floating-point differences across hardware or package versions can change close rankings.

## Experiment design

1. **Data.** The loader reads the official BEIR test judgments, covering 300 distinct queries and 339 positive query-document pairs. Documents consist of the title followed by the abstract. The retrieval functions only receive text and IDs. No classifier, retriever or fusion weights were trained or tuned on the test labels.
2. **BM25.** An inverted index stores length-normalized token contributions. Tokenization uses Unicode word characters with case folding. Query terms are counted once. The parameters are k1 = 1.2 and b = 0.75. Documents with no matching terms receive no lexical vote.
3. **MiniLM.** A frozen pretrained model produces a 384-dimensional vector per input. The encoder truncates to 256 tokens, takes an attention-mask-weighted mean and normalizes to unit length. An exact dot-product search compares every query with every document. Late evidence may fall outside the encoder window.
4. **Fusion.** For each document in either top-100 list, sum `1 / (60 + rank)` over the lists containing it, starting ranks at one. Take the first 100 fused results. All methods use lexical document ID order for ties.
5. **Scoring.** Binary nDCG@10 rewards high-ranked positives. MRR@10 scores the first positive and assigns zero for a miss. Recall divides the count of retrieved positives by the number of known positives for each query. The averages give each query equal weight. Unjudged documents count as non-relevant. The CSV leaves the first-hit rank blank for misses in the top 100.
6. **Uncertainty.** The paired bootstrap resamples whole query-level nDCG differences 10,000 times with seed 42, reporting percentile intervals. Similar claims can be correlated, which limits the independence assumption.

This is a test of retrieving documents for a possible RAG pipeline. It cannot determine whether a retrieved abstract supports or refutes a claim, or how good a generated answer would be. The measurements cover one English-language benchmark. The pretrained encoder may have encountered overlapping material during pretraining.

## Files

| File | Responsibility |
| --- | --- |
| [assets.py](assets.py) | Pinned downloads, data integrity and parsing |
| [dense.py](dense.py) | CPU embedding inference, pooling and cache |
| [retrieval.py](retrieval.py) | Inverted index, dense ranking and fusion |
| [evaluation.py](evaluation.py) | Per-query scoring and paired bootstrap |
| [benchmark.py](benchmark.py) | CLI, inspection and export |
| [report.html](report.html) / [report.py](report.py) | Mobile-friendly interactive report |
| [test_benchmark.py](test_benchmark.py) / [verify_results.py](verify_results.py) | Offline tests and report audit |

## Sources and licenses

- The project code is provided under the [MIT License](LICENSE).
- Thakur et al. (2021), [BEIR](https://openreview.net/forum?id=wCu6T5xFjeJ). The [BEIR SciFact data card](https://huggingface.co/datasets/BeIR/scifact) lists CC BY-SA 4.0. The archive is fetched from [TU Darmstadt](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip). The distributed query IDs and derived evaluation tables are credited to this release and provided under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The repository excludes the queries, abstracts and raw judgments.
- Wadden et al. (2020), [SciFact](https://github.com/allenai/scifact). The [original license](https://github.com/allenai/scifact/blob/master/LICENSE.md) distinguishes claims and annotations (CC BY 4.0) from Semantic Scholar S2ORC abstracts (ODC-By 1.0).
- [Sentence Transformers all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Apache 2.0. The model revision is pinned in [assets.py](assets.py). The repository excludes weights and embeddings.
- Cormack, Clarke and Buettcher (2009), [Reciprocal Rank Fusion](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf).
