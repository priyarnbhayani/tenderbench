# TenderBench

A question like “When do bids close?” comes up in many tenders. In the first run, 111 of 120 questions were worded exactly the same way for more than one tender. A search across the whole collection could return a genuine deadline for the wrong contract.

TenderBench now searches one tender at a time. It’s a companion to [RFP Document Intelligence](https://github.com/priyarnbhayani/rfp-intelligence) that scores how well the system finds passages and extracts answers.

Use a separate Python environment and install dependencies with `python -m pip install -r requirements.txt`.

You can run the tests with the fictional tenders included here. For a full evaluation, bring your own tender documents and labelled passages.

## What the benchmark measures

Given a tender and a question, can a reviewer find the supporting passage in the first three results? The evaluator builds an index for each selected tender. It compares keyword search, hybrid search, reranking and adaptive routing. The default vector search uses local TF-IDF. The reference clause and risk weight are reserved for evaluation.

Run `python -m pip install pytest` and `python -m pytest -q`. The tests use fictional tenders. They check that the same question can refer to different documents and that a missing reference stops evaluation.

## Reading the results

If two passages are relevant and the first three results contain only one, hit@3 is 1 and recall@3 is 0.5. Target hit@3 asks whether the specific reference passage appeared. The evaluator counts the reference alongside positive labels from the same document. Citation overlap measures whether an answer cites labelled evidence. It cannot establish that the answer is correct.

The archived run searched across tenders. Of 120 questions, 111 shared their wording with questions about other documents. The historical column labelled recall@3 counted any match. Three methods recorded 3 hits each and adaptive routing recorded 4. In 27 cases the reference passage was absent from the positive labels. These numbers describe the original diagnostic run and cannot establish a ranking under the revised method.

## Repeating an evaluation

Place authorised inputs under `data/raw/tenders` or `data/raw/official_corpus/documents` and the matching `questions_gold.csv` and `relevance_pairs.csv` under `data/annotations`. Run `python scripts/run_full_evaluation.py` in a fresh checkout. The script writes the sample under `data/processed` and tables under `results`. Keep these files private. The sample contains answerable questions only. Evaluating refusals on unanswerable questions requires a separate set.
