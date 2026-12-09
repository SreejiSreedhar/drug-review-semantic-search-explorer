# Drug Review Semantic Search — Research Explorer

Educational NLP portfolio. Not a medical recommendation system.

## Live Application

[Launch the Review Semantic Search Explorer](https://drug-review-semantic-search-explorer.streamlit.app/)

The interactive Streamlit application demonstrates TF-IDF, BM25, Sentence Transformer semantic search and hybrid retrieval using independently created fictional nonmedical product reviews.

The live demonstration is separate from the original drug review research and does not provide medication recommendations or medical advice.

## Original research
The private research repository uses the Drugs.com Drug Review Dataset formerly listed by UCI. Original source availability and licence are not independently verified. Reference notebook: [choco, Recommendation Medicines by using a review](https://www.kaggle.com/code/chocozzz/recommendation-medicines-by-using-a-review). This release includes only selected aggregate research CSVs, not the original notebook, patient reviews, weights, embeddings or condition-level reports. The original repository remains private. Publication rights for derived aggregate results are not independently established.

47,766 cleaned reviews; 33,436 indexed training documents; 200 validation and 200 test queries. Semantic retrieval selected by validation NDCG@10 (0.5577); test NDCG@10 0.5473 versus TF-IDF 0.3724, about 47% relative improvement. Test precision@10 53.45%, recall@10 1.93%, hit rate 83%. Rating-derived sentiment logistic regression test macro F1 0.6105. Results are exported from the original research, not independently rerun. Condition matching is a weak relevance proxy; no clinical claims are supported.

## Independent live demonstration
24 newly authored fictional nonmedical product reviews. TF-IDF cosine similarity, BM25 (k1=1.5, b=0.75), pretrained [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) normalized embedding cosine similarity, and weighted RRF (BM25 0.3, semantic 0.7, constant 60). No medical inputs are needed. Queries are not intentionally persisted; hosting logs may exist. Semantic model downloads at first use; no model weights are bundled. Model availability, licence and cloud resource compatibility should be checked before public release.

## Run (Python 3.11)
```sh
pip install -r requirements.txt
python -m unittest -v
python evaluate_demo.py
streamlit run app.py
```
Optional: `python evaluate_demo.py --semantic` evaluates all methods with the actual encoder. Six authored queries and topic labels provide illustrative metrics only. Local tests use a fake encoder for semantic/hybrid plumbing; actual pretrained inference and Streamlit rendering have not been locally tested. No semantic metrics are invented. Original research latency is hardware-dependent and not a production guarantee.

## Deployment
Streamlit Community Cloud, main branch, app.py, Python 3.11. Add the actual live URL here after deployment.
