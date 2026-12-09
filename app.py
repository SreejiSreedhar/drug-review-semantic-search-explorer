from pathlib import Path
import json
import pandas as pd
import streamlit as st
from inference import Search, load_semantic
from evaluate_demo import evaluate
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='Review Semantic Search Explorer',page_icon='🔎',layout='wide')
st.title('Review Semantic Search Explorer')
st.caption('Project 6 | NLP and information retrieval research')
st.info('Educational research only. Live search uses fictional nonmedical product reviews, not patient reviews or medication advice.')
@st.cache_data
def report(name):
    path = ROOT / 'reports' / f'{name}.csv'
    return pd.read_csv(path if path.exists() else ROOT / f'{name}.csv')
@st.cache_resource
def lexical(): return Search()
@st.cache_resource
def semantic(): return load_semantic()
page=st.sidebar.radio('Explore',['Overview','Review Analytics','Sentiment Intelligence','Retrieval Model Comparison','Retrieval Evaluation','Live Semantic Search','Explainable and Responsible AI'])
if page=='Overview':
    a,b,c=st.columns(3); a.metric('Cleaned research reviews','47,766'); b.metric('Indexed training reviews','33,436'); c.metric('Semantic test NDCG@10','0.5473')
    st.write('Original research compares lexical and semantic retrieval with validation-based selection. The live demo is independent.')
    st.dataframe(report('data_quality'),hide_index=True)
elif page=='Review Analytics':
    st.subheader('Training-only rating-derived sentiment'); st.bar_chart(report('sentiment_summary').set_index('Sentiment')['Count']); st.dataframe(report('review_length_summary'),hide_index=True)
elif page=='Sentiment Intelligence':
    st.write('Ratings are proxy labels, not independently annotated sentiment.')
    st.bar_chart(report('sentiment_test_results').set_index('Model')[['Accuracy','Macro_F1']], stack=False)
    st.dataframe(report('sentiment_test_results'), hide_index=True)
elif page=='Retrieval Model Comparison':
    st.write('Semantic retrieval was selected on validation NDCG@10, before test evaluation.'); st.bar_chart(report('retrieval_test_results').set_index('Method')['NDCG@10']); st.dataframe(report('retrieval_validation_results'),hide_index=True)
elif page=='Retrieval Evaluation':
    st.dataframe(report('retrieval_test_results'),hide_index=True); st.bar_chart(report('retrieval_latency').set_index('Method')['Median_Latency_MS']); st.caption('Original 15-query latency benchmark; not production performance.'); st.dataframe(report('retrieval_robustness'),hide_index=True)
elif page=='Live Semantic Search':
    st.warning('Use fictional product queries only. Do not enter personal or medical information. Hosting infrastructure may log activity.')
    q=st.text_input('Search fictional reviews','battery charge',max_chars=300); m=st.selectbox('Ranking method',['TF-IDF','BM25','Semantic','Hybrid']); k=st.slider('Maximum results',1,10,3)
    if st.button('Search'):
        try:
            with st.spinner('Loading search engine and ranking documents…'):
                engine=semantic() if m in ('Semantic','Hybrid') else lexical(); results=engine.search(q,m,k)
            if not results: st.info('No matching results.')
            for i,d in enumerate(results,1):
                st.markdown(f"**{i}. {d['topic'].title()} — {d['id']}**"); st.write(d['text']); st.caption(f"Ranking score: {d['score']:.4f} | Shared words: {', '.join(d['overlap']) or 'none'}")
            st.caption('Scores are ranking signals, not probabilities. Semantic and hybrid search can return unrelated documents.')
        except Exception:
            st.error('Search engine could not initialise or run. Try TF-IDF or BM25; semantic search requires access to the pretrained model.')
    st.subheader('Independent fictional demo evaluation'); st.json(json.loads((ROOT/'demo_metrics.json').read_text()))
    if st.button('Evaluate all four methods'):
        try:
            with st.spinner('Loading encoder and evaluating six authored queries…'): st.json(evaluate(semantic(),['TF-IDF','BM25','Semantic','Hybrid']))
        except Exception: st.error('Semantic evaluation unavailable. No substitute scores are reported.')
else:
    st.write('TF-IDF uses weighted term overlap; BM25 adjusts for term frequency and document length; semantic retrieval uses cosine similarity of pretrained embeddings; hybrid combines ranks with weighted reciprocal rank fusion. Shared words are descriptive, not causal explanations.')
    st.write('Original research uses condition-label relevance as a weak proxy. Reviews are subjective, dataset rights remain unverified, and clinical effectiveness cannot be inferred. No patient reviews, research embeddings or model weights are included. The fictional demo is small and not externally validated.')
