"""Independent fictional-corpus retrieval. No query persistence."""
import json, re
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
def tokens(text):
    return re.findall(r'\b\w+\b', text.lower())

class Search:
    def __init__(self, encoder=None):
        self.docs = json.loads((ROOT/'demo_corpus.json').read_text())
        self.texts = [d['text'] for d in self.docs]
        self.vectorizer = TfidfVectorizer()
        self.matrix = self.vectorizer.fit_transform(self.texts)
        self.counts = [Counter(tokens(t)) for t in self.texts]
        self.lengths = np.array([sum(c.values()) for c in self.counts])
        self.encoder = encoder
        self.embeddings = None if encoder is None else encoder.encode(self.texts, normalize_embeddings=True)
    def scores(self, query, method):
        if method == 'TF-IDF':
            return (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        if method == 'BM25':
            scores = np.zeros(len(self.docs)); n = len(scores)
            for term in set(tokens(query)):
                f = np.array([c[term] for c in self.counts]); df = np.count_nonzero(f)
                idf = np.log1p((n-df+.5)/(df+.5))
                scores += idf * f * 2.5/(f+1.5*(.25+.75*self.lengths/self.lengths.mean()))
            return scores
        if method == 'Semantic':
            if self.encoder is None: raise RuntimeError('Semantic encoder unavailable')
            return np.asarray(self.embeddings) @ self.encoder.encode([query], normalize_embeddings=True)[0]
        if method == 'Hybrid':
            fused = np.zeros(len(self.docs))
            for m,w in [('BM25',.3),('Semantic',.7)]:
                s = self.scores(query,m)
                for rank,i in enumerate(np.argsort(-s,kind='stable'),1):
                    if m == 'BM25' and s[i] <= 0: continue
                    fused[i] += w/(60+rank)
            return fused
        raise ValueError('Unknown method')
    def search(self, query, method='TF-IDF', k=5):
        if not query.strip(): return []
        if len(query)>300 or not 1<=k<=len(self.docs): raise ValueError('Invalid query length or k')
        s=self.scores(query,method)
        return [dict(self.docs[i], score=float(s[i]), overlap=sorted(set(tokens(query)) & set(tokens(self.texts[i])))) for i in np.argsort(-s,kind='stable')[:k] if method not in ('TF-IDF','BM25') or s[i]>0]

def load_semantic():
    from sentence_transformers import SentenceTransformer
    return Search(SentenceTransformer(MODEL, device='cpu', trust_remote_code=False))
