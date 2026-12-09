import unittest
import numpy as np
from inference import Search
from evaluate_demo import evaluate
class FakeEncoder:
    def encode(self,texts,normalize_embeddings=True):
        return np.array([[1.,0.] if 'battery' in t.lower() else [0.,1.] for t in texts])
class Tests(unittest.TestCase):
    def setUp(self): self.s=Search()
    def test_corpus(self): self.assertEqual(len({d['id'] for d in self.s.docs}),24)
    def test_tfidf(self): self.assertEqual(self.s.search('battery','TF-IDF')[0]['topic'],'battery')
    def test_bm25(self): self.assertEqual(self.s.search('battery','BM25')[0]['topic'],'battery')
    def test_empty(self): self.assertEqual(self.s.search(' '),[])
    def test_unknown(self): self.assertEqual(self.s.search('zzzzqqqq'),[])
    def test_invalid(self):
        with self.assertRaises(ValueError): self.s.search('x',k=0)
    def test_semantic_missing(self):
        with self.assertRaises(RuntimeError): self.s.search('battery','Semantic')
    def test_semantic_plumbing(self): self.assertEqual(Search(FakeEncoder()).search('battery','Semantic')[0]['topic'],'battery')
    def test_hybrid_plumbing(self): self.assertEqual(Search(FakeEncoder()).search('battery','Hybrid')[0]['topic'],'battery')
    def test_metrics(self):
        for row in evaluate(self.s,['TF-IDF','BM25']).values():
            self.assertTrue(all(0<=v<=1 for v in row.values()))
if __name__=='__main__': unittest.main()
