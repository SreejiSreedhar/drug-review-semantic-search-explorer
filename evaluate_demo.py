import json, math, argparse
from pathlib import Path
from inference import Search, load_semantic
QUERIES=[('battery','battery charge'),('audio','quiet commute headphones'),('comfort','comfortable office chair'),('delivery','shipping parcel'),('display','bright monitor screen'),('keyboard','quiet typing keys')]
def evaluate(engine, methods):
    result={}
    for method in methods:
        values=[]
        for topic,q in QUERIES:
            hits=[int(d['topic']==topic) for d in engine.search(q,method,3)]
            dcg=sum(v/math.log2(i+2) for i,v in enumerate(hits))
            values.append((sum(hits)/3,dcg/sum(1/math.log2(i+2) for i in range(3))))
        result[method]={'precision@3':sum(x[0] for x in values)/len(values),'ndcg@3':sum(x[1] for x in values)/len(values)}
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--semantic',action='store_true'); a=p.parse_args()
    engine=load_semantic() if a.semantic else Search()
    results=evaluate(engine,['TF-IDF','BM25','Semantic','Hybrid'] if a.semantic else ['TF-IDF','BM25'])
    Path('demo_metrics.json').write_text(json.dumps({'queries':len(QUERIES),'note':'Illustrative authored topic labels, not independent validation','results':results},indent=2))
