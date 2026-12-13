"""Headline scoring using fixed model revisions and local output files."""
import csv
import io
import json
import importlib.metadata
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[1]
INPUT = PROJECT / 'data/gdelt_headlines_20190923_20260921_merged/exports'
HEADLINES = INPUT / 'headlines.csv'
OUT = PROJECT / 'data/local_only/rescored'
MODELS = PROJECT / 'data/local_only/rescore_models'
BATCH = 16
CRUDE_SHA = 'b1982ba549a71dae81f617b9f6339f3300813a3ebd7a1939506edc7997a0dcfd'
VOCAB_SHA = '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3'
FINBERT_SHA = 'e5897858ff819aad7629b96ce521ae5477952d03634ef5dd30ed2d76357a9f00'
def fingerprint(path):
    import hashlib
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''): h.update(part)
    return h.hexdigest()

def input_rows():
    with HEADLINES.open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
    with (INPUT/'coverage.csv').open(newline='',encoding='utf-8') as f: coverage=list(csv.DictReader(f))
    if not rows or not coverage or any(not x['headline'] or not x['batch_date_utc'] for x in rows): raise ValueError('invalid input')
    dates=[x['batch_date_utc'] for x in coverage]
    if len(set(dates))!=len(dates) or any(x['batch_date_utc'] not in dates for x in rows): raise ValueError('invalid coverage dates')
    return rows,coverage

def expected_job():
    paths={'crude_weights':MODELS/'crude/crude_bert_model.bin','crude_config':MODELS/'crude/config.json',
           'crude_vocab':MODELS/'tokenizer/vocab.txt','finbert_weights':MODELS/'finbert/model.safetensors',
           'finbert_config':MODELS/'finbert/config.json','finbert_vocab':MODELS/'finbert/vocab.txt'}
    hashes={name:fingerprint(path) for name,path in paths.items()}
    if hashes['crude_weights']!=CRUDE_SHA or hashes['crude_vocab']!=VOCAB_SHA: raise ValueError('CrudeBERT weight or vocabulary hash mismatch')
    if hashes['finbert_weights']!=FINBERT_SHA: raise ValueError('FinBERT weight hash mismatch')
    return {'version':1,'headline_sha256':fingerprint(HEADLINES),
            'coverage_sha256':fingerprint(INPUT/'coverage.csv'),'model_sha256':hashes,
            'crude_model':'Captain-1337/CrudeBERT@a1cd8d1e58c01fcc350f04755e18e04e53d367ac',
            'crude_tokenizer':'google-bert/bert-base-uncased@86b5e0934494bd15c9632b12f734a8a67f723594',
            'finbert_model':'ProsusAI/finbert@0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031',
            'score':'positive probability minus negative probability','max_tokens':64,'batch_size':BATCH,
            'framework_versions':{'torch':importlib.metadata.version('torch'),'transformers':importlib.metadata.version('transformers')},
            'label_order':['positive','negative','neutral'],
            'day':'UTC GDELT batch day, not article publication date'}

def validate_inputs(job):
    if not job or job['headline_sha256']!=fingerprint(HEADLINES) or job['coverage_sha256']!=fingerprint(INPUT/'coverage.csv'):
        raise ValueError('input differs from scoring job')

def csv_write(path,fields,rows):
    output=io.StringIO(newline='');w=csv.DictWriter(output,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
    path.write_bytes(output.getvalue().encode('utf-8'))

def export(rows,coverage,scored):
    output=[]; by_day={}
    for row in rows: by_day.setdefault(row['batch_date_utc'],{'total':0,'scores':[]})['total']+=1
    for value in scored:
        row=rows[value['index']];cp=value['crude'];fp=value['finbert']
        cs=cp[0]-cp[1];fs=fp[0]-fp[1]
        by_day[row['batch_date_utc']]['scores'].append((cs,fs))
        output.append({'index':value['index'],**row,'crude_positive':cp[0],'crude_negative':cp[1],'crude_neutral':cp[2],
                       'crude_score':cs,'finbert_positive':fp[0],'finbert_negative':fp[1],'finbert_neutral':fp[2],
                       'finbert_score':fs,'crude_truncated':value['crude_truncated'],'finbert_truncated':value['finbert_truncated']})
    daily=[]
    for c in coverage:
        x=by_day.get(c['batch_date_utc'],{'total':0,'scores':[]});v=x['scores'];n=len(v)
        daily.append({'batch_date_utc':c['batch_date_utc'],'headlines_total':x['total'],'headlines_scored':n,
                      'scoring_status':'complete' if n==x['total'] else 'in_progress',
                      'coverage_status':c['coverage_status'],'batches_success':c['success'],'batches_deferred':c['deferred'],
                      'batches_abandoned':c['abandoned'],'batches_pending':c['pending'],
                      'mean_crudebert_score':sum(y[0] for y in v)/n if n else '',
                      'mean_finbert_score':sum(y[1] for y in v)/n if n else ''})
    csv_write(OUT/'headline_scores.csv',['index','headline','batch_date_utc','publisher','crude_positive','crude_negative','crude_neutral','crude_score','finbert_positive','finbert_negative','finbert_neutral','finbert_score','crude_truncated','finbert_truncated'],output)
    csv_write(OUT/'daily_sentiment.csv',['batch_date_utc','headlines_total','headlines_scored','scoring_status','coverage_status','batches_success','batches_deferred','batches_abandoned','batches_pending','mean_crudebert_score','mean_finbert_score'],daily)

def load_models():
    import torch
    from transformers import BertConfig,BertForSequenceClassification,BertTokenizer
    torch.set_num_threads(2)
    config=BertConfig.from_json_file(str(MODELS/'crude/config.json'))
    if config.label2id!={'positive':0,'negative':1,'neutral':2}: raise ValueError('unexpected CrudeBERT label order')
    config.id2label={0:'positive',1:'negative',2:'neutral'}
    crude=BertForSequenceClassification(config)
    weights=torch.load(MODELS/'crude/crude_bert_model.bin',map_location='cpu',weights_only=True)
    weights.pop('bert.embeddings.position_ids',None);crude.load_state_dict(weights,strict=True);crude.eval()
    ct=BertTokenizer(vocab_file=str(MODELS/'tokenizer/vocab.txt'),do_lower_case=True)
    fc=BertConfig.from_json_file(str(MODELS/'finbert/config.json'))
    if fc.label2id!={'positive':0,'negative':1,'neutral':2}: raise ValueError('unexpected FinBERT label order')
    fin=BertForSequenceClassification.from_pretrained(str(MODELS/'finbert'),config=fc,local_files_only=True);fin.eval()
    ft=BertTokenizer(vocab_file=str(MODELS/'finbert/vocab.txt'),do_lower_case=True)
    return torch,crude,ct,fin,ft

def infer(models,titles,start):
    torch,crude,ct,fin,ft=models
    def predict(model,tok):
        trunc=[len(tok.encode(t,add_special_tokens=True,truncation=False))>64 for t in titles]
        tokens=tok(titles,return_tensors='pt',padding=True,truncation=True,max_length=64)
        with torch.inference_mode(): p=torch.softmax(model(**tokens).logits,dim=-1).tolist()
        return p,trunc
    cp,ctt=predict(crude,ct);fp,ftt=predict(fin,ft)
    return [{'index':start+i,'crude':c,'finbert':f,'crude_truncated':a,'finbert_truncated':b} for i,(c,f,a,b) in enumerate(zip(cp,fp,ctt,ftt))]
