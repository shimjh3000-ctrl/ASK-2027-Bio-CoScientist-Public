import argparse
import json
from pathlib import Path
from .engine import Ledger,register,ingest,conclude,graph,sample_size,checkpoint,history,render_report
from .extensions import (text_check,split_claims,learn_rule,adopt_rule,predict,
                         timestamp_request,timestamp_verify,run_extractor,doi_check,timestamp_submit,
                         score_check,doc_check,stats_check,ledger_compare,audit_html)


def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def main():
    p=argparse.ArgumentParser(description='Evidence-bounded verification, not a universal truth oracle')
    p.add_argument('--db',default='local-data/ledger.sqlite')
    s=p.add_subparsers(dest='cmd',required=True)
    a=s.add_parser('register'); a.add_argument('spec')
    a=s.add_parser('ingest'); a.add_argument('plan'); a.add_argument('csv'); a.add_argument('--source',required=True)
    a.add_argument('--extraction',help='extraction record id from the extract command')
    a=s.add_parser('conclude'); a.add_argument('plan')
    a=s.add_parser('verify'); a.add_argument('--head')
    a=s.add_parser('text'); a.add_argument('input')
    a=s.add_parser('split'); a.add_argument('file')
    a=s.add_parser('graph'); a.add_argument('input')
    a=s.add_parser('learn'); a.add_argument('training')
    a=s.add_parser('adopt'); a.add_argument('candidate'); a.add_argument('holdout')
    a=s.add_parser('predict'); a.add_argument('candidate'); a.add_argument('value',type=float)
    a=s.add_parser('timestamp-request'); a.add_argument('plan'); a.add_argument('out')
    a=s.add_parser('timestamp-verify'); a.add_argument('request'); a.add_argument('response'); a.add_argument('ca')
    a.add_argument('--chain')
    a=s.add_parser('extract'); a.add_argument('raw'); a.add_argument('script'); a.add_argument('out')
    a=s.add_parser('samplesize')
    a.add_argument('--delta',type=float,required=True); a.add_argument('--sd',type=float,required=True)
    a.add_argument('--power',type=float,default=0.8); a.add_argument('--alpha',type=float,default=0.05)
    a=s.add_parser('checkpoint'); a.add_argument('out')
    a=s.add_parser('history'); a.add_argument('plan')
    a=s.add_parser('explain'); a.add_argument('evaluation')
    a=s.add_parser('report'); a.add_argument('plan'); a.add_argument('out'); a.add_argument('--pdf',action='store_true')
    a=s.add_parser('score-check'); a.add_argument('input')
    a=s.add_parser('doc-check'); a.add_argument('input')
    a=s.add_parser('stats-check'); a.add_argument('input')
    a=s.add_parser('ledger-compare'); a.add_argument('other_db')
    a=s.add_parser('audit-html'); a.add_argument('out')
    a=s.add_parser('doi-check'); a.add_argument('doi')
    a=s.add_parser('timestamp-submit'); a.add_argument('request'); a.add_argument('tsa_url'); a.add_argument('out')
    a.add_argument('--allow-http',action='store_true',help='allow plaintext HTTP TSA (e.g. http://timestamp.digicert.com)')
    x=p.parse_args(); Path(x.db).parent.mkdir(parents=True,exist_ok=True); l=Ledger(x.db)
    try:
        if x.cmd=='register': out={'plan_id':register(l,load(x.spec))}
        elif x.cmd=='ingest': out={'evidence_id':ingest(l,x.plan,x.csv,x.source,x.extraction)}
        elif x.cmd=='conclude': out=conclude(l,x.plan)
        elif x.cmd=='verify': out={'head':l.verify(x.head)}
        elif x.cmd=='text':
            data=load(x.input); out=text_check(data['claims'],data['sources']); out['record_id']=l.add('text_evaluation',{'input':data,'result':out})
        elif x.cmd=='split': out=split_claims(Path(x.file).read_text(encoding='utf-8'))
        elif x.cmd=='graph':
            data=load(x.input); out=graph(data['nodes'],data['evidence_ids']); l.add('graph_evaluation',{'input':data,'result':out})
        elif x.cmd=='learn': out={'candidate_id':learn_rule(l,load(x.training))}
        elif x.cmd=='adopt': out=adopt_rule(l,x.candidate,load(x.holdout))
        elif x.cmd=='predict': out=predict(l,x.candidate,x.value)
        elif x.cmd=='timestamp-request': out=timestamp_request(l,x.plan,x.out)
        elif x.cmd=='timestamp-verify': out=timestamp_verify(l,x.request,x.response,x.ca,x.chain)
        elif x.cmd=='extract': out=run_extractor(l,x.raw,x.script,x.out)
        elif x.cmd=='samplesize': out=sample_size(x.delta,x.sd,x.power,x.alpha)
        elif x.cmd=='checkpoint': out=checkpoint(l,x.out)
        elif x.cmd=='history': out=history(l,x.plan)
        elif x.cmd=='explain':
            rec=l.get(x.evaluation,'evaluation'); out=rec['body']
        elif x.cmd=='report': out=render_report(l,x.plan,x.out,x.pdf)
        elif x.cmd=='score-check':
            d=load(x.input); out=score_check(l,d['responses'],d['key'],d.get('rule'),d.get('claimed'))
        elif x.cmd=='doc-check':
            d=load(x.input); out=doc_check(l,d['text'],d.get('defined'))
        elif x.cmd=='stats-check':
            d=load(x.input); out=stats_check(l,d['statistic'],d['data'],d.get('claimed'))
        elif x.cmd=='ledger-compare':
            from .engine import Ledger as _L; out=ledger_compare(l,_L(x.other_db))
        elif x.cmd=='audit-html': out=audit_html(l,x.out)
        elif x.cmd=='doi-check': out=doi_check(l,x.doi)
        elif x.cmd=='timestamp-submit': out=timestamp_submit(l,x.request,x.tsa_url,x.out,x.allow_http)
        print(json.dumps(out,ensure_ascii=False,indent=2))
    finally:
        l.db.close()


if __name__=='__main__':
    main()
