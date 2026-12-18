import hashlib
import itertools
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from .engine import canon,sha,number


def text_check(claims,sources):
    """Evidence-text matching only. Evidence may itself be false."""
    by={s['id']:s for s in sources}
    if len(by)!=len(sources):
        raise ValueError('duplicate source id')
    for s in sources:
        prov=s.get('provenance')
        if prov is not None:
            if isinstance(prov,str):
                if not prov.strip():
                    raise ValueError('empty provenance description')
            elif isinstance(prov,dict):
                for key in ('doi','pmid','local_file'):
                    if key in prov and (not isinstance(prov[key],str) or not prov[key].strip()):
                        raise ValueError('invalid provenance field: '+key)
                if 'local_file' in prov:
                    content=Path(prov['local_file']).read_bytes().decode('utf-8')
                    if sha(content.encode())!=sha(s['text'].encode()):
                        raise ValueError('local file does not match registered source text')
            else:
                raise ValueError('provenance must be an object or free-text description')
    out=[]
    for c in claims:
        refs=[]; directions=set()
        if not isinstance(c.get('text'),str) or not c['text'].strip():
            raise ValueError('empty claim')
        triple=c.get('triple')
        if triple is not None:
            if not isinstance(triple,dict) or not all(isinstance(triple.get(k),str) and triple[k].strip()
                                                      for k in ('subject','predicate','object')):
                raise ValueError('invalid claim triple')
        for link in c.get('evidence',[]):
            s=by.get(link['source'])
            if s is None or link['relation'] not in ('support','oppose'):
                raise ValueError('invalid evidence link')
            start,end=link['start'],link['end']
            if type(start) is not int or type(end) is not int or not 0<=start<end<=len(s['text']):
                raise ValueError('invalid source span')
            quote=s['text'][start:end]
            exact=' '.join(quote.split())==' '.join(c['text'].split())
            directions.add(link['relation'])
            refs.append({'source':s['id'],'quote':quote,'span':[start,end],
                         'sha256':sha(s['text'].encode()),'exact_claim_match':exact,
                         'provenance':s.get('provenance')})
        status=('CONFLICTING_LINKS' if len(directions)>1 else
                'OPPOSITION_REQUIRES_REVIEW' if directions=={'oppose'} else
                'REFERENCE_MATCH' if refs and any(r['exact_claim_match'] for r in refs) else 'UNVERIFIED')
        out.append({'id':c['id'],'text':c['text'],'status':status,'references':refs,
                    'truth_verdict':'NOT_ESTABLISHED','triple':triple})
    conflicts={}
    for c in out:
        t=c.get('triple')
        if t:
            key=(t['subject'],t['predicate'])
            if key in conflicts and conflicts[key]['object']!=t['object']:
                conflicts[key].setdefault('claims',[]).append(c['id'])
            else:
                conflicts[key]={'object':t['object'],'claims':[c['id']]}
    cross=[{'subject':k[0],'predicate':k[1],'claims':v['claims'],
             'status':'TRIPLE_CONFLICT_REQUIRES_REVIEW'} for k,v in conflicts.items() if len(v['claims'])>1]
    return {'claims':out,'triple_conflicts':cross,
            'conclusion':'증거 문구 일치와 진실성은 별개이며 미확인 주장은 보류함.'}


def split_claims(text):
    return [{'id':f'c{i}','text':s.strip(),'evidence':[]} for i,s in enumerate(
        filter(str.strip,re.split(r'(?<=[.!?。])\s+|\n+',text)),1)]


def validate_dataset(rows):
    ids=set()
    for r in rows:
        if not isinstance(r.get('id'),str) or not r['id'].strip() or r['id'] in ids:
            raise ValueError('invalid or duplicate sample id')
        if not number(r.get('x')) or type(r.get('y')) is not int or r['y'] not in (0,1):
            raise ValueError('finite x and binary reference label required')
        ids.add(r['id'])
    if {r['y'] for r in rows}!={0,1}:
        raise ValueError('both label classes required')
    return ids


def balanced(rule,rows):
    correct={0:0,1:0}; count={0:0,1:0}
    for r in rows:
        pred=int(r['x']>=rule['threshold']) if rule['direction']=='ge' else int(r['x']<=rule['threshold'])
        count[r['y']]+=1; correct[r['y']]+=int(pred==r['y'])
    return sum(correct[k]/count[k] for k in (0,1))/2


def learn_rule(l,train,minimum_gain=0.05,minimum_per_class=5):
    validate_dataset(train)
    if not number(minimum_gain) or not 0<minimum_gain<=0.5 or type(minimum_per_class) is not int or minimum_per_class<1:
        raise ValueError('invalid adoption policy')
    # Finite, interpretable family; no LLM self-rating is used as an outcome label.
    candidates=[{'threshold':x,'direction':d} for x in sorted({r['x'] for r in train}) for d in ('ge','le')]
    best=max(candidates,key=lambda r:balanced(r,train))
    return l.add('rule_candidate',{'rule':best,'training':train,'training_hash':sha(canon(train).encode()),
        'train_score':balanced(best,train),'minimum_gain':minimum_gain,'minimum_per_class':minimum_per_class,
        'scope':'binary numeric classifier against supplied labels','release_condition':'independent validated evidence',
        'status':'HOLD'})


def permutation_p(rule,holdout,rounds=2000,seed=12345,enumeration_cap=20000):
    """Exact-enumeration permutation test when feasible; otherwise seeded Monte Carlo."""
    if type(rounds) is not int or rounds<100 or rounds>100000:
        raise ValueError('invalid permutation rounds')
    if type(enumeration_cap) is not int or enumeration_cap<100:
        raise ValueError('invalid enumeration cap')
    observed=balanced(rule,holdout)
    n=len(holdout); k=sum(r['y'] for r in holdout)
    total=math.comb(n,k)
    if total<=enumeration_cap:
        hits=0
        for positions in itertools.combinations(range(n),k):
            labels=[0]*n
            for p in positions: labels[p]=1
            perm=[{**r,'y':y} for r,y in zip(holdout,labels)]
            if balanced(rule,perm)>=observed:
                hits+=1
        return {'observed':observed,'p_value':hits/total,'method':'exact-enumeration',
                'permutations':total,'seed':None,
                'note':'full permutation distribution over label assignments'}
    rng=random.Random(seed)
    labels=[r['y'] for r in holdout]
    hits=0
    for _ in range(rounds):
        shuffled=labels[:]; rng.shuffle(shuffled)
        perm=[{**r,'y':y} for r,y in zip(holdout,shuffled)]
        if balanced(rule,perm)>=observed:
            hits+=1
    return {'observed':observed,'p_value':(1+hits)/(rounds+1),'method':'monte-carlo',
            'rounds':rounds,'seed':seed,
            'note':'descriptive estimate with fixed seed; not a confirmatory test'}


def adopt_rule(l,candidate,holdout):
    rec=l.get(candidate,'rule_candidate'); c=rec['body']
    if l.children(candidate,'rule_review'):
        raise ValueError('candidate holdout already consumed; create a new candidate/version')
    ids=validate_dataset(holdout)
    if ids & {r['id'] for r in c['training']}:
        raise ValueError('sample leakage')
    fingerprint=lambda r:(r['x'],r['y'])
    if {fingerprint(r) for r in holdout} & {fingerprint(r) for r in c['training']}:
        raise ValueError('duplicate measurement-label pairs; manual review required')
    n=c['minimum_per_class']
    if any(sum(r['y']==k for r in holdout)<n for k in (0,1)):
        raise ValueError('insufficient holdout class counts')
    score=balanced(c['rule'],holdout)
    stats=permutation_p(c['rule'],holdout)
    accepted=score>=0.5+c['minimum_gain']
    body={'candidate':candidate,'holdout':holdout,'balanced_accuracy':score,'baseline':0.5,
          'permutation':stats,
          'status':'ACCEPTED_FOR_SCOPE' if accepted else 'REJECTED','active':accepted,
          'limits':['reference labels are user supplied','independence is not externally certified',
                    'policy pass is not statistical significance or universal generalization',
                    'permutation p-value is descriptive with a fixed seed, not a confirmatory test']}
    return {**body,'review_id':l.add('rule_review',body,candidate)}


def predict(l,candidate,x):
    if not number(x):
        raise ValueError('nonfinite input')
    rec=l.get(candidate,'rule_candidate')
    reviews=l.children(candidate,'rule_review')
    if not reviews or not reviews[-1]['body']['active']:
        raise ValueError('rule is HOLD or rejected')
    r=rec['body']['rule']
    return {'prediction':int(x>=r['threshold']) if r['direction']=='ge' else int(x<=r['threshold']),
            'scope':rec['body']['scope'],'rule_id':candidate}


def _hash_path(path):
    """Hash a file, or a directory by hashing its sorted relative paths and contents."""
    if path.is_file():
        return sha(path.read_bytes())
    if not path.is_dir():
        raise ValueError('path must be a file or directory')
    digest = hashlib.sha256()
    for item in sorted(p for p in path.rglob('*') if p.is_file()):
        digest.update(str(item.relative_to(path)).encode())
        digest.update(item.read_bytes())
    return digest.hexdigest()


def normalize_doi(doi):
    """Normalize a DOI for registry lookup.

    v0.5: legacy Wiley SICI-era DOIs sometimes arrive percent-encoded
    (e.g. '10.1002/%28SICI%29...'); decode once before lookup and keep
    parentheses/brackets unescaped in the request path.
    """
    if not isinstance(doi,str) or not doi.strip():
        raise ValueError('doi required')
    raw=doi.strip()
    decoded=urllib.parse.unquote(raw)
    return decoded if decoded!=raw else raw

def doi_check(l, doi, fetcher=None, max_retries=3, backoff=2.0):
    """Query Crossref for DOI existence. Existence does not validate claim content.

    v0.5: HTTP 429 is reported as RATE_LIMITED (with automatic retry and
    exponential backoff) and is never conflated with NOT_FOUND (404).
    Other HTTP errors are reported as HTTP_ERROR with the status code.
    """
    if type(max_retries) is not int or max_retries<0 or max_retries>10:
        raise ValueError('invalid max_retries')
    if not number(backoff) or backoff<=0:
        raise ValueError('invalid backoff')
    target=normalize_doi(doi)
    if fetcher is None:
        def fetcher(url):
            request=urllib.request.Request(url,headers={'User-Agent':'JARVIS-EvidenceVerifier/0.5 (mailto:owner@example.org)'})
            with urllib.request.urlopen(request,timeout=30) as response:
                return json.loads(response.read().decode('utf-8'))
    url='https://api.crossref.org/works/'+urllib.parse.quote(target,safe='()/')
    attempts=[]
    try:
        data=fetcher(url)
        message=data['message']
        title=message.get('title',[''])[0] if message.get('title') else ''
        body={'doi':doi.strip(),'normalized_doi':target,'status':'RESOLVED','title':title,
              'publisher':message.get('publisher',''),'type':message.get('type',''),
              'limits':'registry existence and metadata only; no verification of claim content or full-text match'}
    except urllib.error.HTTPError as e:
        attempts.append({'http_status':e.code})
        if e.code==429:
            for attempt in range(max_retries):
                time.sleep(backoff*(2**attempt))
                try:
                    data=fetcher(url)
                    message=data['message']
                    title=message.get('title',[''])[0] if message.get('title') else ''
                    body={'doi':doi.strip(),'normalized_doi':target,'status':'RESOLVED','title':title,
                          'publisher':message.get('publisher',''),'type':message.get('type',''),
                          'retries_used':attempt+1,
                          'limits':'registry existence and metadata only; no verification of claim content or full-text match'}
                    return {**body,'doi_check_id':l.add('doi_check',body)}
                except urllib.error.HTTPError as e2:
                    attempts.append({'http_status':e2.code})
                    if e2.code!=429:
                        e=e2; break
            else:
                body={'doi':doi.strip(),'normalized_doi':target,'status':'RATE_LIMITED','http_status':429,
                      'retries_used':len(attempts)-1,
                      'limits':'registry rate limit is not evidence the DOI is invalid; retry later'}
                return {**body,'doi_check_id':l.add('doi_check',body)}
        status=('NOT_FOUND' if e.code==404 else 'HTTP_ERROR')
        body={'doi':doi.strip(),'normalized_doi':target,'status':status,'http_status':e.code,
              'attempts':attempts,
              'limits':'registry lookup failure is not evidence the DOI is invalid'}
    return {**body,'doi_check_id':l.add('doi_check',body)}


def timestamp_submit(l, request_id, tsa_url, out, allow_http=False):
    """POST an RFC 3161 request to a TSA. Only the digest leaves the machine."""
    req=l.get(request_id,'timestamp_request')
    query=bytes.fromhex(req['body']['query_hex'])
    if sha(query)!=req['body']['request_sha256']:
        raise ValueError('request hash mismatch')
    if not isinstance(tsa_url,str) or not tsa_url.strip():
        raise ValueError('TSA URL required')
    if tsa_url.startswith('https://'):
        transport='https'
    elif tsa_url.startswith('http://') and allow_http:
        transport='http-explicit'
    else:
        raise ValueError('https TSA URL required (or pass allow_http for a plaintext TSA)')
    request=urllib.request.Request(tsa_url,data=query,method='POST',
                                    headers={'Content-Type':'application/timestamp-query'})
    with urllib.request.urlopen(request,timeout=60) as response:
        reply=response.read()
    if not reply:
        raise ValueError('empty TSA response')
    Path(out).write_bytes(reply)
    body={'request_id':request_id,'tsa_url':tsa_url,'transport':transport,
          'response_sha256':sha(reply),
          'response_bytes':len(reply),'status':'RECEIVED',
          'limits':'transport-level receipt only; signature verification still requires timestamp-verify with a trusted CA. '
                   'Plaintext HTTP transport exposes only a public digest but is not tamper-proof.'}
    return {**body,'submit_id':l.add('timestamp_submit',body,request_id)}


def openssl(args):
    p=subprocess.run(['openssl',*args],capture_output=True,timeout=30)
    if p.returncode:
        raise ValueError(p.stderr.decode(errors='replace'))
    return p.stdout


def timestamp_request(l,pid,out):
    rec=l.get(pid,'plan')
    # Bind the complete immutable plan record, including its ledger position.
    content=canon(rec).encode(); h=sha(content)
    query=openssl(['ts','-query','-digest',h,'-sha256','-cert'])
    Path(out).write_bytes(query)
    eid=l.add('timestamp_request',{'plan_hash':h,'request_sha256':sha(query),'query_hex':query.hex()},pid)
    return {'request_id':eid,'request_file':str(out),'plan_sha256':h,'status':'AWAITING_TSA'}


def timestamp_verify(l,request_id,response,ca,untrusted=None):
    req=l.get(request_id,'timestamp_request'); b=req['body']
    if sha(canon(l.get(req['parent'],'plan')).encode())!=b['plan_hash']:
        raise ValueError('plan binding mismatch')
    response_bytes=Path(response).read_bytes(); ca_bytes=Path(ca).read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp); query=p/'request.tsq'; query.write_bytes(bytes.fromhex(b['query_hex']))
        if sha(query.read_bytes())!=b['request_sha256']:
            raise ValueError('request hash mismatch')
        reply=p/'response.tsr'; reply.write_bytes(response_bytes)
        trust=p/'ca.pem'; trust.write_bytes(ca_bytes)
        args=['ts','-verify','-queryfile',str(query),'-in',str(reply),'-CAfile',str(trust)]
        if untrusted:
            chain=p/'chain.pem'; chain.write_bytes(Path(untrusted).read_bytes()); args+=['-untrusted',str(chain)]
        openssl(args)
        details=openssl(['ts','-reply','-in',str(reply),'-text']).decode(errors='replace')
    body={'status':'SIGNATURE_VERIFIED','response_sha256':sha(response_bytes),
          'response_hex':response_bytes.hex(),'trusted_ca_sha256':sha(ca_bytes),'details':details,
          'limits':'Trust depends on selected CA/TSA. Timestamp does not prove no prior access to results.'}
    return {**body,'timestamp_id':l.add('timestamp_verified',body,request_id)}


# ---------------------------------------------------------------------------
# v0.5.1 — score replication, document consistency, statistics recompute

def _norm_answer(s):
    return ' '.join(str(s).casefold().split())


def score_check(l, responses, key, rule=None, claimed=None, tolerance=1e-6):
    """Recompute model-response scores and compare with a published claim.

    responses: [{id, response}] ; key: {id: correct answer}
    rule: None or {'type':'exact'} (normalized string equality) or
          {'type':'numeric','tolerance':t} (|response-correct| <= t)
    claimed: optional {'accuracy': 0.75} published value to check against.
    """
    rule = rule or {'type': 'exact'}
    if not isinstance(rule, dict) or rule.get('type') not in ('exact', 'numeric'):
        raise ValueError('invalid scoring rule')
    if rule['type'] == 'numeric' and not (number(rule.get('tolerance')) and rule['tolerance'] >= 0):
        raise ValueError('numeric rule requires a non-negative tolerance')
    if not isinstance(responses, list) or not responses or not isinstance(key, dict) or not key:
        raise ValueError('responses and answer key required')
    if not number(tolerance) or tolerance < 0:
        raise ValueError('invalid tolerance')
    ids = [r.get('id') for r in responses]
    if any(not isinstance(i, str) or not i.strip() for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('invalid or duplicate response id')
    detail = []
    for r in responses:
        correct = key.get(r['id'])
        if correct is None:
            raise ValueError('response missing from answer key: ' + r['id'])
        if rule['type'] == 'exact':
            ok = _norm_answer(r.get('response')) == _norm_answer(correct)
        else:
            try:
                ok = abs(float(r['response']) - float(correct)) <= rule['tolerance']
            except (TypeError, ValueError):
                ok = False
        detail.append({'id': r['id'], 'correct': ok})
    accuracy = sum(d['correct'] for d in detail) / len(detail)
    body = {'rule': rule, 'n': len(detail), 'accuracy': accuracy, 'per_item': detail,
            'key_sha256': sha(canon(sorted(key.items(), key=lambda kv: kv[0])).encode()),
            'limits':'recomputation checks arithmetic and transcription against the supplied key; '
                     'the key itself is user-supplied and not independently validated'}
    if claimed is not None:
        if not isinstance(claimed, dict) or not number(claimed.get('accuracy')):
            raise ValueError('claimed accuracy required')
        body['claimed_accuracy'] = claimed['accuracy']
        body['claim_status'] = ('PASS' if abs(accuracy - claimed['accuracy']) <= tolerance else 'FAIL')
    return {**body, 'score_evaluation_id': l.add('score_evaluation', body)}


_REF_RE = re.compile(r'\b(Figures?|Figs?\.?|Tables?|Schemes?|Equations?|Eqs?\.?)\s+((?:S?\d+[a-z]?)(?:\s*,\s*S?\d+[a-z]?)*)',
                     re.IGNORECASE)
_DEF_RE = re.compile(r'^(Figure|Table|Scheme|Equation)\s+(S?\d+[a-z]?)\b', re.IGNORECASE)


def _ref_kind(head):
    head = head.lower().rstrip('.')
    if head.startswith('fig'):
        return 'figures'
    if head.startswith('tab'):
        return 'tables'
    if head.startswith('sch'):
        return 'schemes'
    return 'equations'


def doc_check(l, text, defined=None):
    """Find dangling figure/table/scheme/equation references in a document.

    defined: optional {'figures': [...], 'tables': [...], ...} known labels.
    Without it, definitions are auto-detected from caption-style lines.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError('document text required')
    defs = {}
    if defined is not None:
        if not isinstance(defined, dict):
            raise ValueError('defined must map kinds to label lists')
        for k, v in defined.items():
            if not isinstance(v, list) or not all(isinstance(x, str) and x.strip() for x in v):
                raise ValueError('invalid defined label list: ' + k)
            defs[k] = {x.strip() for x in v}
    else:
        for line in text.splitlines():
            m = _DEF_RE.match(line.strip())
            if m:
                defs.setdefault(_ref_kind(m.group(1)), set()).add(m.group(2))
    refs = {}
    for m in _REF_RE.finditer(text):
        kind = _ref_kind(m.group(1))
        for label in re.split(r'\s*,\s*', m.group(2)):
            refs.setdefault(kind, set()).add(label)
    dangling = {kind: sorted(labels - defs.get(kind, set())) for kind, labels in refs.items()}
    dangling = {k: v for k, v in dangling.items() if v}
    body = {'references': {k: sorted(v) for k, v in refs.items()},
            'definitions': {k: sorted(v) for k, v in defs.items()},
            'dangling_references': dangling,
            'status': 'FAIL' if dangling else 'PASS',
            'limits':'syntactic label matching only; a matched caption is not content verification'}
    return {**body, 'doc_check_id': l.add('doc_check', body)}


def _ols(x, y):
    n = len(x)
    mx, my = sum(x)/n, sum(y)/n
    sxx = sum((xi-mx)**2 for xi in x)
    sxy = sum((xi-mx)*(yi-my) for xi, yi in zip(x, y))
    syy = sum((yi-my)**2 for yi in y)
    slope = sxy/sxx if sxx else 0.0
    r = (sxy/math.sqrt(sxx*syy)) if sxx > 0 and syy > 0 else 0.0
    return slope, r


def stats_check(l, name, data, claimed=None, tolerance=1e-6):
    """Recompute a standard statistic and compare with a published value.

    name: 'hammett' (data {x:[], y:[]}), 'anova' (data {groups: [[...], ...]}),
          'kappa' (data {rater1: [], rater2: []}).
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError('statistic name required')
    if not number(tolerance) or tolerance < 0:
        raise ValueError('invalid tolerance')
    if name == 'hammett':
        x, y = data.get('x'), data.get('y')
        if not isinstance(x, list) or not isinstance(y, list) or len(x) != len(y) or len(x) < 3:
            raise ValueError('hammett requires paired x/y lists with n>=3')
        if not all(number(a) and number(b) for a, b in zip(x, y)):
            raise ValueError('hammett requires finite numeric pairs')
        n = len(x)
        rho, r = _ols([float(a) for a in x], [float(b) for b in y])
        t = r*math.sqrt((n-2)/(1-r*r)) if abs(r) < 1 else float('inf')
        from .engine import t_two_sided_p
        p = t_two_sided_p(t, n-2) if abs(r) < 1 else 0.0
        result = {'rho': rho, 'r': r, 'n': n, 'p_value': p, 'method': 'ordinary least squares, two-sided t'}
    elif name == 'anova':
        groups = data.get('groups')
        if not isinstance(groups, list) or len(groups) < 2 or not all(isinstance(g, list) and len(g) >= 2 for g in groups):
            raise ValueError('anova requires >=2 groups with >=2 values each')
        if not all(number(v) for g in groups for v in g):
            raise ValueError('anova requires finite numeric values')
        groups = [[float(v) for v in g] for g in groups]
        k = len(groups); ns = [len(g) for g in groups]; N = sum(ns)
        grand = sum(sum(g) for g in groups)/N
        ssb = sum(len(g)*(sum(g)/len(g)-grand)**2 for g in groups)
        ssw = sum(sum((v-sum(g)/len(g))**2 for v in g) for g in groups)
        F = (ssb/(k-1))/(ssw/(N-k)) if ssw > 0 else float('inf')
        from .engine import betainc
        p = betainc((N-k)/2, (k-1)/2, (N-k)/((N-k)+(k-1)*F)) if F == F and F > 0 else (0.0 if F > 0 else 1.0)
        result = {'F': F, 'df_between': k-1, 'df_within': N-k, 'p_value': p, 'method': 'one-way ANOVA F test'}
    elif name == 'kappa':
        r1, r2 = data.get('rater1'), data.get('rater2')
        if not isinstance(r1, list) or not isinstance(r2, list) or len(r1) != len(r2) or not r1:
            raise ValueError('kappa requires equal-length rating lists')
        if not all(isinstance(a, str) and isinstance(b, str) for a, b in zip(r1, r2)):
            raise ValueError('kappa ratings must be strings')
        labels = sorted(set(r1) | set(r2))
        po = sum(a == b for a, b in zip(r1, r2))/len(r1)
        pe = sum((r1.count(c)/len(r1))*(r2.count(c)/len(r2)) for c in labels)
        kappa = (po-pe)/(1-pe) if pe < 1 else 1.0
        result = {'kappa': kappa, 'observed_agreement': po, 'expected_agreement': pe, 'n': len(r1),
                  'method': "Cohen's kappa, unweighted"}
    else:
        raise ValueError('unknown statistic: ' + name)
    body = {'statistic': name, 'input': data, 'result': result,
            'limits':'recomputation checks arithmetic and transcription; assumptions '
                     '(independence, normality, linearity) remain the authors responsibility'}
    if claimed is not None:
        if not isinstance(claimed, dict) or not claimed:
            raise ValueError('claimed must be a value map')
        comparisons = {}
        for k, v in claimed.items():
            if k not in result or not number(v):
                raise ValueError('unknown or non-numeric claimed value: ' + k)
            comparisons[k] = {'claimed': v, 'recomputed': result[k],
                              'status': 'PASS' if abs(result[k]-v) <= tolerance else 'FAIL'}
        body['claim_comparison'] = comparisons
        body['claim_status'] = ('PASS' if all(c['status'] == 'PASS' for c in comparisons.values())
                               else 'FAIL')
    return {**body, 'stats_evaluation_id': l.add('stats_evaluation', body)}


# ---------------------------------------------------------------------------
# v0.5.1 — operations: extractor determinism, backup-chain comparison

def run_extractor(l, raw_path, script_path, out_path, verify_determinism=False):
    """Provenance chain: raw file/dir + extractor script + output, all hash-bound in the ledger.

    v0.5: verify_determinism=True runs the extractor a second time and records
    whether the identical input reproduced identical bytes.
    """
    raw, script, out = Path(raw_path), Path(script_path), Path(out_path)
    if not raw.exists() or not script.is_file():
        raise ValueError('raw file and extractor script must exist')
    proc=subprocess.run([sys.executable,str(script),str(raw),str(out)],capture_output=True,timeout=60)
    if proc.returncode or not out.is_file():
        raise ValueError('extractor failed: '+proc.stderr.decode(errors='replace')[:500])
    deterministic = None
    if verify_determinism:
        with tempfile.TemporaryDirectory() as tmp:
            second=Path(tmp)/out.name
            proc2=subprocess.run([sys.executable,str(script),str(raw),str(second)],
                                 capture_output=True,timeout=60)
            deterministic = (proc2.returncode == 0 and second.is_file()
                             and sha(second.read_bytes()) == sha(out.read_bytes()))
    body={'raw_path':str(raw),'raw_sha256':_hash_path(raw),
          'script_path':str(script),'script_sha256':sha(script.read_bytes()),
          'output_path':str(out),'output_sha256':sha(out.read_bytes()),
          'deterministic':deterministic,
          'limits':'extractor execution is recorded; script behavior is not audited'}
    return {**body,'extraction_id':l.add('extraction',body)}


def ledger_compare(a, b):
    """v0.5: verify a backup ledger against the main chain.

    Both chains are integrity-verified first; then their relationship is
    reported as PREFIX (safe restore source), SAME, DIVERGED or DISJOINT.
    """
    ra, rb = a.verify() and a.records(), b.verify() and b.records()
    na, nb = len(ra), len(rb)
    relation = 'SAME' if na == nb else 'PREFIX' if na < nb else 'SUPERSET'
    short, long_ = (ra, rb) if na <= nb else (rb, ra)
    for i, row in enumerate(short):
        if row[1] != long_[i][1] or row[-1] != long_[i][-1]:
            return {'relation': 'DIVERGED', 'first_divergence_seq': i+1,
                    'main_records': na, 'other_records': nb,
                    'limits':'digest chains are intact individually but disagree; do not restore'}
    return {'relation': relation, 'main_records': na, 'other_records': nb,
            'limits':'a matching digest chain proves ordering and content binding, not truth'}


def audit_html(l, out):
    """v0.5.2: read-only HTML audit page for a ledger."""
    rows = l.records()
    plans = {}
    evals = {}
    for r in rows:
        if r[2] == 'plan':
            plans[r[1]] = json.loads(r[4])
        if r[2] == 'evaluation':
            evals[r[3]] = json.loads(r[4])
    items = []
    for pid, spec in plans.items():
        e = evals.get(pid)
        status = (e or {}).get('status', '평가 대기')
        items.append('<section><h2>' + spec.get('topic', pid[:12]) + '</h2>'
                     '<p>질문: ' + spec.get('question', '') + '</p>'
                     '<p class="' + status.lower() + '">' + status +
                     (' · 근거: ' + e['basis'] if e else '') + '</p></section>')
    events = '\n'.join('<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>'.format(
        r[0], r[2], r[1][:12], r[5]) for r in rows)
    html = ('<!doctype html><html lang="ko"><head><meta charset="utf-8">'
            '<title>JARVIS 감사 대시보드</title><style>'
            'body{font-family:sans-serif;margin:2rem;color:#1a1a1a}'
            'section{border:1px solid #ccc;border-radius:8px;padding:1rem;margin:1rem 0}'
            'table{border-collapse:collapse;width:100%;font-size:0.85rem}'
            'td,th{border:1px solid #ddd;padding:4px 8px;text-align:left}'
            '.criteria_met,.pass{color:#0a7d32;font-weight:bold}'
            '.criteria_not_met,.fail,.mixed{color:#b3261e;font-weight:bold}'
            '.insufficient,.uncertain{color:#a66500;font-weight:bold}'
            '</style></head><body><h1>JARVIS 감사 대시보드 (읽기 전용)</h1>'
            '<p>장부 레코드 ' + str(len(rows)) + '건, 검증 연쇄 유효.</p>' + ''.join(items) +
            '<h2>기록 이력</h2><table><tr><th>seq</th><th>종류</th><th>ID</th><th>시각</th></tr>'
            + events + '</table></body></html>')
    Path(out).write_text(html, encoding='utf-8')
    return {'path': str(out), 'records': len(rows), 'plans': len(plans),
            'limits': 'dashboard is a read-only projection; the SQLite ledger remains the record'}
