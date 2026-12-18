import csv
import hashlib
import io
import json
import math
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist


def _betacf(a, b, x):
    """Continued fraction for the incomplete beta (Numerical Recipes)."""
    MAXIT, EPS, FPMIN = 300, 3e-16, 1e-300
    qab, qap, qam = a+b, a+1, a-1
    c = 1.0
    d = 1-qab*x/qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1/d
    h = d
    for m in range(1, MAXIT+1):
        m2 = 2*m
        aa = m*(b-m)*x/((qam+m2)*(a+m2))
        d = 1+aa*d
        d = FPMIN if abs(d) < FPMIN else d
        c = 1+aa/c
        c = FPMIN if abs(c) < FPMIN else c
        d = 1/d
        h *= d*c
        aa = -(a+m)*(qab+m)*x/((a+m2)*(qap+m2))
        d = 1+aa*d
        d = FPMIN if abs(d) < FPMIN else d
        c = 1+aa/c
        c = FPMIN if abs(c) < FPMIN else c
        d = 1/d
        de = d*c
        h *= de
        if abs(de-1) < EPS:
            break
    return h


def betainc(a, b, x):
    """Regularized incomplete beta I_x(a,b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    ln = (math.lgamma(a+b)-math.lgamma(a)-math.lgamma(b)
          + a*math.log(x) + b*math.log(1-x))
    bt = math.exp(ln)
    if x < (a+1)/(a+b+2):
        return bt*_betacf(a, b, x)/a
    return 1-bt*_betacf(b, a, 1-x)/b


def t_two_sided_p(t, df):
    """P(|T| >= |t|) for Student t."""
    if df <= 0:
        raise ValueError('invalid degrees of freedom')
    x = df/(df+t*t)
    return betainc(df/2, 0.5, x)


def t_critical(level, df):
    """Exact two-sided Student t critical value."""
    if not 0.5 < level < 1 or df < 1:
        raise ValueError('invalid t critical arguments')
    target = (1-level)/2
    lo, hi = 0.0, 1e3
    for _ in range(200):
        mid = (lo+hi)/2
        if t_two_sided_p(mid, df)/2 > target:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def canon(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def sha(x):
    return hashlib.sha256(x).hexdigest()


class Ledger:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, id TEXT UNIQUE,
        kind TEXT, parent TEXT, payload TEXT, stamp TEXT, previous TEXT, digest TEXT);
        CREATE TRIGGER IF NOT EXISTS no_update BEFORE UPDATE ON events
        BEGIN SELECT RAISE(ABORT,'append only'); END;
        CREATE TRIGGER IF NOT EXISTS no_delete BEFORE DELETE ON events
        BEGIN SELECT RAISE(ABORT,'append only'); END;
        """)

    def records(self):
        return self.db.execute('SELECT * FROM events ORDER BY seq').fetchall()

    def verify(self, head=None):
        prev = '0'*64
        for i, row in enumerate(self.records(), 1):
            if row[0] != i or row[-2] != prev or sha(canon(row[:-1]).encode()) != row[-1]:
                raise ValueError('ledger integrity failure')
            prev = row[-1]
        if head is not None and head != prev:
            raise ValueError('checkpoint mismatch')
        return prev

    def get(self, rid, kind=None):
        self.verify()
        for row in self.records():
            if row[1] == rid and (kind is None or row[2] == kind):
                return {'seq':row[0], 'id':rid, 'kind':row[2], 'parent':row[3], 'body':json.loads(row[4])}
        raise ValueError('record missing or wrong type')

    def children(self, rid, kind):
        self.verify()
        return [self.get(r[1]) for r in self.records() if r[3] == rid and r[2] == kind]

    def add(self, kind, body, parent=None):
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            prev = self.verify()
            if parent is not None:
                self.get(parent)
            rid = uuid.uuid4().hex
            row = [len(self.records())+1, rid, kind, parent, canon(body),
                   datetime.now(timezone.utc).isoformat(), prev]
            self.db.execute('INSERT INTO events VALUES(?,?,?,?,?,?,?,?)', (*row, sha(canon(row).encode())))
        return rid


def number(x):
    return type(x) in (int,float) and math.isfinite(x)


def text_conditions(spec):
    """v0.5: conditions compared as text (e.g. '>99') rather than numbers."""
    out = set()
    for c in spec['checks']:
        if 'text' in c:
            for k in ('a','b'):
                if k in c:
                    out.add(c[k])
    return out


def check_groups(spec):
    """v0.5: per-check group filter (family separation) and missing-group policy."""
    out = {}
    for c in spec['checks']:
        g = c.get('groups')
        if g is not None:
            if (not isinstance(g, list) or not g or
                    not all(isinstance(x, str) and x.strip() for x in g) or len(set(g)) != len(g)):
                raise ValueError('invalid check groups: ' + c.get('id',''))
        if 'allow_missing' in c and type(c['allow_missing']) is not bool:
            raise ValueError('allow_missing must be boolean: ' + c.get('id',''))
        out[c['id']] = {'groups': g, 'allow_missing': c.get('allow_missing', False)}
    return out


def condition_units(spec):
    """v0.3: each check may declare its own unit; spec unit is the default."""
    units = {}
    for c in spec['checks']:
        u = c.get('unit', spec['unit'])
        if not isinstance(u, str) or not u.strip():
            raise ValueError('invalid check unit')
        for k in ('a','b'):
            if k in c:
                if c[k] in units and units[c[k]] != u:
                    raise ValueError('condition unit conflict: ' + c[k])
                units[c[k]] = u
    return units


def register(l, spec):
    for key in ('topic','question','choice','reason','metric','unit'):
        if not isinstance(spec.get(key), str) or not spec[key].strip():
            raise ValueError('required plan field: '+key)
    if spec.get('mode') not in ('prospective','exploratory'):
        raise ValueError('declare plan mode')
    if type(spec.get('min_groups')) is not int or spec['min_groups'] < 1:
        raise ValueError('invalid minimum groups')
    stats = spec.get('statistics')
    if stats is not None:
        if not isinstance(stats, dict):
            raise ValueError('statistics must be an object')
        level = stats.get('level')
        if not number(level) or not 0.5 < level < 1:
            raise ValueError('invalid statistics level')
        if stats.get('uncertainty_kind') not in ('bound','sd'):
            raise ValueError('declare statistics uncertainty kind')
    ids = set()
    if not spec.get('checks'):
        raise ValueError('empty checks')
    for c in spec['checks']:
        if not c.get('id') or c['id'] in ids or not c.get('a') or c.get('b') == c['a']:
            raise ValueError('invalid check identity')
        ids.add(c['id'])
        if 'text' in c:
            # v0.5 text-match check: non-numeric cells (e.g. '>99') compared as strings.
            if not isinstance(c['text'], str) or not c['text'].strip():
                raise ValueError('invalid text expectation')
        elif not all(number(c.get(k)) for k in ('low','high')) or c['low'] > c['high']:
            raise ValueError('invalid bounds')
    check_groups(spec)
    condition_units(spec)
    return l.add('plan', spec)


def parse(raw, spec):
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
    required = {'condition','group','value','uncertainty','unit','kind'}
    if not required <= set(reader.fieldnames or []):
        raise ValueError('missing CSV columns')
    optional = {'sd','n'} & set(reader.fieldnames or [])
    if 'sd' in optional and 'n' not in optional:
        raise ValueError('sd column requires n column')
    allowed = condition_units(spec)
    texts = text_conditions(spec)
    rows, seen = [], set()
    for line, r in enumerate(reader, 2):
        key = (r['group'],r['condition'])
        if not r['group'] or r['condition'] not in allowed or r['unit'] != allowed[r['condition']] or key in seen:
            raise ValueError('group/condition/unit/duplicate error')
        if r['kind'] not in ('observed','model','synthetic'):
            raise ValueError('invalid evidence kind')
        u = float(r['uncertainty'])
        if not number(u) or u < 0:
            raise ValueError('nonfinite value or invalid uncertainty')
        if r['condition'] in texts:
            # v0.5: text-checked conditions keep the raw cell string (e.g. '>99').
            if not r['value'].strip() or u != 0:
                raise ValueError('text condition requires a non-empty cell and zero uncertainty')
            row = {**r,'value_text':r['value'].strip(),'uncertainty':u,'line':line}
        else:
            v = float(r['value'])
            if not number(v):
                raise ValueError('nonfinite value or invalid uncertainty')
            row = {**r,'value':v,'uncertainty':u,'line':line}
        if optional:
            sd, n = float(r['sd']), float(r['n'])
            if not number(sd) or sd < 0 or not n.is_integer() or int(n) < 1:
                raise ValueError('invalid sd or n')
            row = {**row,'sd':sd,'n':int(n)}
        rows.append(row)
        seen.add(key)
    if not rows:
        raise ValueError('empty evidence')
    return rows


def ingest(l, pid, path, source, extraction=None):
    spec = l.get(pid,'plan')['body']
    if not source.strip():
        raise ValueError('source required')
    if extraction is not None:
        l.get(extraction,'extraction')
    raw = Path(path).read_bytes()
    rows = parse(raw,spec)
    return l.add('evidence',{'raw':raw.decode('utf-8'),'sha256':sha(raw),'rows':rows,'source':source,
                            'extraction_id':extraction},pid)


def welch_interval(a, b, level):
    """Exact-t CI for a-b from (mean, sd, n) pairs using Welch-Satterthwaite df."""
    if a['n'] < 2 or b['n'] < 2:
        raise ValueError('statistics mode requires at least 2 replicates per condition')
    se2_a, se2_b = a['sd']**2/a['n'], b['sd']**2/b['n']
    se = math.sqrt(se2_a + se2_b)
    df = se**4/(se2_a**2/(a['n']-1) + se2_b**2/(b['n']-1)) if se > 0 else a['n']+b['n']-2
    tcrit = t_critical(level, df)
    diff = a['value'] - b['value']
    return diff, diff - tcrit*se, diff + tcrit*se, df


def heterogeneity(results):
    """Simple I-squared across group differences using per-group standard errors."""
    diffs = [r['difference'] for r in results if r.get('standard_error')]
    if len(diffs) < 2:
        return None
    ses = [r['standard_error'] for r in results if r.get('standard_error')]
    mean = sum(d*w for d,w in zip(diffs,[1/s for s in ses])) / sum(1/s for s in ses)
    q = sum((d-mean)**2/s**2 for d,s in zip(diffs,ses))
    dof = len(diffs)-1
    return {'q': q, 'df': dof, 'i_squared_percent': max(0.0, (q-dof)/q*100) if q > 0 else 0.0,
            'method': 'fixed-effect Q statistic, normal approximation'}


def conclude(l,pid):
    spec = l.get(pid,'plan')['body']
    evs = l.children(pid,'evidence')
    cells, issues = {}, []
    for ev in evs:
        b = ev['body']; raw = b['raw'].encode()
        if sha(raw) != b['sha256'] or parse(raw,spec) != b['rows']:
            raise ValueError('raw hash or extraction mismatch')
        for r in b['rows']:
            key = (r['group'],r['condition'])
            if key in cells:
                issues.append('duplicate evidence cell')
            cells[key] = {**r,'evidence':ev['id']}
    groups = sorted({g for g,_ in cells})
    stats = spec.get('statistics')
    policies = check_groups(spec)
    checks = []
    for c in spec['checks']:
        policy = policies[c['id']]
        eval_groups = policy['groups'] if policy['groups'] is not None else groups
        results, missing = [], []
        for g in eval_groups:
            a = cells.get((g,c['a']))
            b = cells.get((g,c['b'])) if 'b' in c else None
            if a is None or ('b' in c and b is None):
                if policy['allow_missing']:
                    # v0.5: family separation — groups without this family's
                    # conditions are excluded instead of forcing INSUFFICIENT.
                    continue
                missing.append(g); continue
            if 'text' in c:
                # v0.5: text-match check (e.g. '>99' cells) — exact string equality.
                got = [r['value_text'] for r in (a,b) if r]
                match = all(x == c['text'] for x in got)
                results.append({'group':g,'status':'PASS' if match else 'FAIL','expected':c['text'],
                                'observed':got,
                                'refs':[{'id':r['evidence'],'line':r['line']} for r in (a,b) if r]})
                continue
            if stats and stats.get('uncertainty_kind') == 'sd':
                if not all(x in a and x in (b or a) for x in ('sd','n')):
                    raise ValueError('statistics mode requires sd and n columns')
                pair_a = {'value':a['value'],'sd':a['sd'],'n':a['n']}
                pair_b = {'value':b['value'],'sd':b['sd'],'n':b['n']} if b else {'value':0.0,'sd':0.0,'n':a['n']}
                v, lo, hi, df_w = welch_interval(pair_a, pair_b, stats['level'])
                se = math.sqrt(pair_a['sd']**2/pair_a['n'] + pair_b['sd']**2/pair_b['n'])
                results.append({'group':g,'difference':v,'interval':[lo,hi],'status':None,
                                'standard_error':se,'method':'welch-exact-t','df':df_w,
                                'refs':[{'id':r['evidence'],'line':r['line']} for r in (a,b) if r]})
            else:
                v = a['value']-(b['value'] if b else 0)
                u = a['uncertainty']+(b['uncertainty'] if b else 0)
                lo,hi = v-u,v+u
                if not all(number(x) for x in (v,lo,hi)):
                    raise ValueError('numeric overflow')
                results.append({'group':g,'interval':[lo,hi],'status':None,
                                'refs':[{'id':r['evidence'],'line':r['line']} for r in (a,b) if r]})
            out = results[-1]
            out['status'] = ('PASS' if lo>=c['low'] and hi<=c['high'] else
                             'FAIL' if hi<c['low'] or lo>c['high'] else 'UNCERTAIN')
        states = {r['status'] for r in results}
        status = ('INSUFFICIENT' if missing or len(results)<spec['min_groups'] else
                  'UNCERTAIN' if 'UNCERTAIN' in states else
                  next(iter(states)) if len(states)==1 else 'MIXED')
        entry = {'id':c['id'],'unit':c.get('unit',spec['unit']),'status':status,'results':results,'missing':missing}
        het = heterogeneity(results)
        if het is not None:
            entry['heterogeneity'] = het
        checks.append(entry)
    states = {c['status'] for c in checks}
    status = ('INSUFFICIENT' if issues or 'INSUFFICIENT' in states else
              'UNCERTAIN' if 'UNCERTAIN' in states else
              'CRITERIA_MET' if states=={'PASS'} else 'CRITERIA_NOT_MET' if states=={'FAIL'} else 'MIXED')
    kinds = {r['kind'] for r in cells.values()}
    basis = ('NO_EVIDENCE' if not kinds else 'SYNTHETIC' if 'synthetic' in kinds else
             'MODEL_ONLY' if kinds=={'model'} else 'MIXED_BASIS' if 'model' in kinds else 'REPORTED_OBSERVATION')
    report = {'plan_id':pid,'question':spec['question'],'status':status,'basis':basis,'mode':spec['mode'],
              'checks':checks,'issues':issues,'conclusion':'등록된 조건과 제출 자료에 한정한 판정: '+status,
              'limits':['출처 진위/표본 독립성 미인증','실제 사전성은 외부 증명 필요',
                        '입력 불확실성 구간은 통계적 신뢰구간으로 자동 해석하지 않음',
                        '기준 충족은 인과관계 또는 보편적 진실의 입증이 아님',
                        '통계 옵션의 신뢰구간은 Welch 정확 t 분포 기반이나 표본 독립성·정규성 가정은 사용자 책임']}
    return {**report,'evaluation_id':l.add('evaluation',report,pid)}


def graph(nodes,evidence_ids):
    by = {n['id']:n for n in nodes}
    if len(by)!=len(nodes):
        raise ValueError('duplicate node id')
    bad, visiting, done = {},set(),set()
    def visit(k):
        if k in visiting:
            bad[k]='cycle'; return
        if k in done:
            return
        visiting.add(k); n=by[k]
        if not n.get('evidence') and not n.get('depends_on'):
            bad[k]='unsupported'
        if not set(n.get('evidence',[]))<=set(evidence_ids):
            bad[k]='unknown_evidence'
        for dep in n.get('depends_on',[]):
            if dep not in by:
                bad[k]='missing_dependency'
            else:
                visit(dep)
        visiting.remove(k); done.add(k)
    for k in by:
        visit(k)
    changed=True
    while changed:
        changed=False
        for k,n in by.items():
            if k not in bad and set(n.get('depends_on',[])) & bad.keys():
                bad[k]='invalid_dependency'; changed=True
    return {'valid':not bad,'removed':bad,'scope':'references and DAG structure only, not semantic proof'}


def variations(fn,original,tests):
    base=fn(original); results=[]
    for t in tests:
        if t['expect'] not in ('invariant','change'):
            raise ValueError('invalid expectation')
        out=fn(t['input']); equal=(out==base)
        results.append({'name':t['name'],'pass':equal if t['expect']=='invariant' else not equal})
    return {'results':results,'all_pass':all(x['pass'] for x in results) if results else None}


def sample_size(delta, sd, power, alpha):
    """Two-sample normal approximation; per-group n."""
    for name, x in (('delta',delta),('sd',sd),('power',power),('alpha',alpha)):
        if not number(x):
            raise ValueError('invalid '+name)
    if delta <= 0 or sd <= 0 or not 0.5 < power < 1 or not 0 < alpha < 1:
        raise ValueError('invalid sample size parameters')
    z_a = NormalDist().inv_cdf(1-alpha/2)
    z_b = NormalDist().inv_cdf(power)
    return {'n_per_group': math.ceil(2*((z_a+z_b)*sd/delta)**2),
            'delta':delta,'sd':sd,'power':power,'alpha':alpha,
            'method':'two-sample normal approximation; use exact tests for final design'}


def checkpoint(l, out):
    head = l.verify()
    data = {'head':head,'records':len(l.records()),'generated_at':datetime.now(timezone.utc).isoformat(),
            'limits':'head commits the ledger state; store this file outside the ledger (second private repo or issue).'}
    Path(out).write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    return data


def history(l, pid):
    l.get(pid)
    return [{'seq':r[0],'id':r[1],'kind':r[2],'stamp':r[5]}
            for r in l.records() if r[1]==pid or r[3]==pid]


def render_report(l, pid, out, pdf=False):
    """v0.5: pdf=True renders the report to PDF (requires weasyprint)."""
    spec = l.get(pid,'plan')['body']
    evs = l.children(pid,'evidence')
    evals = l.children(pid,'evaluation')
    lines = ['# 검증 리포트','',
             '- 주제: '+spec['topic'],'- 질문: '+spec['question'],'- 등록 시점 이유: '+spec['reason'],
             '- 모드: '+spec['mode'],'- 증거 파일 수: '+str(len(evs)),'']
    if not evals:
        lines.append('평가 기록이 없습니다. conclude를 먼저 실행하세요.')
    else:
        e = evals[-1]['body']
        lines += ['## 최종 판정','',
                  '- 상태: '+e['status'],'- 근거 유형: '+e['basis'],'- 결론: '+e['conclusion'],'',
                  '## 체크별 결과','']
        for c in e['checks']:
            lines.append('- '+c['id']+' ('+c.get('unit','')+'): '+c['status'])
            for r in c['results']:
                detail = str(r['interval']) if 'interval' in r else ' → '.join(r.get('observed',[]))
                lines.append('  - 그룹 '+str(r['group'])+': '+detail+' → '+r['status'])
            if 'heterogeneity' in c:
                h = c['heterogeneity']
                lines.append('  - 이질성 I²: '+str(round(h['i_squared_percent'],1))+'%')
        lines += ['','## 한계','']
        lines += ['- '+x for x in e['limits']]
    lines += ['','## 기록 이력','']
    lines += ['- '+str(h['stamp'])+' '+h['kind']+' '+h['id'][:12] for h in history(l,pid)]
    text='\n'.join(lines)+'\n'
    if pdf:
        try:
            import html as _html
            import weasyprint
        except ImportError:
            raise ValueError('pdf output requires the optional weasyprint dependency (pip install weasyprint)')
        body='<html><head><meta charset="utf-8"><style>'
        body+='@page{size:A4;margin:2cm}@bottom-right{content:counter(page)}'
        body+='body{font-family:"Noto Sans CJK KR",sans-serif;font-size:11pt;line-height:1.6}'
        body+='h1{font-size:18pt}h2{font-size:14pt;margin-top:1.2em}'
        body+='</style></head><body>'
        for line in text.splitlines():
            if line.startswith('# '):
                body+='<h1>'+line[2:]+'</h1>'
            elif line.startswith('## '):
                body+='<h2>'+line[3:]+'</h2>'
            elif line.strip():
                body+='<p>'+_html.escape(line)+'</p>'
        body+='</body></html>'
        weasyprint.HTML(string=body).write_pdf(str(out))
    else:
        Path(out).write_text(text,encoding='utf-8')
    return {'path':str(out),'evaluations':len(evs),'format':'pdf' if pdf else 'md'}
