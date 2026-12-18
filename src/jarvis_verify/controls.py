from .engine import number


def gated_run(l,inputs,generator,pre,post,adjust=None,max_rounds=3):
    if type(max_rounds) is not int or max_rounds<1 or max_rounds>20:
        raise ValueError('invalid retry bound')
    for i in range(max_rounds):
        if not pre(inputs):
            rid=l.add('gate',{'stage':'pre','inputs':inputs,'status':'SILENCE','round':i})
            return {'status':'PRE_REJECTED','record_id':rid}
        output=generator(inputs)
        raw=l.add('generation',{'inputs':inputs,'output':output,'round':i})
        passed=bool(post(inputs,output))
        l.add('gate',{'stage':'post','passed':passed},raw)
        if passed:
            return {'status':'PASSED','output':output,'record_id':raw}
        if adjust is None:
            break
        inputs=adjust(inputs,output)
    return {'status':'POST_FAILED','record_id':raw}


def backtrace_hold(l,trace,variable,bounds,scope,release_condition):
    lo,hi=bounds
    if not number(lo) or not number(hi) or lo>hi or not scope or not release_condition:
        raise ValueError('invalid bounds or rule scope')
    for i,point in enumerate(trace):
        value=point['state'][variable]
        if not number(value):
            raise ValueError('nonfinite state')
        if not lo<=value<=hi:
            branch=max(0,i-1)
            rid=l.add('path_hold',{'scope':scope,'conditions':trace[branch]['conditions'],
                'exit_index':i,'candidate_branch':branch,'status':'HOLD','trace':trace,
                'release_condition':release_condition,'limits':'preceding state is not a proven causal origin'})
            return {'hold_id':rid,'exit_index':i,'candidate_branch':branch}
    return None


def release_hold(l,rid,justification,evidence):
    l.get(rid,'path_hold')
    if not justification or not evidence:
        raise ValueError('release justification and evidence required')
    for eid in evidence:
        l.get(eid,'evidence')
    return l.add('hold_release',{'justification':justification,'evidence':evidence},rid)


def matching_holds(l,scope,conditions):
    hits=[]
    for row in l.records():
        if row[2]=='path_hold':
            r=l.get(row[1]); b=r['body']
            if b['scope']==scope and not l.children(r['id'],'hold_release') and all(
                conditions.get(k)==v for k,v in b['conditions'].items()):
                hits.append(r['id'])
    return hits
