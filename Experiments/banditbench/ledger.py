"""Integer batched query accounting; no loop over logical queries."""
from decimal import Decimal, localcontext
COUNTS=('forward_uncontrolled','inverse_uncontrolled','forward_controlled','inverse_controlled')

def raw_prefix(n,M,R):
    """Prefix of R votes: P, then alternating controlled P^-1/P."""
    if not M or not R: return {k:0 for k in COUNTS}
    n=min(int(n),R*(2*M-1)); full,tail=divmod(n,2*M-1)
    c=dict(zip(COUNTS,(full,0,full*(M-1),full*(M-1))))
    if tail:
        c['forward_uncontrolled']+=1; tail-=1
        c['inverse_controlled']+=(tail+1)//2; c['forward_controlled']+=tail//2
    return c

class Ledger:
    def __init__(self,T,state=None):
        self.state=state or {'T':int(T),'queries_used':0,'regret':'0',
            'counts':{k:0 for k in COUNTS},'classical_rounds':0,
            'actual_estimator_queries':0,'ordinary_queries':0,'completed_qme_calls':0,'max_batch':0,'segments':[]}

    @property
    def remaining(self): return self.state['T']-self.state['queries_used']

    def charge(self,n,phase,gap=None,regret=None,counts=None,classical=False,ordinary=False,request_id=None,action=None):
        n=int(n)
        if not 0<=n<=self.remaining: raise ValueError('ledger budget violation')
        if not n:return
        counts=counts or {k:0 for k in COUNTS}
        if sum(counts.values())!=(0 if classical else n): raise ValueError('mutually exclusive counts do not sum to batch')
        with localcontext() as ctx:
            ctx.prec=80
            dr=Decimal(regret) if regret is not None else Decimal(gap)*n
            if dr<0: raise ValueError('negative regret')
            self.state['regret']=str(Decimal(self.state['regret'])+dr)
        s=self.state; s['queries_used']+=n; s['max_batch']=max(s['max_batch'],n)
        s['classical_rounds']+=n if classical else 0
        s['ordinary_queries']+=n if ordinary else 0
        s['actual_estimator_queries']+=0 if (classical or ordinary) else n
        for k in COUNTS: s['counts'][k]+=int(counts.get(k,0))
        seg={'phase':phase,'request_id':request_id,'queries':n,'regret':str(dr),
             'end_t':s['queries_used'],'cumulative_regret':s['regret'],'action':action}
        if s['segments'] and all(s['segments'][-1][k]==seg[k] for k in ('phase','request_id','action')):
            last=s['segments'][-1]; last['queries']+=n
            with localcontext() as ctx:
                ctx.prec=80; last['regret']=str(Decimal(last['regret'])+dr)
            last.update(end_t=s['queries_used'],cumulative_regret=s['regret'])
        else: s['segments'].append(seg)
        self.validate()

    def validate(self):
        s=self.state
        assert sum(s['counts'].values())+s['classical_rounds']==s['queries_used']<=s['T']
        assert s['actual_estimator_queries']+s['ordinary_queries']==sum(s['counts'].values())
        assert sum(v['queries'] for v in s['segments'])==s['queries_used']

    def bounds(self,Rmax):
        with localcontext() as ctx:
            ctx.prec=80
            low=Decimal(self.state['regret']); return [str(low),str(low+2*Decimal(Rmax)*self.remaining)]
