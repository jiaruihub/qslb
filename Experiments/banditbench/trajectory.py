"""Evaluation-only grid recording; no extra observations reach the policy."""
from bisect import bisect_right
from decimal import Decimal,localcontext


class TrajectoryRecorder:
    def __init__(self,T,grid,state=None):
        self.T=int(T)
        self.grid=sorted(set(int(x) for x in grid))
        if self.grid and (self.grid[0]!=0 or self.grid[-1]!=T or any(x<0 or x>T for x in self.grid)):
            raise ValueError('evaluation grid must include 0,T and lie within the budget')
        self.state=state if state is not None else {
            'T_star':self.T,'grid':self.grid,'points':[{'t':0,'regret':'0','phase':'start'}] if self.grid else [],
            'semantics':'R(t;T_star), one fixed-horizon policy; grid is evaluation only'}
        if self.state['T_star']!=self.T or self.state['grid']!=self.grid:
            raise ValueError('trajectory checkpoint grid differs')

    def next_boundary(self,t):
        index=bisect_right(self.grid,int(t))
        return self.grid[index] if index<len(self.grid) else self.T

    def charge(self,start_t,start_regret,n,end_regret,phase,*,fixed_gap=None):
        if not self.grid:return
        end=start_t+n
        left=bisect_right(self.grid,start_t);right=bisect_right(self.grid,end)
        for t in self.grid[left:right]:
            if t==end:
                value=str(end_regret)
            elif fixed_gap is None:
                raise ValueError('random exploration crossed an unrecorded evaluation boundary')
            else:
                with localcontext() as ctx:
                    ctx.prec=80
                    value=str(Decimal(start_regret)+Decimal(fixed_gap)*(t-start_t))
            self.state['points'].append({'t':t,'regret':value,'phase':phase})
