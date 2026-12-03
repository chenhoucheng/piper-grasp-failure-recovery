"""Register source first; bind measured cost with a new immutable credential."""
from types import MappingProxyType
from simulation.open_tabletop.causal_publication_gate import CompletionGate,CompletionRejected


def ceil_ticks(wall_ns):
    if type(wall_ns)is not int or wall_ns<0:raise ValueError('INVALID_WALL_DURATION')
    return (wall_ns+1_999_999)//2_000_000


class MeasuredCompletionGate(CompletionGate):
    def reserve(self,meta,start_ns):return CompletionGate.begin(self,meta,start_ns,0)
    def begin(self,*args,**kwargs):raise CompletionRejected('RESERVE_THEN_BIND_REQUIRED')
    def bind(self,request,wall_ns):
        ticks=ceil_ticks(wall_ns);fid=request['frame_id']
        if self.pending.get(fid)is not request or request.get('credential')=='BOUND':raise CompletionRejected('REQUEST_ALREADY_BOUND_OR_CLOSED')
        token=MappingProxyType(dict(request,service_end_ns=request['start_ns']+ticks*2_000_000,charged_ticks=ticks,wall_ns=wall_ns,credential='BOUND'))
        self.pending[fid]=token
        if self.latest is request:self.latest=token
        return token
    def complete(self,token,now_ns,latest_meta):
        if token.get('credential')!='BOUND':return False,'UNBOUND_COMPLETION'
        return super().complete(token,now_ns,latest_meta)
    def cancel(self,token):
        fid=token['frame_id']
        if self.pending.get(fid)is token:self.pending.pop(fid);self.closed.add(fid)
