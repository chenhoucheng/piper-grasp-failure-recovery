"""Recovery budgets use controller-clock metadata, never joint source stamps."""
from dataclasses import dataclass,field

class RecoveryClockError(ValueError):pass

@dataclass
class ControllerBudget:
    hold_start_ns:int
    budget_ns:int=5_000_000_000
    last_now_ns:int|None=field(default=None,init=False)
    def __post_init__(self):
        if type(self.hold_start_ns)is not int or self.hold_start_ns<0 or type(self.budget_ns)is not int or self.budget_ns<=0:raise RecoveryClockError('INVALID_CONTROLLER_BUDGET')
    @property
    def deadline_ns(self):return self.hold_start_ns+self.budget_ns
    def remaining_ns(self,now_ns):
        if type(now_ns)is not int or now_ns<self.hold_start_ns or(self.last_now_ns is not None and now_ns<self.last_now_ns):raise RecoveryClockError('CONTROLLER_CLOCK_ROLLBACK')
        self.last_now_ns=now_ns;return max(0,self.deadline_ns-now_ns)
