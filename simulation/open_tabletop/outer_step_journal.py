"""Record an exception raised by the outer q guard after native integration."""

class OuterStepJournalMixin:
    def step(self):
        start=self.steps;error=None
        try:return super().step()
        except BaseException as exc:
            error=type(exc).__name__+': '+str(exc);raise
        finally:
            if self.steps==start+1:
                row=self.control_journal[-1]
                assert row['start_ns']==start*2_000_000 and row['end_ns']==self.steps*2_000_000
                row['inner_full_step_returned_without_error']=row['method_returned_without_error']
                row['method_returned_without_error']=error is None
                if error is not None:row['outer_full_step_error_after_integration']=error
