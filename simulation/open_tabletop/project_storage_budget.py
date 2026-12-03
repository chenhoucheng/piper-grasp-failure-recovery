"""Linux storage admission and runtime checks for a single simulation writer.

Budgets include finalization peaks. This never deletes experimental data.
"""
from pathlib import Path
import json,shutil,subprocess,time

class StorageBudgetExceeded(RuntimeError):pass

def allocated(path):
    p=subprocess.run(['du','-s','-x','-B1',str(path)],capture_output=True,text=True,timeout=120,check=True)
    return int(p.stdout.split()[0])

def admit(used,free,budget,policy):
    if type(budget)is not int or budget<=0:raise StorageBudgetExceeded('UNDECLARED_STORAGE_BUDGET')
    if used+budget>policy['operating_limit_bytes']:raise StorageBudgetExceeded('PROJECT_145GB_OPERATING_LIMIT')
    if free-budget<policy['minimum_partition_free_after_run_bytes']:raise StorageBudgetExceeded('PARTITION_FINALIZATION_RESERVE')
    return dict(current_allocated_bytes=used,batch_peak_additional_bytes=budget,projected_peak_bytes=used+budget,
        hard_limit_bytes=policy['hard_limit_bytes'],operating_limit_bytes=policy['operating_limit_bytes'])

class ProjectStorageBudget:
    def __init__(self,root,output,batch_budget_bytes=10_000_000_000):
        self.root=Path(root).resolve();self.output=Path(output).resolve();assert self.root in self.output.parents
        self.policy=json.loads((self.root/'maintenance/training_storage_policy_20261124.json').read_text(encoding='utf8'))
        self.initial=admit(allocated(self.root),shutil.disk_usage(self.root).free,batch_budget_bytes,self.policy)
        self.records=[];self.last_check=-float('inf');self.finalizing=False
        self.live_output_limit_bytes=1_050_000_000;self.finalization_reserve_bytes=1_350_000_000
        self.poll(force=True)
    def poll(self,*,force=False,next_write_bytes=0):
        now=time.monotonic()
        if not force and now-self.last_check<5:return
        used=allocated(self.root);out=allocated(self.output);free=shutil.disk_usage(self.root).free
        row=dict(project_allocated_bytes=used,trial_allocated_bytes=out,partition_free_bytes=free,
            next_write_bytes=next_write_bytes,finalizing=self.finalizing,status='ADMITTED')
        self.records.append(row);self.last_check=now
        self.cached_used=used;self.cached_output=out;self.cached_free=free
        try:
            extra=next_write_bytes+(0 if self.finalizing else self.finalization_reserve_bytes)
            if used+extra>self.policy['operating_limit_bytes']:raise StorageBudgetExceeded('PROJECT_RUNTIME_BUDGET')
            if not self.finalizing and out+next_write_bytes>self.live_output_limit_bytes:raise StorageBudgetExceeded('TRIAL_LIVE_RECORDING_BUDGET')
            if free-extra<self.policy['minimum_partition_free_after_run_bytes']:raise StorageBudgetExceeded('PARTITION_RUNTIME_RESERVE')
        except StorageBudgetExceeded as exc:row.update(status='REJECTED',reason=str(exc));raise
    def before_write(self,upper_bound):
        # Cached conservative debits avoid recursively walking a large project
        # for every image or native shard. Refresh at most5wall seconds apart.
        self.poll()
        extra=upper_bound+(0 if self.finalizing else self.finalization_reserve_bytes)
        if self.cached_used+extra>self.policy['operating_limit_bytes']:raise StorageBudgetExceeded('PROJECT_WRITE_BUDGET')
        if not self.finalizing and self.cached_output+upper_bound>self.live_output_limit_bytes:raise StorageBudgetExceeded('TRIAL_WRITE_BUDGET')
        if self.cached_free-extra<self.policy['minimum_partition_free_after_run_bytes']:raise StorageBudgetExceeded('PARTITION_WRITE_RESERVE')
        self.cached_used+=upper_bound;self.cached_output+=upper_bound;self.cached_free-=upper_bound
    def begin_finalize(self):
        self.finalizing=True;self.poll(force=True,next_write_bytes=self.finalization_reserve_bytes)
    def receipt(self):
        return dict(initial_admission=self.initial,runtime_checks=self.records,hard_limit_bytes=self.policy['hard_limit_bytes'],
            operating_limit_bytes=self.policy['operating_limit_bytes'],live_trial_limit_bytes=self.live_output_limit_bytes,
            finalization_reserve_bytes=self.finalization_reserve_bytes,no_data_deleted=True,
            scope='single admitted simulation writer;5s wall polling and pre-capture/shard checks;no guarantee against unrelated external writers')
