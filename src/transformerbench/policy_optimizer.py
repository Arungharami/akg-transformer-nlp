def choose(candidates, min_f1, budget_ms, memory_mb):
    eligible = [k for k,v in candidates.items() if v['macro_f1']>=min_f1 and
                v['p95']<=budget_ms and v['memory_mb']<=memory_mb and
                (not v.get('adaptive') or v['rate']<v['break_even'])]
    return min(eligible,key=lambda k:(candidates[k]['mean'],-candidates[k]['macro_f1']),default=None)
