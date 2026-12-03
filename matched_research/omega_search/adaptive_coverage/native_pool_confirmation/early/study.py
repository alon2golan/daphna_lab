"""Fit the frozen 500/600/700 subpool prefixes with the unchanged native runner."""
import sys

import native_pool as core

core.METHODS=('uncovered_support','maxherding','uherding','bootstrap')
core.BUDGETS=(500,600,700)
core.TASKS=[(seed,c,m) for seed,_ in core.POOLS for c in core.CASES for m in core.METHODS]

if __name__=='__main__':
    if sys.argv[1:] == ['audit']:
        core.audit('main')
        core.audit('u')
    else:
        core.main()
