"""Frozen confirmation grid. Evaluate all policies; no selection on test."""
from functools import lru_cache
import study
study.prepare=lru_cache(maxsize=1)(study.prepare)
for seed in (17,29,43):
    for policy in ('clean','all','absolute','relative','matched'):
        study.run(policy,seed,True)
