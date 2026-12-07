#!/usr/bin/env python3
"""Run paper replication and/or exploratory experiments in QuTiP."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from quantum_histories.experiments import execute


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['all','paper','phase','noise'],default='all')
    parser.add_argument('--outdir',type=Path,default=Path('results'))
    parser.add_argument('--shots',type=int,default=10000,
                        help='Binomial measurement samples per phase setting (simulated)')
    parser.add_argument('--seed',type=int,default=2026)
    args=parser.parse_args()
    if args.shots <= 0:
        parser.error('--shots must be positive')
    summary=execute(args.mode,args.outdir,shots=args.shots,seed=args.seed)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
