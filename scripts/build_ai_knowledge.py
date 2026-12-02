"""Build Phase 14 catalogs and the local knowledge index."""

import argparse
import json

from src.intelligent_analytics.catalog import write_catalogs
from src.intelligent_analytics.knowledge import write_index


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense",action="store_true")
    parser.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    parser.add_argument("--evaluate",action="store_true")
    args=parser.parse_args()
    write_catalogs()
    print(json.dumps(write_index(args.dense,args.device,args.evaluate),ensure_ascii=False))


if __name__=="__main__":
    main()
