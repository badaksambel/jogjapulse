"""Home transitions for Table 3 (local): the UF rows of home_transitions.csv (J18) and the rows of
home_transitions_nested.csv (J28b, the released input without the default class), relabelled from NV to ND.

Usage: python validation/table3_transitions.py <quality folder>   (writes home_transitions_table3.csv there)
"""
import os
import sys

import pandas as pd

q = sys.argv[1]
t = pd.read_csv(os.path.join(q, "home_transitions.csv"))
n = pd.read_csv(os.path.join(q, "home_transitions_nested.csv"))
assert set(n["variant"]) == {"NV"}, "expected the NV rows of J28b"
out = pd.concat([t[t["variant"] != "ND"], n.assign(variant="ND")])
out.to_csv(os.path.join(q, "home_transitions_table3.csv"), index=False)
print("written", os.path.join(q, "home_transitions_table3.csv"), out.groupby("variant")["devices"].sum().to_dict())
