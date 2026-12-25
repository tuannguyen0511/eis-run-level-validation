"""Write threshold_table.csv: reference values for 2-20 runs and 3-12 levels."""
import csv
from within_run import conservative_value, planning_value

with open("threshold_table.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["levels", "runs", "planning_value", "conservative_10000_features", "conservative_100000_features", "conservative_1312500_features_2_scales"])
    for L in range(3, 13):
        for R in range(2, 21):
            w.writerow([L, R] + [f"{v:.4f}" for v in (planning_value(R, L), conservative_value(R, L, 10_000, 1), conservative_value(R, L, 100_000, 1), conservative_value(R, L))])
