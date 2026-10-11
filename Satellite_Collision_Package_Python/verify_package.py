"""Python counterpart of MATLAB `verify_package.m` with key baseline checks."""

from run_collision_demo import run_collision_demo


def verify_package() -> None:
    output = run_collision_demo({"contactEnd_s": .8, "totalEnd_s": 1.0})
    import pandas as pd
    summary = pd.read_csv(output / "summary.csv").iloc[0]
    assert bool(summary["Captured"])
    assert abs(summary["PeakImpactNormal_N"] - 8.05661839) < 1e-3
    assert summary["MaxCompression_mm"] > 0
    print("PACKAGE_VERIFICATION_PASSED")


if __name__ == "__main__":
    verify_package()
