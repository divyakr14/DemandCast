"""Automated retraining trigger.  Schedule daily:  0 3 * * *  python -m demandcast.retrain"""
import argparse
import json

from . import monitoring, train_gbm


def main(force: bool = False):
    state = monitoring.check_retrain()
    print(json.dumps(state, indent=2))
    if force or state["retrain"]:
        print("Retraining ...")
        train_gbm.main()
        from . import forecast
        forecast._cache.clear()
    else:
        print("Model healthy - no retraining needed.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    main(ap.parse_args().force)
