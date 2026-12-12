"""Scheduled AWS Lambda (EventBridge) that triggers the drift check; ship as a container image."""
import json
import sys

sys.path.insert(0, "/var/task/src")
from demandcast import retrain  # noqa: E402


def handler(event, context):
    retrain.main(force=bool(event.get("force")))
    return {"statusCode": 200, "body": json.dumps({"status": "checked"})}
