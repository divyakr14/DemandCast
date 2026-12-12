#!/usr/bin/env bash
# usage: bash deploy/s3_sync.sh my-bucket   (upload artifacts)   |   add --pull to download
if [ "${2:-}" = "--pull" ]; then aws s3 sync "s3://$1/demandcast/" models/ ; else aws s3 sync models/ "s3://$1/demandcast/"; fi
