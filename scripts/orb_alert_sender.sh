#!/usr/bin/env bash
set -euo pipefail

cd /home/dlun/.hermes/scripts
exec /usr/bin/python3 /home/dlun/.hermes/scripts/orb_alert_sender.py
