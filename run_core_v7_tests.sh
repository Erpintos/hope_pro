#!/bin/bash

cd "$(dirname "$0")"

echo ">>> Ejecutando tests del motor V7 (core)..."
echo

chmod +x tests_core_v7.py
python3 tests_core_v7.py

echo
echo ">>> Tests V7 completados."
