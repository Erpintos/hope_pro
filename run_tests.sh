#!/bin/bash

cd "$(dirname "$0")"

echo ">>> Ejecutando tests del motor híbrido..."
echo

chmod +x tests_motor.py

python3 tests_motor.py

echo
echo ">>> Tests completados."
