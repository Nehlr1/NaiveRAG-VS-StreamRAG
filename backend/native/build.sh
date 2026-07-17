#!/bin/sh
cd "$(dirname "$0")"
gcc -O2 -shared -fPIC -o similarity.so similarity.c
echo "built similarity.so"
