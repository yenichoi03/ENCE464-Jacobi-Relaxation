#!/bin/bash

outfile="testing_data/results.txt"
echo "" > "$outfile"

./poisson -n 101 -i 50 -t 28 -d
./poisson -n 101 -i 50 -t 28 -d
./poisson -n 101 -i 50 -t 28 -d

for n in 101 201 301 401 501 601 701; do
    echo "Running with -n $n" >> "$outfile"
    ./poisson -n "$n" -i 50 -t 28 -d >> "$outfile"
    echo "----------------------------------------" >> "$outfile"
    echo "Completed run with n=$n"
done