#!/bin/bash

# Iterate all the cases in the folder and plot comparison figures
for src in *.cu 
do
    name=${src%.cu}
    echo "$name"
    KERNEL=$name make output
done
make plot