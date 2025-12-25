#!/bin/bash

curl -L -o flickr-image-dataset.zip \
https://www.kaggle.com/api/v1/datasets/download/hsankesara/flickr-image-dataset

unzip flickr-image-dataset.zip

wget -O GoogleNews-vectors-negative300.bin.gz \
https://github.com/mmihaltz/word2vec-GoogleNews-vectors/raw/refs/heads/master/GoogleNews-vectors-negative300.bin.gz

gunzip GoogleNews-vectors-negative300.bin.gz