import torch
import torch.nn as nn
import numpy as np
import struct

def read_until(open_file):
    while True:
        char = open_file.read(1)
        if char == b' ':
            break
        yield char

def read_word2vec(path):
    with open(path, "rb") as f:
        first_line = f.readline()
        n_words, n_dim = map(int, first_line.split())
        for n_word in range(n_words):
            word = b''.join(read_until(f)).decode('utf-8', errors='ignore')
            vector = struct.unpack('f' * n_dim, f.read(n_dim * 4))
            yield word, vector

def create_embedding_layer(weights_matrix, non_trainable=False):
    num_embeddings, embedding_dim = weights_matrix.shape
    emb_layer = nn.Embedding(num_embeddings, embedding_dim)
    emb_layer.load_state_dict({'weight': torch.from_numpy(weights_matrix)})
    if non_trainable:
        emb_layer.weight.requires_grad = False
    return emb_layer

def load_embeddings(word2vec_path, vocab, randomized=False):
    if randomized:
        idx_to_word = ["<pad>", "<start>", "<end>", "<unk>"]
        word_to_idx = {word: i for i, word in enumerate(idx_to_word)}
        weights = [np.zeros((1, 300)), np.random.rand(1, 300), np.random.rand(1, 300), np.random.rand(1, 300)]
        
        for word in vocab:
            if word not in word_to_idx:
                word_to_idx[word] = len(idx_to_word)
                idx_to_word.append(word)
                weights.append(np.random.rand(1, 300))
        
        weights = np.concatenate(weights, axis=0)
        emb_layer = create_embedding_layer(weights, non_trainable=False)
        return emb_layer, idx_to_word, word_to_idx

    else:
        # Standard init with special tokens
        idx_to_word = ["<pad>", "<start>", "<end>", "<unk>"]
        word_to_idx = {word: i for i, word in enumerate(idx_to_word)}
        # Random init for special tokens
        weights = [np.zeros((1, 300))] + [np.random.rand(1, 300) for _ in range(3)]
        
        # Load Word2Vec
        print("Loading Word2Vec...")
        w2v_vocab = set()
        for word, vector in read_word2vec(word2vec_path):
            if word in vocab:
                if word not in word_to_idx:
                    word_to_idx[word] = len(idx_to_word)
                    idx_to_word.append(word)
                    weights.append(np.array(vector).reshape(1, -1))
                w2v_vocab.add(word)
        
        # Add missing vocab words as random
        for word in vocab:
            if word not in word_to_idx:
                word_to_idx[word] = len(idx_to_word)
                idx_to_word.append(word)
                weights.append(np.random.rand(1, 300))

        weights = np.concatenate(weights, axis=0)
        # Note: weights might need to be float32
        weights = weights.astype(np.float32)
        
        emb_layer = create_embedding_layer(weights, non_trainable=not randomized)
        return emb_layer, idx_to_word, word_to_idx

def tokenize(sentence, word2idx, max_length=20):
    res = [word2idx.get("<start>", 1)] # Assuming <start> is at 1 based on my init above
    sentence = sentence.lower()
    for word in sentence.split():
        if word in word2idx:
            res.append(word2idx[word])
        else:
            res.append(word2idx.get("<unk>", 3)) 
            
    res.append(word2idx.get("<end>", 2))
    
    if len(res) > max_length:
        return res[:max_length]
    return res + [word2idx.get("<pad>", 0)] * (max_length - len(res))

def untokenize(tokens, idx2word):
    res = []
    for x in tokens:
        if x >= len(idx2word): continue
        word = idx2word[x]
        if word == "<start>": continue
        if word == "<end>": break
        if word == "<pad>": continue
        res.append(word)
    return " ".join(res)
