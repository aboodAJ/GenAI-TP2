import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import os
import time

def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, writer, print_freq=10):
    model.train()
    running_loss = 0.0
    start_time = time.time()
    
    for i, (images, captions) in enumerate(train_loader):
        images = images.to(device)
        captions = captions.to(device) # (batch, max_len)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        # The model expects captions to predict the next token. 
        # Usually for training we pass captions[:, :-1] to predict captions[:, 1:]
        # But my model loop expects full caption to sequence.
        # Let's verify model forward: `for t in range(caption_len):`
        # It produces outputs for t=0 to len-1.
        # So outputs[:, t] should match captions[:, t+1] ?
        # Or if we pass full caption, at t=0 (first word <start>), we predict 2nd word.
        # So if input is <start> A B C, we want output A B C <end>.
        
        outputs, alphas = model(images, captions)
        
        # Targets are the next words. 
        # If I pass "A B C D", and at t=0 I use "A" to predict "B".
        # So targets should be captions[:, 1:]?
        # My model loops `range(caption_len)`. If caption_len is L.
        # At t=0, it embeds captions[:, 0] and outputs prediction.
        # Target for this prediction is captions[:, 1] (presumably).
        # So if I run loop L times, I get L predictions.
        # I need L targets. 
        # If captions has <start> ... <end> <pad>, length L.
        # We probably want to predict <start> -> w1, w1 -> w2 ... w_last -> <end>.
        # And <end> -> <pad>.
        # We can just match outputs to captions[:, 1:] and ignore the last output from model (which predicts after <end>).
        # OR we pass captions[:, :-1] to model, and targets are captions[:, 1:].
        
        # Let's slice: input = captions[:, :-1], targets = captions[:, 1:]
        # Note: Model takes 'captions' and loops over its length.
        input_captions = captions[:, :-1]
        targets = captions[:, 1:]
        
        outputs, alphas = model(images, input_captions) 
        
        # outputs: (batch, seq_len-1, vocab_size)
        # targets: (batch, seq_len-1)
        
        loss = criterion(outputs.view(-1, outputs.size(2)), targets.reshape(-1))
        
        # Add attention regularization if needed (optional)
        # alpha_reg = ((1 - alphas.sum(dim=1))**2).mean() * alpha_c
        
        # Backward
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        if i % print_freq == 0:
            step = epoch * len(train_loader) + i
            writer.add_scalar('Training Loss', loss.item(), step)
            print(f"Epoch [{epoch}], Step [{i}/{len(train_loader)}], Loss: {loss.item():.4f}")
            
    epoch_loss = running_loss / len(train_loader)
    print(f"Epoch {epoch} finished. Avg Loss: {epoch_loss:.4f}")

def validate(model, test_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    with torch.no_grad():
        for images, captions in test_loader:
            images = images.to(device)
            captions = captions.to(device)
            
            input_captions = captions[:, :-1]
            targets = captions[:, 1:]
            
            outputs, alphas = model(images, input_captions)
            loss = criterion(outputs.view(-1, outputs.size(2)), targets.reshape(-1))
            running_loss += loss.item()
            
    return running_loss / len(test_loader)

def generate_caption(model, image, word2idx, idx2word, max_length=20, device='cpu'):
    model.eval()
    with torch.no_grad():
        img_tensor = image.unsqueeze(0).to(device) # (1, 3, 224, 224)
        encoder_out = model.encoder(img_tensor)
        
        h, c = model.init_hidden_state(encoder_out)
        
        start_token = word2idx.get('<start>', 1)
        # We need to construct the input tensor token by token
        # My model.forward assumes full caption input. I need a generate method or manual loop.
        # Manual loop here for generation (greedy):
        
        sampled_ids = []
        inputs = torch.tensor([start_token], dtype=torch.long).to(device) # (1)
        # Embed single token? Model.embedding(inputs) -> (1, embed_dim)
        # but model.embedding expects (batch, seq_len) in forward maybe? 
        # Let's use embedding layer directly.
        embedding = model.embedding(inputs.unsqueeze(0)).squeeze(1) # (1, embed_dim)
        
        for t in range(max_length):
            h, c, alpha = model.decoder_cell(embedding, h, c, encoder_out)
            out = model.fc(model.dropout(h)) # (1, vocab)
            _, predicted = out.max(1)
            
            sampled_ids.append(predicted.item())
            
            if idx2word[predicted.item()] == '<end>':
                break
                
            inputs = predicted
            embedding = model.embedding(inputs.unsqueeze(0)).squeeze(1)
            
        caption = []
        for x in sampled_ids:
            word = idx2word[x]
            if word == '<end>': break
            caption.append(word)
            
        return " ".join(caption)
