import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F

class EncoderCNN(nn.Module):
    def __init__(self, encoded_image_size=14):
        super(EncoderCNN, self).__init__()
        resnet = models.resnet50(pretrained=True)
        # Remove linear and pool layers (last two)
        modules = list(resnet.children())[:-2]
        self.resnet = nn.Sequential(*modules)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((encoded_image_size, encoded_image_size))
        
        # Freeze parameters
        for param in self.resnet.parameters():
            param.requires_grad = False
            
    def forward(self, images):
        # images: (batch, 3, 224, 224)
        out = self.resnet(images) # (batch, 2048, 7, 7) or similar depending on input size logic
        # If input is 224x224, output of layer4 is 7x7.
        # We might not need adaptive pool if we are sure it's 7x7, but instructions might vary.
        # Instructions say "sortie de la dernière convolution".
        # Let's keep it 7x7 (49 locations).
        # We need to flatten to (batch, num_pixels, encoder_dim) -> (batch, 49, 2048)
        out = out.permute(0, 2, 3, 1) # (batch, 7, 7, 2048)
        out = out.view(out.size(0), -1, out.size(3)) # (batch, 49, 2048)
        return out

class Attention(nn.Module):
    def __init__(self, encoder_dim, hidden_dim, attention_dim):
        super(Attention, self).__init__()
        # Equation: scores = W_att * concat(features, hidden)
        # To make dimensions specific:
        # We'll map both to attention_dim and then tanh?
        # The instructions say: attention_scores = W_{att} * concat(features, hidden_state)
        # This implies a Linear layer taking (encoder_dim + hidden_dim) -> 1 (scalar score)
        
        self.attn = nn.Linear(encoder_dim + hidden_dim, 1) # Output score directly? 
        # Usually typical attention is V^T * tanh(W1*features + W2*hidden) or similar.
        # But if instructions say direct concat:
        # We will assume W_{att} projects to scalar score 1.
        
    def forward(self, features, hidden_state):
        # features: (batch, num_pixels, encoder_dim)
        # hidden_state: (batch, hidden_dim)
        
        # Expand hidden state to match pixels
        hidden_expanded = hidden_state.unsqueeze(1).repeat(1, features.size(1), 1) # (batch, 49, hidden)
        
        # Concat
        combined = torch.cat((features, hidden_expanded), dim=2) # (batch, 49, encoder_dim + hidden_dim)
        
        # Calculate scores
        # scores = self.attn(combined) # (batch, 49, 1)
        # Let's assume there is a tanh or similar nonlinearity? Usually yes unless specified otherwise.
        # Instruction: attention_scores = W_{att} * concat(features, hidden_state)
        # It's a bit ambiguous if there's a nonlinearity. Standard Bahdanau uses tanh.
        # Adding tanh for stability if not strictly forbidden.
        scores = self.attn(combined).squeeze(2) # (batch, 49)
        
        alpha = F.softmax(scores, dim=1) # (batch, 49)
        
        # Context vector = sum(alpha * features)
        # alpha: (batch, 49) -> (batch, 49, 1)
        context = (features * alpha.unsqueeze(2)).sum(dim=1) # (batch, encoder_dim)
        
        return context, alpha

class LSTMWithAttention(nn.Module):
    def __init__(self, input_size, hidden_size, encoder_dim):
        super(LSTMWithAttention, self).__init__()
        self.hidden_size = hidden_size
        self.attention = Attention(encoder_dim, hidden_size, hidden_size) # attention_dim unused in this simplistic concat formula
        
        # LSTM custom equations:
        # i_t = σ(W_i * concat(x_t, h_{t-1}, att_t)) -> input is (input_size + hidden_size + encoder_dim)
        # if att_t is context vector (encoder_dim)
        
        self.input_gate = nn.Linear(input_size + hidden_size + encoder_dim, hidden_size)
        self.forget_gate = nn.Linear(input_size + hidden_size + encoder_dim, hidden_size)
        self.cell_gate = nn.Linear(input_size + hidden_size + encoder_dim, hidden_size)
        self.output_gate = nn.Linear(input_size + hidden_size + encoder_dim, hidden_size)
        
    def forward(self, embedding, hidden_state, cell_state, encoder_features):
        # embedding: (batch, input_size) -> x_t
        # hidden_state: (batch, hidden_size) -> h_{t-1}
        # cell_state: (batch, hidden_size) -> c_{t-1}
        # encoder_features: (batch, pixels, encoder_dim)
        
        # Calculate Attention (att_t / context)
        context, alpha = self.attention(encoder_features, hidden_state) # (batch, encoder_dim)
        
        # Concat(x_t, h_{t-1}, att_t)
        combined = torch.cat((embedding, hidden_state, context), dim=1) # (batch, input + hidden + enc)
        
        # Gates
        i_t = torch.sigmoid(self.input_gate(combined))
        f_t = torch.sigmoid(self.forget_gate(combined))
        o_t = torch.sigmoid(self.output_gate(combined))
        c_tilde = torch.tanh(self.cell_gate(combined))
        
        c_t = f_t * cell_state + i_t * c_tilde
        h_t = o_t * torch.tanh(c_t)
        
        return h_t, c_t, alpha

class ImageCaptioningModel(nn.Module):
    def __init__(self, embed_dim, hidden_dim, vocab_size, encoder_dim=2048, embedding_layer=None):
        super(ImageCaptioningModel, self).__init__()
        self.encoder = EncoderCNN()
        self.encoder_dim = encoder_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        
        # Embedding layer
        if embedding_layer is not None:
            self.embedding = embedding_layer
        else:
            self.embedding = nn.Embedding(vocab_size, embed_dim)
            
        # Decoder
        self.decoder_cell = LSTMWithAttention(embed_dim, hidden_dim, encoder_dim)
        
        # Initial hidden state generators
        self.init_h = nn.Linear(encoder_dim, hidden_dim) # From mean of features maybe?
        self.init_c = nn.Linear(encoder_dim, hidden_dim)
        
        # Output layer to vocab
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(0.5)
        
    def init_hidden_state(self, encoder_out):
        # encoder_out: (batch, 49, 2048)
        mean_encoder_out = encoder_out.mean(dim=1)
        h = self.init_h(mean_encoder_out) # (batch, hidden_dim)
        c = self.init_c(mean_encoder_out)
        return h, c
        
    def forward(self, images, captions):
        # images: (batch, 3, 224, 224)
        # captions: (batch, max_len)
        
        encoder_out = self.encoder(images) # (batch, 49, 2048)
        
        batch_size = images.size(0)
        h, c = self.init_hidden_state(encoder_out)
        
        # We don't verify caption lengths here, assume padded
        caption_len = captions.size(1) 
        
        # To store results
        outputs = torch.zeros(batch_size, caption_len, self.vocab_size).to(images.device)
        alphas = torch.zeros(batch_size, caption_len, encoder_out.size(1)).to(images.device)
        
        # Embed captions
        embeddings = self.embedding(captions) # (batch, len, embed_dim)
        
        # Iterate (we pass the PREVIOUS word to predict the NEXT one)
        # Usually current input is captions[:, t] to predict captions[:, t+1] (or loss against it)
        # Using Teacher Forcing
        for t in range(caption_len):
            # Input at time t
            embedding = embeddings[:, t, :]
            
            h, c, alpha = self.decoder_cell(embedding, h, c, encoder_out)
            
            # Prediction
            out = self.fc(self.dropout(h))
            
            outputs[:, t, :] = out
            alphas[:, t, :] = alpha
            
        return outputs, alphas # Outputs is logits
