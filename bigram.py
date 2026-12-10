import torch
import torch.nn as nn
from torch.nn import functional as F

# this code is basically a decoder because we are using the triangular mask in our transformer, we have no cross attention here only self attention and feed forward, 
# hyperparameters 
batch_size = 32  # how mant independent sequences will we process in parallel ?
block_size = 8   # what is the maximum context length for predictions ?
max_iters = 5000  # increase the number iteration if you reduce the learning rate
eval_interval = 500
learning_rate = 3e-4   # we dropped down learning rate because the neural net is now bigger 
device = 'cuda' if torch.cuda.is_available() else 'cpu'  # this is the ability to run on a GPU, it would use cuda instead of CPU
eval_iters = 200 
n_embd = 384
n_head = 6    # 384 / 64 = 6 , which means that every head is a 64 dimensional as a standard 
n_layer = 6   # to make it run on a CPU you will have to break down the layers, embedding dimension and so on.
dropout = 0.2

torch.manual_seed(1337)

with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# here are all the unique characters that occur in this text
chars = sorted(list(set(text)))   # this creates a list of the set of unique characters in the text above
vocab_size = len(chars)   # the number of them will be the vocab_size
# create a mapping from characters to integers
# create a mapping from characters to integers
# when we tokenize, we convert raw text has a string to some sequence of integers according to some vocabulary of possible elements.
# other ways to do is by using sentence piece which also encodes text into integers but in a schema by using a different vocabulary. Sentence piece is a subword sort of tokenizer, that means we are not encoding entire words but we are not also encoding individual characters, it is a subword unit level and that is usually what is adopted in practice,
# also OpenAI has this library called Tiktoken that uses a byte pair encoding tokenizer, that is what gpt uses,
# using tiktoken gives a short sequence of integers with a very large vocabularies, for example hii = 71, the space in between ' ' = 4178, there = 612
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

# Train and test splits 
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data)) # first 90% will be train, rest val
train_data = data[:n]
val_data = data[n:] 

# data loading 
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,)) 
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)   #  if there is a GPU we need to make sure that when we load the data, we move it to device. 
    return x, y

@torch.no_grad()     # this telling pythom=n that anything that happens inside this function we will not call .backward on. So pytorch can be more efficient with its memory use because it does not have to store all the intermediate variables because we are never calling .backward, it is good practice to tell pytorch when we do not intend to do back propagation   
def estimate_loss():   # this averages up the loss over multiple batches, 
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)   # in particular we are going to iterate eval iter times, then we are going to get the loss
        for k in range(eval_iters):
            X,Y = get_batch(split)
            logits, loss = model(X,Y)
            losses[k] = loss.item()
        out[split] = losses.mean()     # then we are going to get the average loss for both splits, which would make the losses above a lot less noisy, 
    model.train()
    return out

class Head(nn.Module):
    # one head of self-attention 

    def __init__(self, head_size):
        super().__init__()    
        self.key = nn.Linear(n_embd, head_size, bias=False)    # key vector is what do i contain
        self.query = nn.Linear(n_embd, head_size, bias=False)  # query vector is what am i looking for 
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size))) 
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B,T,C = x.shape   
        k = self.key(x)   # (B, T, 16)
        q = self.query(x) # (B, T, 16)

        #compute attention scores ("affinities") 
        wei =  q @ k.transpose(-2, -1) * C**-0.5 # (B, T, 16) @ (B, 16, T) ---> (B, T, T)   # when the key and the token are sort of aligned, they will interact to a very high amount and then i will get to learn more about that specific token as opposed to any other token in the sequence, 
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))  # (B, T, T)
        wei = F.softmax(wei, dim=-1)  # (B, T, T)
        wei = self.dropout(wei)  # this is what is called dropout regularization  # we can use this to prevent some of the nodes from communicating  # it takes a neural network and it randomly, every forward backward pass, shuts off some subset of neurons, it randomly drops them to zero and trains without them but at test time everything is fully enabled,     
        # perform the weighted aggregation of the values
        v = self.value(x)  # (B,T,C)
        out = wei @ v # (B, T, T) @ (B, T, C) -> (B, T, C)
        return out 

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd) 
    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out) 
        return out
 
class FeedForward(nn.Module):
    # a simple linear layer followed by a non-linearity
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )
      
    def forward(self, x):
        return self.net(x) 


class Block(nn.Module):
    
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)    
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

# super simple bigram model 
class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        # what is going on here is that here in the constructor we are creating a token embedding table, and it is
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)      # for example here we have the nn embedding table and it is got a weight inside it which stores the sort of lookup table, so that would be moved to the GPU so that all the calculations here on the GPU and they can get a lot faster.  
        self.position_embedding_table = nn.Embedding(block_size, n_embd)   # we are not just encoding the identity of these tokens but also their position 
        # self.sa_heads = MultiHeadAttention(4, n_embd//4)  # i.e. 4 heads of 8-dimensional self attention 
        # self.ffwd = FeedForward(n_embd) 
        # self.lm_head = nn.Linear(n_embd, vocab_size)  # for it to go from token embeddings to logits we are going to need a linear layer 
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)  # final layer norm
        self.lm_head = nn.Linear(n_embd, vocab_size) 
    
    # we want to create a level of indirection here, we do not directly go to the embedding for the logits but instead we go through this intermediate phase 
    def forward(self, idx, targets=None):
        B, T = idx.shape
     
        # idx and targets are both (B,T) tensor of integers
        tok_emb = self.token_embedding_table(idx) # BTC the represents embed C (changing to tok_emb) this not going to give us logits directly instead it would give us token embeddings,  # (B,T,C)  # we are creating a token embedding table and it is of vocab size by vocab size, we are using nn.dot embedding which is a very thin wrapper. What is happening is that when we pass IDX here, every single integer in our input is going to refer to this embedding table and is going to pluck out a row of that embedding table corresponding to its index, so 24 in the xb (inputs) will go into the embedding table and will pluck out the 24th row and then 43 will go here and pluck out the 43rd row etc. And then Pytorch is going to arrange all of this into a batch by time, channel, in this case batch is 4, time is 8, C which is the channel is vocab size of 65 ( to calculate the prospective loss we can do -In(1/65)), so now we are going to pluck out all these rows, arrange them in a B by T by C, now we are going to interpret this as a logits. Logits are basically the scores for the next character in a sequence. So we are predicting what comes next based on just the individual identity of a single token, we can do that because currently the tokens are not talking to each other, they are independent.   
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))  # torch.arange(T, device=device) all the tokens form 0 to T-1 get embedded through the table to create a T by C, (T,this is going to give us the position embedding for each of the tokens, so if we have a sequence of length 8, we are going to get 8 position embeddings, one for each position, C)   
        x = tok_emb + pos_emb  #  (B,T,C)  # x will be the addition of the two above     
        x = self.blocks(x)   # (B,T,C)
        X = self.ln_f(x)    # (B,T,C)
        logits = self.lm_head(x)  # (B,T,C) this C is vocab size
        
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape  # this unpacks the numbers, 
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)  # -logloss that is best to find loss is known as the cross_entropy in Pytorch, so in this casr loss is the cross entropy on the predictions(logits) and the targets, so this measures the quality of the logits with respect to the targets, 

        return logits, loss
    
    # this is the generate function for the model
    def generate(self, idx, max_new_tokens):  # idx is basically the current context of some characters in a batch in some batch, so it is also B by T and the job of generate is to basically take this B by T and extend it to be B by T +1 +2 +3 and so it is just basically it continues the generation in all the batch dimensions in the time dimension, it will do that to max new tokens too,  
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            idx_cond = idx[:, -block_size:]
            # get the predictions
            logits, loss = self(idx_cond)
            # focus only on the last time step, once we get the logits, instead of B by T by C , we are going to pluck out the negetive one ( -1 ), the last element in the time dimension, because those are the predictions for what comes next, so this gives us logits.
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)   # we convert to probabilities using softmax, 
            # sample from the distribution / probabilities
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1) so idx next will become a B by one, because each one of the batch dimensions we are going to have a single prediction for what comes next. So this num samples = 1 will make this be a 1 -> (B, 1) ,   
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # idx_next gives (B, T+1)  # on the bottom whatever is predicted is concatenated on top of the previous idx along the first dimension which is the time dimension to create a B by T+1 that becomes a new idx. Those integers that come from the sampling process according to the probability distribution given in the above line and those integers get concatenated on top of the current of like running stream of integers, 
        return idx

model = BigramLanguageModel(vocab_size)    # when we create the model, we want to move the parameters to device, ( for example here we have the nn embedding table and it is got a  ) search for this comment above continuation 
m = model.to(device)

# create a Pytorch optimizer 
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters): 

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0:
      losses = estimate_loss()
      print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# generate from the model , here when we are creating a context we have to make sure that i create on the device, ( this concerns when we want to use a GPU )
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=2000)[0].tolist()))
  

