# Data Representation

This document explains the data used in FlowCy.

## Basic
The input sequence representation that are feeds into the neural network is a bert like representation, where binder and receptors sequences are concatenated into one, with a special token ```EOS``` marking the boudaries. 

The output of the neural network is the predicted logits of every vocabs for every amino acid position. The final vocab at each position is calculated using softmax followed by argmax. 

#### Input Conventions
* Token:  standard amino acids + 4 non standard amino acids + 5 special tokens
* Segment: 0 for padding, 1 for binder, 2 for receptor, 3 for special token
* Chain: n for every n unique protein chains ( an unique chain is every amino acids between two ```EOS```)

#### Mask Conventions
* attention: every token that are not amino acids are masked
* generation: every token that does not belong to a binder are masked
* loss: same as generation mask




## Data Preprocsssing
The binder and receptors are concatenated and special tokens are added.
To create a batch, every sample is padded to consistent lenght determined by the maximum sequence length in every batch. 



## Data Interface
### Protein Sample
 * Define what constitute one training data. 
 * Components
    * binder sequence
    * target sequences (None if unconditional generation)


```Python
@dataclass
class ProteinSample():
    binder_seq: str
    receptor_seq: list[str]|None
```


### Inference Sample
* Define what constitue one sample during inference
* Components
  * length of generated binder

```python 
@dataclass
class InferenceSample():
    binder_len: str
    receptor_seq:list[str]|None
```

### Encoded Sample
* Define the encoded input after tokenization and concatenation
* example: 
  * No receptor: Binder
  * One receptor: Receptor | EOS | Binder
  * Two receptor: Receptor 1 | EOS | Binder | EOS | Receptor 2

```python
@dataclass
class EncodedSample():
    encoded_binder: torch.tensor
    encoded_receptors: torch.tensor
    encoded_input: torch.tensor  
```

### Encoded Batch
* Define a batch of encoded sample

```python
@dataclass
class ProteinBatch():
    """
    define the output from the collator
    contain samples with consistent dimension
    """
    batch_token: torch.tensor               # [B, L]
    batch_segment: torch.tensor             # [B, L]
    batch_chain: torch.tensor               # [B, L]

    batch_attention_mask: torch.tensor      # [B, L]
    batch_generation_mask: torch.tensor     # [B, L]

    batch_seq_len: torch.tensor             # [B]
    batch_binder_len: torch.tensor          # [B]
```



