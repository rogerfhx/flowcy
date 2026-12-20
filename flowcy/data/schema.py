import torch 
import torch.nn as nn

from dataclasses import dataclass

@dataclass
class ProteinSample():
    """
    define the training input
    """
    binder_seq: str
    receptor_seq: list[str]|None
    # how to handle target chain order


@dataclass
class InferenceSample():
    """
    define the inference input
    """
    binder_len: str                 #"e.g 50-100"
    receptor_seq: list[str]|None     


@dataclass
class EncodedSample():
    """
    define the representation after tokenization and concatenatation
    """
    concatenated_input: str            # concatenated binder + receptors

    token: torch.tensor                # identify which token represent each position
    segment: torch.tensor              # identify whether each token belong to binder or receptor
    chain: torch.tensor                # identify whether each token belong to a different chain

    generation_mask: torch.tensor      # identify which position needed to be generated during inference


@dataclass
class ProteinBatch():
    """
    define the output from the collator
    contain samples with consistent dimension
    """
    token: torch.tensor               # [B, L]
    segment: torch.tensor             # [B, L]
    chain: torch.tensor               # [B, L]

    attention_mask: torch.tensor      # [B, L]
    generation_mask: torch.tensor     # [B, L]

    total_seq_len: torch.tensor       # [B]
    binder_len: torch.tensor          # [B]





