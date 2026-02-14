"""
Forensic Security Tokenizer
Agentic SOC v3 | Agent #7: Forensic Analyst

Custom BPE tokenizer optimized for digital forensic artifacts:
  - File paths (Windows/Linux/macOS)
  - Registry keys and values
  - File hashes (MD5/SHA1/SHA256)
  - Timestamps (multiple formats)
  - Memory addresses and offsets
  - Disk sector/cluster references
  - Process IDs and thread IDs
  - Evidence identifiers and chain-of-custody refs
  - NTFS artifacts ($MFT, $UsnJrnl, $LogFile)
  - Network forensic tokens (MAC, IP, ports)
"""

import re
import json
import os
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple


# Pre-tokenization patterns for forensic data
FORENSIC_PATTERNS = [
    # Hashes
    (r'\b[a-fA-F0-9]{64}\b', '[HASH_SHA256]'),
    (r'\b[a-fA-F0-9]{40}\b', '[HASH_SHA1]'),
    (r'\b[a-fA-F0-9]{32}\b', '[HASH_MD5]'),
    # IPv4/IPv6
    (r'\b(?:\d{1,3}\.){3}\d{1,3}\b', '[IPV4]'),
    (r'\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b', '[IPV6]'),
    # MAC addresses
    (r'\b(?:[0-9a-fA-F]{2}[:-]){5}[0-9a-fA-F]{2}\b', '[MAC]'),
    # Memory addresses
    (r'\b0x[0-9a-fA-F]{8,16}\b', '[MEMADDR]'),
    # Timestamps
    (r'\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?', '[TIMESTAMP]'),
    (r'\b\d{10,13}\b', '[EPOCH]'),
    # Windows paths
    (r'[A-Z]:\\(?:[^\\\s:*?"<>|]+\\)*[^\\\s:*?"<>|]*', '[WINPATH]'),
    # Registry keys
    (r'(?:HKLM|HKCU|HKU|HKCR|HKCC)\\[^\s]+', '[REGKEY]'),
    # NTFS artifacts
    (r'\$(?:MFT|UsnJrnl|LogFile|Bitmap|AttrDef|BadClus|Boot|Secure|UpCase|Extend|Quota|ObjId|Reparse)',
     '[NTFS_ARTIFACT]'),
    # Linux paths
    (r'(?:/[\w\-\.]+)+/?', '[UNIXPATH]'),
    # CVE IDs
    (r'CVE-\d{4}-\d{4,7}', '[CVE]'),
    # MITRE technique IDs
    (r'T1\d{3}(?:\.\d{3})?', '[MITRE_TID]'),
    # Windows Event IDs
    (r'(?:Event\s*ID|EventID)[:\s]*(\d{1,5})', '[EVENTID]'),
    # PIDs
    (r'(?:PID|pid)[:\s]*(\d{1,7})', '[PID]'),
    # Disk sectors/clusters
    (r'(?:sector|cluster|offset)\s*(?:0x)?[0-9a-fA-F]+', '[DISK_REF]'),
    # Domain names
    (r'\b(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+(?:com|org|net|io|gov|edu|mil|info|biz|co)\b',
     '[DOMAIN]'),
    # Evidence IDs
    (r'(?:EV|EVD|EVID|evidence)[-_]?\d{3,10}', '[EVIDENCE_ID]'),
    # Severity/status
    (r'\b(?:CRITICAL|HIGH|MEDIUM|LOW|INFO|ALERT|WARNING|ERROR|DEBUG)\b', '[SEVERITY]'),
]


class ForensicTokenizer:
    """
    Custom BPE tokenizer for digital forensics.
    
    Features:
      - Pre-tokenization of forensic artifacts (paths, hashes, timestamps, etc.)
      - Atomic handling of forensic indicators
      - Special tokens for forensic analysis tasks
      - Save/load for persistence
    """
    
    SPECIAL_TOKENS = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
        "[EVIDENCE]", "[ARTIFACT]", "[TIMELINE]", "[TAMPERED]", "[CLEAN]",
        "[HASH_MD5]", "[HASH_SHA1]", "[HASH_SHA256]",
        "[IPV4]", "[IPV6]", "[MAC]", "[MEMADDR]",
        "[TIMESTAMP]", "[EPOCH]",
        "[WINPATH]", "[UNIXPATH]", "[REGKEY]",
        "[NTFS_ARTIFACT]", "[CVE]", "[MITRE_TID]",
        "[EVENTID]", "[PID]", "[DISK_REF]",
        "[DOMAIN]", "[EVIDENCE_ID]", "[SEVERITY]",
        "[LOG_START]", "[LOG_END]",
        "[PROCESS]", "[FILE]", "[REGISTRY]", "[NETWORK]", "[MEMORY]",
    ]
    
    def __init__(self, vocab_size: int = 32768, min_frequency: int = 2):
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.merges: List[Tuple[str, str]] = []
        self.forensic_tokens: Dict[str, str] = {}
        
        self._compiled_patterns = [
            (re.compile(p, re.IGNORECASE if '[SEVERITY]' in t else 0), t)
            for p, t in FORENSIC_PATTERNS
        ]
        
        self._init_special_tokens()
    
    def _init_special_tokens(self):
        for i, token in enumerate(self.SPECIAL_TOKENS):
            self.token_to_id[token] = i
            self.id_to_token[i] = token
    
    def _pre_tokenize(self, text: str) -> List[str]:
        """Apply forensic-aware pre-tokenization."""
        tokens = []
        remaining = text
        
        while remaining:
            best_match = None
            best_pos = len(remaining)
            best_token = None
            
            for pattern, token_type in self._compiled_patterns:
                m = pattern.search(remaining)
                if m and m.start() < best_pos:
                    best_match = m
                    best_pos = m.start()
                    best_token = token_type
            
            if best_match:
                if best_pos > 0:
                    prefix = remaining[:best_pos].strip()
                    if prefix:
                        tokens.extend(prefix.split())
                
                original = best_match.group()
                self.forensic_tokens[original] = best_token
                tokens.append(best_token)
                remaining = remaining[best_match.end():]
            else:
                tokens.extend(remaining.split())
                break
        
        return [t for t in tokens if t]
    
    def _get_pairs(self, word: List[str]) -> Counter:
        pairs = Counter()
        for i in range(len(word) - 1):
            pairs[(word[i], word[i + 1])] += 1
        return pairs
    
    def train(self, texts: List[str], verbose: bool = True) -> Dict:
        """Train BPE tokenizer on forensic texts."""
        if verbose:
            print(f"[ForensicTokenizer] Training on {len(texts):,} texts...")
            print(f"[ForensicTokenizer] Target vocab size: {self.vocab_size:,}")
        
        # Build character vocab from pre-tokenized texts
        word_freqs = Counter()
        for text in texts:
            tokens = self._pre_tokenize(text)
            for token in tokens:
                if token.startswith("[") and token.endswith("]"):
                    word_freqs[token] += 1
                else:
                    for char in token.lower():
                        word_freqs[char] += 1
        
        # Add characters to vocab
        for char, freq in word_freqs.items():
            if freq >= self.min_frequency and char not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[char] = idx
                self.id_to_token[idx] = char
        
        base_vocab = len(self.token_to_id)
        num_merges = self.vocab_size - base_vocab
        
        if verbose:
            print(f"[ForensicTokenizer] Base vocab: {base_vocab}, performing {num_merges} merges...")
        
        # Build word representations
        corpus = []
        for text in texts:
            tokens = self._pre_tokenize(text)
            for token in tokens:
                if not (token.startswith("[") and token.endswith("]")):
                    corpus.append(list(token.lower()))
        
        # BPE merges
        for merge_idx in range(max(0, num_merges)):
            pair_freqs = Counter()
            for word in corpus:
                for i in range(len(word) - 1):
                    pair_freqs[(word[i], word[i + 1])] += 1
            
            if not pair_freqs:
                break
            
            best_pair = pair_freqs.most_common(1)[0]
            pair, freq = best_pair
            
            if freq < self.min_frequency:
                break
            
            merged = pair[0] + pair[1]
            self.merges.append(pair)
            
            if merged not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[merged] = idx
                self.id_to_token[idx] = merged
            
            # Apply merge to corpus
            new_corpus = []
            for word in corpus:
                new_word = []
                i = 0
                while i < len(word):
                    if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
                        new_word.append(merged)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                new_corpus.append(new_word)
            corpus = new_corpus
            
            if verbose and (merge_idx + 1) % 1000 == 0:
                print(f"  Merge {merge_idx+1}/{num_merges}: '{pair[0]}' + '{pair[1]}' -> '{merged}' (freq: {freq})")
        
        if verbose:
            print(f"[ForensicTokenizer] Training complete. Final vocab: {len(self.token_to_id):,}")
            print(f"[ForensicTokenizer] Forensic tokens discovered: {len(self.forensic_tokens):,}")
        
        return {
            "vocab_size": len(self.token_to_id),
            "num_merges": len(self.merges),
            "forensic_tokens": len(self.forensic_tokens),
        }
    
    def _apply_bpe(self, token: str) -> List[str]:
        """Apply BPE merges to a single token."""
        word = list(token.lower())
        for left, right in self.merges:
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == left and word[i + 1] == right:
                    new_word.append(left + right)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
        return word
    
    def encode(self, text: str, add_special_tokens: bool = True,
               max_length: Optional[int] = None) -> List[int]:
        """Encode text to token IDs."""
        pre_tokens = self._pre_tokenize(text)
        ids = []
        
        if add_special_tokens:
            ids.append(self.token_to_id.get("[CLS]", 2))
        
        unk_id = self.token_to_id.get("[UNK]", 1)
        
        for token in pre_tokens:
            if token in self.token_to_id:
                ids.append(self.token_to_id[token])
            else:
                subwords = self._apply_bpe(token)
                for sw in subwords:
                    ids.append(self.token_to_id.get(sw, unk_id))
        
        if add_special_tokens:
            ids.append(self.token_to_id.get("[SEP]", 3))
        
        if max_length:
            if len(ids) < max_length:
                ids.extend([0] * (max_length - len(ids)))
            else:
                ids = ids[:max_length]
        
        return ids
    
    def decode(self, ids: List[int]) -> str:
        """Decode token IDs back to text."""
        tokens = []
        skip = {0, self.token_to_id.get("[CLS]", 2), self.token_to_id.get("[SEP]", 3)}
        for id_ in ids:
            if id_ in skip:
                continue
            token = self.id_to_token.get(id_, "[UNK]")
            tokens.append(token)
        return " ".join(tokens)
    
    def save(self, path: str):
        """Save tokenizer to JSON."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        data = {
            "vocab_size": self.vocab_size,
            "min_frequency": self.min_frequency,
            "token_to_id": self.token_to_id,
            "merges": self.merges,
            "forensic_tokens": dict(list(self.forensic_tokens.items())[:1000]),
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'ForensicTokenizer':
        """Load tokenizer from JSON."""
        with open(path) as f:
            data = json.load(f)
        
        tok = cls(data["vocab_size"], data["min_frequency"])
        tok.token_to_id = data["token_to_id"]
        tok.id_to_token = {int(v): k for k, v in tok.token_to_id.items()}
        tok.merges = [tuple(m) for m in data["merges"]]
        tok.forensic_tokens = data.get("forensic_tokens", {})
        return tok
