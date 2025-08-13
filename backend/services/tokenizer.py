from __future__ import annotations
from typing import List, Dict

# Minimal BPE-like tokenizer stub for symbols
class BPETokenizer:
	def __init__(self) -> None:
		self.symbol_to_id: Dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
		self.id_to_symbol: Dict[int, str] = {v: k for k, v in self.symbol_to_id.items()}

	@property
	def vocab_size(self) -> int:
		return len(self.symbol_to_id)

	def encode(self, text: str) -> List[int]:
		# Placeholder: byte-level tokenization to handle arbitrary symbols
		ids: List[int] = [1]  # <bos>
		for b in text.encode("utf-8", errors="ignore"):
			sym = f"<b:{b}>"
			if sym not in self.symbol_to_id:
				idx = len(self.symbol_to_id)
				self.symbol_to_id[sym] = idx
				self.id_to_symbol[idx] = sym
			ids.append(self.symbol_to_id[sym])
		ids.append(2)  # <eos>
		return ids

	def decode(self, ids: List[int]) -> str:
		bytes_out: bytearray = bytearray()
		for i in ids:
			sym = self.id_to_symbol.get(i, "")
			if sym.startswith("<b:") and sym.endswith(">"):
				try:
					byte_val = int(sym[3:-1])
					bytes_out.append(byte_val)
				except Exception:
					continue
		return bytes(bytes_out).decode("utf-8", errors="ignore")
