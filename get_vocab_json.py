import json
from sentencepiece import SentencePieceProcessor

sp_model = SentencePieceProcessor(model_file='checkpoints/bpe.model')
vocab = {sp_model.id_to_piece(i): i for i in range(sp_model.get_piece_size())}

with open('vocab.json', 'w', encoding='utf-8') as f:
    json.dump(vocab, f, ensure_ascii=False, indent=2)