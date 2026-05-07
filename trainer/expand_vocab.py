import sentencepiece.sentencepiece_model_pb2 as sp_model
import os
import sentencepiece as spm

from yue_vocab import yue_symbols
from japanese_processor import ja_symbols
from malaya_symbols import malaya_symbols


# yue_tokens = sorted(yue_symbols)

ja_symbols = ["JP"+symbol for symbol in ja_symbols]
ja_tokens = sorted(ja_symbols)
finetune_model_dir = "checkpoints"
hoho_tokens = ['<moan>', '<sigh>', '<hum>', '<scream>', '<screamn>', '<treble>', '<tremble>', '<sorrow>', '<cry>', '<suck>']



def load_sentencepiece_model(model_path):
    sp = spm.SentencePieceProcessor()
    sp.load(model_path)
    return sp



def expand_vocab(path, new_path, additional_special_tokens=[]):
    m = sp_model.ModelProto()
    with open(path, "rb") as f:
        m.ParseFromString(f.read())
    for token in additional_special_tokens:
        new_token = sp_model.ModelProto().SentencePiece()
        new_token.piece = token
        new_token.score = 0
        m.pieces.append(new_token)

    with open(new_path, "wb") as f:
        f.write(m.SerializeToString())
    print(f"Expanded BPE model saved to: {new_path}")







if __name__ == "__main__":
    
    
    # # create a new bpe model
    old_bpe_model_path = os.path.join(finetune_model_dir, "bpe.model")
    new_bpe_model_path = os.path.join(finetune_model_dir, "bpe_malay.model")
    expand_vocab(
        old_bpe_model_path,
        new_bpe_model_path,
        additional_special_tokens=malaya_symbols,
    )


    # valid the new bpe model
    new_bpe_model_path = os.path.join(finetune_model_dir, "bpe_malay.model")
    new_bpe_model = load_sentencepiece_model(new_bpe_model_path)
    for tag in malaya_symbols:
        token_id = new_bpe_model.piece_to_id(tag)
        if token_id == new_bpe_model.unk_id():
            print(f"Tag '{tag}' not found in the new BPE model!")
        else:
            print(f"Tag '{tag}' ID: {token_id}")