import json
from sentencepiece import SentencePieceProcessor

def export_vocab_to_json(model_path, output_file):
    # 加载 BPE 模型
    sp = SentencePieceProcessor()
    sp.load(model_path)
    
    # 提取词汇表
    vocab_list = []
    for i in range(sp.get_piece_size()):
        token = sp.id_to_piece(i)  # 获取 token（字符串）
        vocab_list.append(token)
    
    # 转换为 JSON 格式（可以选择不同的结构）
    vocab_dict = {str(i): token for i, token in enumerate(vocab_list)}  # 使用 ID 作为键
    # 或者仅保存 token 列表：vocab_list
    
    # 保存为 JSON 文件
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(vocab_dict, f, ensure_ascii=False, indent=4)
    
    print(f"词汇表已以 JSON 格式保存到 {output_file}，共 {len(vocab_list)} 个 token")

# 示例用法
model_path = "checkpoints/bpe_seperate.model"  # 替换为你的 bpe.model 文件路径
output_file = "vocab.json"  # 导出的词汇表文件
export_vocab_to_json(model_path, output_file)