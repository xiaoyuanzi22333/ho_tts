import gzip
import hashlib
import shutil
from pathlib import Path

def compress_and_rename_by_hash(pth_path: str | Path) -> Path:
    """
    1. 读取 .pth 文件
    2. gzip 压缩
    3. 计算压缩后数据的 SHA-256
    4. 用哈希值作为文件名保存 .gz 文件
    """
    pth_path = Path(pth_path)
    if not pth_path.exists():
        raise FileNotFoundError(f"文件不存在: {pth_path}")

    # 临时压缩到内存或临时文件
    temp_gz = pth_path.with_suffix(".pth.gz.tmp")
    
    print(f"正在压缩: {pth_path.name} → {temp_gz.name}")
    with open(pth_path, "rb") as f_in:
        with gzip.open(temp_gz, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)

    # 计算压缩文件的哈希
    print("正在计算 SHA-256...")
    sha256_hash = hashlib.sha256()
    with open(temp_gz, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            sha256_hash.update(chunk)
    hash_hex = sha256_hash.hexdigest()

    # 最终文件名：哈希.gz
    final_gz_path = pth_path.with_name(f"{hash_hex}.gz").resolve()

    # 移动临时文件 → 最终文件
    temp_gz.replace(final_gz_path)
    print(f"完成！压缩文件已保存为：\n   {final_gz_path}")
    print(f"哈希名称: {hash_hex}.gz")

    return final_gz_path



if __name__ == "__main__":
    # 替换成你的 .pth 文件路径
    input_pth = "checkpoints/bigvgan_discriminator.pth"   # ← 修改这里！

    try:
        final_file = compress_and_rename_by_hash(input_pth)
        print(f"\n成功生成哈希命名文件：\n   {final_file.name}")
    except Exception as e:
        print(f"错误: {e}")