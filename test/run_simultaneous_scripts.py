import multiprocessing
import subprocess
import sys
import shlex
import time
import argparse
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def run_script(script_with_args):
    """运行单个脚本"""
    try:
        # 使用shlex.split来正确解析命令行参数
        cmd_parts = shlex.split(script_with_args)
        # 将python解释器路径添加到命令前面
        cmd = [sys.executable] + cmd_parts
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        print(f"脚本 {script_with_args} 输出:\n{result.stdout}")
        if result.stderr:
            print(f"脚本 {script_with_args} 错误:\n{result.stderr}")
    except Exception as e:
        print(f"运行脚本 {script_with_args} 时出错: {str(e)}")

def main(args):
    # 要同时运行的脚本列表
    scripts = [
        f"{SCRIPT_DIR / 'use_inference_api.py'} --route stream_inference_yue --server_address {args.server_address} --server_port {args.server_port} --save_num 1 --text '端到端隐私加密确保您可以放心体验所有模型' --lang yue --user_name chatgpt_man",  
        f"{SCRIPT_DIR / 'use_inference_api.py'} --route stream_inference --server_address {args.server_address} --server_port {args.server_port} --save_num 2 --text 'Hello world, this is a test for speech synthesis' --lang en --user_name Donald_Trump",
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --route stream_inference --server_address {args.server_address} --server_port {args.server_port} --save_num 3 --text 'Technology is advancing rapidly' --lang en --user_name Donald_Trump",
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --route stream_inference --server_address {args.server_address} --server_port {args.server_port} --save_num 4 --text 'AI and machine learning are transforming the world' --lang en --user_name Donald_Trump",  

        # f"{SCRIPT_DIR / 'use_inference_api.py'} --route stream_inference_yue --server_address {args.server_address} --server_port {args.server_port} --save_num 5 --text '我今日去街市買菜，見到一啲好新鮮嘅菜。有條魚好肥美，我即刻買咗。' --lang yue --user_name linzhiling_new_1channel",  
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --route stream_inference_yue --server_address {args.server_address} --server_port {args.server_port} --save_num 6 --text '各位朋友，喺講《三國演義》之前啊，我唸一首詞畀大家聽下吓。' --lang yue --user_name Donald_Trump",
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --route stream_inference_yue --server_address {args.server_address} --server_port {args.server_port} --save_num 7 --text '各位朋友，喺講《三國演義》之前啊，我唸一首詞畀大家聽下吓。' --lang yue --user_name linzhiling_new_1channel",
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --route stream_inference --server_address {args.server_address} --server_port {args.server_port} --save_num 8 --text '在一个阳光明媚的周末，我去了公园散步，看到了很多美丽的花朵和鸟儿' --lang zh --user_name linzhiling_new_1channel",  
        
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --server_address {args.server_address} --server_port {args.server_port} --save_num 9 --text 'We know technology is advancing quickly, but AI is moving even faster' --lang en --user_name linzhiling_new_1channel",  
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --server_address {args.server_address} --server_port {args.server_port} --save_num 10 --text 'Hello world, this is a different test' --lang en --user_name linzhiling_new_1channel",
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --server_address {args.server_address} --server_port {args.server_port} --save_num 11 --text 'Technology is advancing rapidly' --lang en --user_name linzhiling_new_1channel",
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --server_address {args.server_address} --server_port {args.server_port} --save_num 12 --text 'AI and machine learning are transforming the world' --lang en --user_name linzhiling_new_1channel",
        
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --server_address {args.server_address} --server_port {args.server_port} --save_num 13 --text 'We know technology is advancing quickly, but AI is moving even faster' --lang en --user_name linzhiling_new_1channel",  
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --server_address {args.server_address} --server_port {args.server_port} --save_num 14 --text 'Hello world, this is a different test' --lang en --user_name linzhiling_new_1channel",
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --server_address {args.server_address} --server_port {args.server_port} --save_num 15 --text 'Technology is advancing rapidly' --lang en --user_name linzhiling_new_1channel",
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --server_address {args.server_address} --server_port {args.server_port} --save_num 16 --text 'AI and machine learning are transforming the world' --lang en --user_name linzhiling_new_1channel",  
        
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --server_address {args.server_address} --server_port {args.server_port} --save_num 17 --text 'We know technology is advancing quickly, but AI is moving even faster' --lang en --user_name linzhiling_new_1channel",  
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --server_address {args.server_address} --server_port {args.server_port} --save_num 18 --text 'Hello world, this is a different test' --lang en --user_name linzhiling_new_1channel",
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --server_address {args.server_address} --server_port {args.server_port} --save_num 19 --text 'Technology is advancing rapidly' --lang en --user_name linzhiling_new_1channel",
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --server_address {args.server_address} --server_port {args.server_port} --save_num 20 --text 'AI and machine learning are transforming the world' --lang en --user_name linzhiling_new_1channel",  
        
        #######
        
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --route stream_inference_ja --server_address {args.server_address} --server_port {args.server_port} --save_num 1 --text 'こんにちは、良い一日を' --lang ja --user_name Donald_Trump",
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --route stream_inference_ja --server_address {args.server_address} --server_port {args.server_port} --save_num 2 --text 'のぞみは満席だったけど、ひかりならギリギリ座れたよ！' --lang ja --user_name linzhiling_new_1channel",
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --route stream_inference_ja --server_address {args.server_address} --server_port {args.server_port} --save_num 3 --text 'ちょっと待って！ヴェトナムのホーチミンでリュック盗まれちゃってさ…' --lang ja --user_name linzhiling_new_1channel",
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --route stream_inference_ja --server_address {args.server_address} --server_port {args.server_port} --save_num 4 --text '大丈夫、ファスナー付きのシークレットポケットに入れてたからセーフ！' --lang ja --user_name linzhiling_new_1channel",
        
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --route stream_inference_ja --server_address {args.server_address} --server_port {args.server_port} --save_num 5 --text 'こんにちは、良い一日を' --lang ja --user_name Andy_Lau",
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --route stream_inference_ja --server_address {args.server_address} --server_port {args.server_port} --save_num 6 --text 'のぞみは満席だったけど、ひかりならギリギリ座れたよ！' --lang ja --user_name Andy_Lau",
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --route stream_inference_ja --server_address {args.server_address} --server_port {args.server_port} --save_num 7 --text 'ちょっと待って！ヴェトナムのホーチミンでリュック盗まれちゃってさ…' --lang ja --user_name linzhiling_new_1channel",
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --route stream_inference_ja --server_address {args.server_address} --server_port {args.server_port} --save_num 8 --text '大丈夫、ファスナー付きのシークレットポケットに入れてたからセーフ！' --lang ja --user_name linzhiling_new_1channel",
        
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --route stream_inference_ja --server_address {args.server_address} --server_port {args.server_port} --save_num 9  --text 'こんにちは、良い一日を' --lang ja --user_name Donald_Trump",
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --route stream_inference_ja --server_address {args.server_address} --server_port {args.server_port} --save_num 10 --text 'のぞみは満席だったけど、ひかりならギリギリ座れたよ！' --lang ja --user_name Andy_Lau",
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --route stream_inference_ja --server_address {args.server_address} --server_port {args.server_port} --save_num 11 --text 'ちょっと待って！ヴェトナムのホーチミンでリュック盗まれちゃってさ…' --lang ja --user_name Andy_Lau",
        # f"{SCRIPT_DIR / 'use_inference_api.py'} --route stream_inference_ja --server_address {args.server_address} --server_port {args.server_port} --save_num 12 --text '大丈夫、ファスナー付きのシークレットポケットに入れてたからセーフ！' --lang ja --user_name Donald_Trump",
    ]
    
    # 创建进程列表
    processes = []
    
    # 为每个脚本创建进程
    for script in scripts:
        process = multiprocessing.Process(target=run_script, args=(script,))
        processes.append(process)
    
    print(f"准备同时运行 {len(processes)} 个脚本...")
    
    # 同时启动所有进程
    for i, process in enumerate(processes):
        print(f"启动进程 {i+1}: {scripts[i]}")
        process.start()
    
    # 等待所有进程完成
    for i, process in enumerate(processes):
        process.join()
        print(f"进程 {i+1} 已完成")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--server_port", type=int, default=8888, help="server port")
    parser.add_argument("--server_address", type=str, default="localhost", help="server address")
    args = parser.parse_args()
    main(args)