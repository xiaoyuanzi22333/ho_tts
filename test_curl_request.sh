#!/bin/bash

# IndexTTS Triton 推理请求示例

echo "=== IndexTTS Triton 推理请求示例 ==="

# 检查服务器状态
echo "1. 检查服务器状态..."
if curl -s http://localhost:8000/v2/health/ready > /dev/null; then
    echo "✓ 服务器状态正常"
else
    echo "✗ 服务器状态异常"
    exit 1
fi

# 创建示例请求 JSON
echo "2. 创建推理请求..."

# 注意：这里需要实际的音频文件路径
AUDIO_FILE="sample_audio.wav"

if [ ! -f "$AUDIO_FILE" ]; then
    echo "⚠️  音频文件不存在: $AUDIO_FILE"
    echo "请提供一个音频提示文件，或者修改 AUDIO_FILE 变量"
    exit 1
fi

# 将音频文件编码为 base64
AUDIO_BASE64=$(base64 -w 0 "$AUDIO_FILE")

# 创建请求 JSON
cat > request.json << EOF
{
  "id": "test_request_1",
  "inputs": [
    {
      "name": "audio_prompt_list",
      "shape": [1, 1],
      "datatype": "BYTES",
      "data": ["$AUDIO_BASE64"]
    },
    {
      "name": "text_list",
      "shape": [1, 1], 
      "datatype": "BYTES",
      "data": ["你好，这是一个测试。"]
    }
  ],
  "outputs": [
    {
      "name": "audio_output"
    }
  ]
}
EOF

echo "✓ 请求 JSON 已创建: request.json"

# 发送推理请求
echo "3. 发送推理请求..."
curl -X POST http://localhost:8000/v2/models/indextts/infer \
  -H "Content-Type: application/json" \
  -d @request.json \
  -o response.json

if [ $? -eq 0 ]; then
    echo "✓ 推理请求成功"
    echo "响应已保存到: response.json"
    
    # 检查响应
    if [ -f "response.json" ]; then
        echo "响应内容预览:"
        head -c 200 response.json
        echo "..."
    fi
else
    echo "✗ 推理请求失败"
fi

# 清理临时文件
# rm -f request.json response.json
