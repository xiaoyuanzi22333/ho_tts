# IndexTTS 多Worker并行处理解决方案

## 问题分析

你遇到的问题是：即使使用了 `uvicorn --workers 2` 启动多个worker，所有请求仍然在同一个worker上线性处理，而不是并行处理。

### 根本原因

1. **CUDA上下文冲突**: 多个worker共享同一个GPU，导致CUDA上下文冲突
2. **全局状态不共享**: 每个worker有自己的内存空间，全局变量不共享
3. **模型初始化冲突**: 多个worker同时初始化模型会导致CUDA内存冲突
4. **负载均衡问题**: uvicorn的负载均衡可能不够智能

## 解决方案

### 方案1: 使用Redis的共享状态方案 (推荐)

**文件**: `concurrent_http_redis.py`

**优点**:
- 真正的多worker并行处理
- 使用Redis作为共享状态，避免内存冲突
- 支持高并发场景

**使用方法**:
```bash
# 1. 安装Redis依赖
pip install redis

# 2. 启动Redis服务
sudo systemctl start redis

# 3. 启动多worker服务
./start_server_redis.sh
```

**工作原理**:
- 使用Redis队列存储待处理的请求
- 每个worker独立处理批次
- 通过Redis进行worker间通信

### 方案2: 修复版本 (简化方案)

**文件**: `concurrent_http_fixed.py`

**优点**:
- 不需要额外的Redis依赖
- 每个worker独立管理状态
- 解决CUDA冲突问题

**使用方法**:
```bash
# 直接启动
./start_server_fixed.sh
```

**工作原理**:
- 每个worker独立初始化TTS模型
- 使用`app.state`管理worker状态
- 避免全局变量冲突

## 测试验证

### 测试脚本
使用 `test_multi_worker.py` 来验证多worker是否正常工作：

```bash
# 1. 确保服务正在运行
# 2. 创建测试音频文件 test_audio.wav
# 3. 运行测试
python test_multi_worker.py
```

### 验证指标
- **并行效率**: 并发处理时间 vs 顺序处理时间
- **Worker分布**: 查看日志中的worker ID分布
- **性能提升**: 期望看到1.5x以上的性能提升

## 性能对比

| 方案 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| 原始版本 | 简单 | 无法真正并行 | 单worker场景 |
| Redis方案 | 真正并行，高并发 | 需要Redis依赖 | 生产环境 |
| 修复版本 | 简单，无额外依赖 | 内存使用较高 | 开发/测试环境 |

## 启动命令对比

### 原始版本 (有问题)
```bash
uvicorn concurrent_http:app --host 0.0.0.0 --port 8000 --workers 2
```

### Redis方案 (推荐)
```bash
uvicorn concurrent_http_redis:app --host 0.0.0.0 --port 8000 --workers 2
```

### 修复版本
```bash
uvicorn concurrent_http_fixed:app --host 0.0.0.0 --port 8000 --workers 2
```

## 监控和调试

### 健康检查
```bash
curl http://localhost:8000/health
```

### 查看Worker状态
```bash
# 查看进程
ps aux | grep uvicorn

# 查看GPU使用情况
nvidia-smi
```

### 日志分析
- 查找 `Worker {PID}` 来确认不同worker在处理请求
- 检查是否有CUDA错误
- 监控内存使用情况

## 最佳实践

1. **GPU内存管理**: 根据GPU内存大小选择合适的worker数量
2. **批次大小**: 调整`BATCH_SIZE`以平衡延迟和吞吐量
3. **超时设置**: 根据实际处理时间调整`BATCH_TIMEOUT`
4. **监控**: 使用健康检查端点监控服务状态

## 故障排除

### 常见问题

1. **CUDA内存不足**
   - 减少worker数量
   - 使用CPU模式
   - 调整批次大小

2. **Redis连接失败**
   - 检查Redis服务状态
   - 验证Redis配置

3. **请求超时**
   - 增加超时时间
   - 检查模型加载时间

### 调试命令
```bash
# 检查服务状态
curl http://localhost:8000/health

# 查看日志
tail -f /var/log/uvicorn.log

# 测试单个请求
curl -X POST http://localhost:8000/process \
  -H "Content-Type: application/json" \
  -d '{"text":"测试文本","audio_prompt":"test_audio.wav"}'
```
