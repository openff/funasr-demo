# .gitignore 文件使用说明

## 概述

这个 `.gitignore` 文件专门为FunASR语音识别项目设计，包含了完整的Git忽略规则，确保不必要的文件不会被提交到版本控制系统中。

## 主要忽略类别

### 1. Python 相关文件
- **字节码文件**: `*.pyc`, `__pycache__/` 等
- **虚拟环境**: `venv/`, `.conda/` 等
- **包构建文件**: `build/`, `dist/`, `*.egg-info/` 等

### 2. 机器学习模型文件
- **大型模型**: `*.bin`, `*.pt`, `*.onnx` 等
- **检查点**: `checkpoints/`, `*.ckpt` 等
- **数据集**: `data/`, `datasets/` 等
- **缓存**: `.cache/`, `model_cache/` 等

### 3. 音频文件
- **音频格式**: `*.wav`, `*.mp3`, `*.flac` 等
- **临时音频**: `temp_audio/`, `recordings/` 等
- **处理文件**: `*.pcm`, `*.raw` 等

### 4. FunASR 特定
- **模型目录**: `models/`, `pretrained_models/` 等
- **输出结果**: `transcripts/`, `results/` 等
- **配置文件**: `config.local.*`, `personal_config.*` 等

### 5. 开发环境
- **IDE配置**: `.vscode/`, `.idea/` 等
- **系统文件**: `.DS_Store`, `Thumbs.db` 等
- **日志文件**: `*.log`, `logs/` 等

### 6. 敏感信息
- **环境变量**: `.env`, `.env.local` 等
- **认证文件**: `*.key`, `credentials.json` 等
- **配置文件**: `config.ini`, `settings.local.*` 等

## 使用方法

### 1. 应用到现有项目

如果项目已经存在：

```bash
# 复制 .gitignore 到项目根目录
cp .gitignore /path/to/your/funasr/project/

# 如果已经有被跟踪的文件需要忽略
git rm --cached filename
git commit -m "Remove tracked files that should be ignored"
```

### 2. 新项目使用

```bash
# 在项目根目录创建 .gitignore
cp .gitignore /path/to/new/project/
cd /path/to/new/project/
git init
git add .gitignore
git commit -m "Add .gitignore for FunASR project"
```

### 3. 自定义规则

在文件末尾的"项目特定的忽略规则"部分添加您的自定义规则：

```gitignore
# 项目特定的忽略规则
my_custom_directory/
*.custom_extension
specific_file.txt
```

### 4. 例外规则

如果需要强制包含某些通常被忽略的文件，使用 `!` 前缀：

```gitignore
# 忽略所有 .json 文件
*.json

# 但包含重要的配置文件
!important_config.json
!schema.json
```

## 常见场景

### 1. 模型文件管理

大型模型文件（如 `*.bin`, `*.pt`）默认被忽略。如果需要包含小型模型文件：

```gitignore
# 在例外规则部分添加
!small_model.bin
!config_model.pt
```

### 2. 示例音频文件

如果项目需要包含示例音频文件：

```gitignore
# 在例外规则部分添加
!examples/*.wav
!demo_audio.mp3
```

### 3. 配置文件

敏感配置文件被忽略，但可以包含模板文件：

```gitignore
# 忽略实际配置
config.json

# 包含配置模板
!config.template.json
!config.example.json
```

## 最佳实践

### 1. 定期检查

```bash
# 查看被忽略的文件
git status --ignored

# 检查特定文件是否被忽略
git check-ignore filename
```

### 2. 清理已跟踪的文件

如果某些文件已经被Git跟踪但现在需要忽略：

```bash
# 停止跟踪但保留本地文件
git rm --cached filename

# 停止跟踪整个目录
git rm -r --cached directory/

# 提交更改
git commit -m "Stop tracking ignored files"
```

### 3. 验证忽略规则

```bash
# 测试文件是否会被忽略
echo "test content" > test_file.log
git add test_file.log
# 如果文件被正确忽略，git add 会显示警告或无效果
```

## 注意事项

1. **模型文件**: 大型模型文件不适合Git管理，建议使用Git LFS或外部存储
2. **数据集**: 训练数据应该单独管理，不要提交到代码仓库
3. **敏感信息**: 确保API密钥、密码等敏感信息不会被意外提交
4. **音频文件**: 除非是小型示例文件，否则不要提交音频文件到Git

## 故障排除

### 问题1: 文件仍然被跟踪

```bash
# 解决方案: 先移除跟踪，再忽略
git rm --cached filename
git commit -m "Remove tracked file"
```

### 问题2: .gitignore 不生效

```bash
# 解决方案: 清除Git缓存
git rm -r --cached .
git add .
git commit -m "Update .gitignore"
```

### 问题3: 需要包含被忽略的文件

```bash
# 解决方案: 使用例外规则或强制添加
git add -f filename  # 强制添加
# 或在 .gitignore 中添加 !filename
```

## 维护

定期检查和更新 `.gitignore` 文件：

1. 添加新的文件类型和目录
2. 根据项目发展调整规则
3. 移除不再需要的规则
4. 确保团队成员使用相同的忽略规则

---

**提示**: 这个 `.gitignore` 文件是一个起点，请根据您的具体项目需求进行调整和优化。
