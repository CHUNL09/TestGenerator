# RAG使用指南

## 概述
使用检索增强生成(RAG)技术，从现有测试代码中学习并生成符合自定义框架的新测试代码。

## 安装步骤

### 1. 安装依赖
```bash
pip install -r rag_requirements.txt
```

### 2. 设置API密钥
```bash
export OPENAI_API_KEY="your-openai-api-key"
```

或在代码中直接设置：
```python
api_key = "your-openai-api-key"
rag = TestCodeRAG(openai_api_key=api_key)
```

## 使用流程

### 步骤1: 准备测试示例
从现有代码库收集高质量的测试示例：

```python
from rag_test_generator import TestExample, TestCodeRAG

# 准备示例（建议20-100个）
examples = [
    TestExample(
        filename="test_feature_a.py",
        description="测试功能A",
        test_type="unit",  # unit, integration, e2e
        code="你的测试代码..."
    ),
    # 更多示例...
]
```

### 步骤2: 初始化并加载示例
```python
# 初始化（只需一次）
rag = TestCodeRAG(
    openai_api_key="your-api-key",
    collection_name="my_test_examples",
    persist_directory="./my_vector_db"
)

# 添加示例到向量数据库（只需执行一次）
rag.add_test_examples(examples)
```

### 步骤3: 准备框架指南
```python
framework_guide = """
# 你的测试框架使用说明
- 类结构
- 断言方法
- Mock方式
- 命名规范
等等...
"""
```

### 步骤4: 生成测试代码
```python
requirement = "为用户注册功能编写测试"

generated_code = rag.generate_test(
    requirement=requirement,
    test_type="integration",  # 可选，用于过滤示例
    framework_guide=framework_guide,
    model="gpt-4o-mini"  # 或 "gpt-4" 获得更好质量
)

print(generated_code)
```

## 高级用法

### 1. 批量加载现有测试文件
```python
import os
import glob

def load_tests_from_directory(directory: str) -> List[TestExample]:
    """从目录加载所有测试文件"""
    examples = []
    
    for filepath in glob.glob(f"{directory}/**/*.py", recursive=True):
        with open(filepath, 'r') as f:
            code = f.read()
        
        # 从文件路径推断类型
        if 'unit' in filepath:
            test_type = 'unit'
        elif 'integration' in filepath:
            test_type = 'integration'
        else:
            test_type = 'other'
        
        examples.append(TestExample(
            filename=os.path.basename(filepath),
            code=code,
            description=f"测试文件: {filepath}",
            test_type=test_type
        ))
    
    return examples

# 使用
examples = load_tests_from_directory("./tests")
rag.add_test_examples(examples)
```

### 2. 增量添加新示例
```python
# 系统运行后，可以随时添加新的优质测试
new_example = TestExample(
    filename="test_new_feature.py",
    description="新功能测试",
    test_type="unit",
    code="新的测试代码..."
)

rag.add_test_examples([new_example])
```

### 3. 按测试类型过滤
```python
# 只检索单元测试示例
generated_code = rag.generate_test(
    requirement="测试数据验证逻辑",
    test_type="unit"  # 只检索unit类型的示例
)
```

### 4. 直接检索相似测试（不生成）
```python
# 只想看看有哪些相关的测试
similar = rag.retrieve_similar_tests(
    query="支付相关测试",
    n_results=3
)

for test in similar:
    print(test['metadata']['filename'])
    print(test['document'][:200])
    print("---")
```
