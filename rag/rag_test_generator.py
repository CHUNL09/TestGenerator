"""
RAG-based Test Code Generator
使用向量检索增强生成来生成符合自定义测试框架的测试代码
"""

import os
from typing import List, Dict
from dataclasses import dataclass
import chromadb
from chromadb.config import Settings
from openai import OpenAI

@dataclass
class TestExample:
    """测试示例数据结构"""
    filename: str
    code: str
    description: str
    test_type: str  # unit, integration, e2e
    

class TestCodeRAG:
    """基于RAG的测试代码生成器"""
    
    def __init__(self, 
                 openai_api_key: str,
                 collection_name: str = "test_examples",
                 persist_directory: str = "./chroma_db"):
        """
        初始化RAG系统
        
        Args:
            openai_api_key: OpenAI API密钥
            collection_name: 向量数据库collection名称
            persist_directory: 数据持久化目录
        """
        self.client = OpenAI(api_key=openai_api_key)
        
        # 初始化ChromaDB
        self.chroma_client = chromadb.PersistentClient(path=persist_directory)
        
        # 创建或获取collection
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
    def add_test_examples(self, examples: List[TestExample]):
        """
        添加测试示例到向量数据库
        
        Args:
            examples: 测试示例列表
        """
        documents = []
        metadatas = []
        ids = []
        
        for idx, example in enumerate(examples):
            # 组合代码和描述作为文档
            doc_text = f"""
文件名: {example.filename}
描述: {example.description}
类型: {example.test_type}

代码:
{example.code}
"""
            documents.append(doc_text)
            metadatas.append({
                "filename": example.filename,
                "test_type": example.test_type,
                "description": example.description
            })
            ids.append(f"test_{idx}_{example.filename}")
        
        # 使用OpenAI生成embeddings并存储
        embeddings = self._get_embeddings(documents)
        
        self.collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"✅ 成功添加 {len(examples)} 个测试示例到向量数据库")
    
    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """使用OpenAI生成文本embeddings"""
        response = self.client.embeddings.create(
            model="text-embedding-3-small",  # 更便宜的embedding模型
            input=texts
        )
        return [item.embedding for item in response.data]
    
    def retrieve_similar_tests(self, 
                              query: str, 
                              n_results: int = 5,
                              test_type: str = None) -> List[Dict]:
        """
        检索相似的测试示例
        
        Args:
            query: 用户需求描述
            n_results: 返回结果数量
            test_type: 可选的测试类型过滤
            
        Returns:
            相似测试示例列表
        """
        # 生成查询的embedding
        query_embedding = self._get_embeddings([query])[0]
        
        # 构建where条件
        where = {"test_type": test_type} if test_type else None
        
        # 查询相似文档
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where
        )
        
        # 格式化返回结果
        similar_tests = []
        if results['documents'] and results['documents'][0]:
            for doc, metadata in zip(results['documents'][0], results['metadatas'][0]):
                similar_tests.append({
                    'document': doc,
                    'metadata': metadata
                })
        
        return similar_tests
    
    def generate_test(self, 
                     requirement: str,
                     test_type: str = None,
                     framework_guide: str = None,
                     model: str = "gpt-4o-mini") -> str:
        """
        生成测试代码
        
        Args:
            requirement: 测试需求描述
            test_type: 测试类型
            framework_guide: 测试框架使用指南
            model: 使用的OpenAI模型
            
        Returns:
            生成的测试代码
        """
        # 检索相关示例
        similar_tests = self.retrieve_similar_tests(
            query=requirement,
            n_results=5,
            test_type=test_type
        )
        
        if not similar_tests:
            print("⚠️  未找到相关示例，将使用基础框架指南生成")
        
        # 构建上下文
        context = self._build_context(similar_tests)
        
        # 构建prompt
        prompt = self._build_prompt(requirement, context, framework_guide)
        
        # 调用OpenAI生成
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "你是一个专业的测试工程师，擅长编写高质量的测试代码。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3  # 降低随机性，提高一致性
        )
        
        generated_code = response.choices[0].message.content
        
        return generated_code
    
    def _build_context(self, similar_tests: List[Dict]) -> str:
        """构建相似测试的上下文"""
        if not similar_tests:
            return ""
        
        context = "以下是相关的测试示例供参考：\n\n"
        for idx, test in enumerate(similar_tests, 1):
            context += f"### 示例 {idx}\n"
            context += test['document']
            context += "\n" + "="*80 + "\n\n"
        
        return context
    
    def _build_prompt(self, requirement: str, context: str, framework_guide: str) -> str:
        """构建完整的prompt"""
        prompt = ""
        
        # 添加框架指南
        if framework_guide:
            prompt += f"""
# 测试框架使用指南

{framework_guide}

"""
        
        # 添加检索到的示例
        if context:
            prompt += f"""
# 相关测试示例

{context}

"""
        
        # 添加用户需求
        prompt += f"""
# 测试需求

请根据上述框架指南和示例，为以下需求编写测试代码：

{requirement}

# 要求

1. 严格遵循框架的语法和规范
2. 参考示例的代码风格和结构
3. 包含必要的注释
4. 测试用例要完整且可执行
5. 只输出测试代码，不要包含其他解释

"""
        
        return prompt


# ============ 使用示例 ============

def main():
    """使用示例"""
    
    # 1. 初始化RAG系统
    api_key = os.getenv("OPENAI_API_KEY") or "your-api-key-here"
    rag = TestCodeRAG(openai_api_key=api_key)
    
    # 2. 准备测试示例（这里用示例数据，实际应该从你的代码库加载）
    test_examples = [
        TestExample(
            filename="test_user_login.py",
            description="测试用户登录功能",
            test_type="integration",
            code="""
from test_framework import TestSuite, test_case, assert_equals, mock_service

class UserLoginTest(TestSuite):
    
    def setup(self):
        self.user_service = mock_service('UserService')
        self.auth_service = mock_service('AuthService')
    
    @test_case("should_login_successfully_with_valid_credentials")
    def test_valid_login(self):
        # Arrange
        self.user_service.find_by_username.returns({
            'id': 1,
            'username': 'testuser',
            'password_hash': 'hashed_password'
        })
        self.auth_service.verify_password.returns(True)
        
        # Act
        result = self.login('testuser', 'correct_password')
        
        # Assert
        assert_equals(result.success, True)
        assert_equals(result.user_id, 1)
    
    @test_case("should_fail_login_with_invalid_password")
    def test_invalid_password(self):
        # Arrange
        self.user_service.find_by_username.returns({
            'id': 1,
            'username': 'testuser',
            'password_hash': 'hashed_password'
        })
        self.auth_service.verify_password.returns(False)
        
        # Act
        result = self.login('testuser', 'wrong_password')
        
        # Assert
        assert_equals(result.success, False)
        assert_equals(result.error, 'Invalid password')
"""
        ),
        TestExample(
            filename="test_product_search.py",
            description="测试产品搜索功能",
            test_type="integration",
            code="""
from test_framework import TestSuite, test_case, assert_equals, assert_contains

class ProductSearchTest(TestSuite):
    
    def setup(self):
        self.search_service = self.create_service('SearchService')
        self.test_data = self.load_fixture('products.json')
    
    @test_case("should_return_products_matching_keyword")
    def test_search_by_keyword(self):
        # Arrange
        keyword = "laptop"
        
        # Act
        results = self.search_service.search(keyword)
        
        # Assert
        assert_equals(len(results), 3)
        for product in results:
            assert_contains(product.name.lower(), keyword)
    
    @test_case("should_return_empty_list_for_no_matches")
    def test_no_matching_results(self):
        # Arrange
        keyword = "nonexistent_product_xyz"
        
        # Act
        results = self.search_service.search(keyword)
        
        # Assert
        assert_equals(len(results), 0)
"""
        ),
        TestExample(
            filename="test_order_creation.py",
            description="测试订单创建",
            test_type="unit",
            code="""
from test_framework import TestSuite, test_case, assert_equals, assert_raises

class OrderCreationTest(TestSuite):
    
    @test_case("should_create_order_with_valid_items")
    def test_create_valid_order(self):
        # Arrange
        items = [
            {'product_id': 1, 'quantity': 2},
            {'product_id': 2, 'quantity': 1}
        ]
        
        # Act
        order = Order.create(user_id=123, items=items)
        
        # Assert
        assert_equals(order.user_id, 123)
        assert_equals(len(order.items), 2)
        assert_equals(order.status, 'pending')
    
    @test_case("should_raise_error_for_empty_items")
    def test_empty_items_error(self):
        # Arrange & Act & Assert
        with assert_raises(ValueError, "Order must contain at least one item"):
            Order.create(user_id=123, items=[])
"""
        )
    ]
    
    # 3. 添加示例到向量数据库（只需要执行一次）
    print("正在添加测试示例到向量数据库...")
    rag.add_test_examples(test_examples)
    
    # 4. 定义框架使用指南
    framework_guide = """
我们使用自定义的测试框架，基本规范如下：

## 基本结构
- 测试类继承自 TestSuite
- 使用 @test_case("描述") 装饰器标记测试方法
- 测试方法名使用 test_ 前缀

## 生命周期方法
- setup(): 在每个测试前执行
- teardown(): 在每个测试后执行

## 断言方法
- assert_equals(expected, actual): 判断相等
- assert_true(condition): 判断为真
- assert_false(condition): 判断为假
- assert_contains(container, item): 判断包含
- assert_raises(exception_type, message): 判断抛出异常

## Mock功能
- mock_service(service_name): 创建service mock
- create_service(service_name): 创建真实service实例
- load_fixture(filename): 加载测试数据

## 命名规范
- 测试方法: test_[功能]_[场景]
- 测试描述: should_[预期行为]_[条件]
"""
    
    # 5. 生成新的测试代码
    print("\n" + "="*80)
    print("正在生成测试代码...")
    print("="*80 + "\n")
    
    requirement = """
为支付功能编写测试，需要覆盖以下场景：
1. 用户余额充足时支付成功
2. 用户余额不足时支付失败
3. 支付金额为0时抛出异常
"""
    
    generated_code = rag.generate_test(
        requirement=requirement,
        test_type="integration",
        framework_guide=framework_guide,
        model="gpt-4o-mini"  # 或使用 gpt-4 获得更好效果
    )
    
    print("生成的测试代码：\n")
    print(generated_code)
    
    # 6. 保存生成的代码
    output_file = "/home/claude/generated_test.py"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(generated_code)
    print(f"\n✅ 测试代码已保存到: {output_file}")


if __name__ == "__main__":
    main()
