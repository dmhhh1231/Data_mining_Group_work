
import os
import re
import csv
import json
import time
import ssl
import getpass
import unicodedata
from pathlib import Path

from openai import (
    OpenAI,
    APIConnectionError,
    APITimeoutError,
    APIStatusError
)


# =====================================================
# 1. API及生成参数配置
# =====================================================

API_KEY = os.getenv("DEEPSEEK_API_KEY") or getpass.getpass(
    "请输入 DeepSeek API Key："
)

API_KEY = API_KEY.strip()

if not API_KEY:
    raise ValueError("请提供有效的 DeepSeek API Key")

BASE_URL = "https://api.deepseek.com"

MODEL = "deepseek-flash"

OUTPUT_DIR = Path("synthetic_data")

# 每个经济领域生成16对新闻，即16篇正例和16篇反例
PAIRS_PER_TOPIC = 16

# 每次API请求生成4对新闻，即8篇
BATCH_SIZE = 4

# 最大尝试次数
MAX_RETRIES = 5

# API请求超时时间（秒）
TIMEOUT = 240

# 最大输出Token数量
MAX_TOKENS = 24000


# =====================================================
# 2. 初始化DeepSeek官方API客户端
# =====================================================

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=TIMEOUT,

    # 禁用SDK内部重试，统一由后续程序控制
    max_retries=0
)


# =====================================================
# 3. 定义论文中的八个经济领域及细分情景
# =====================================================

TOPICS = {
    "整体经济状况": [
        "综合经济活动",
        "国内需求",
        "区域经济景气",
        "工业与服务业发展",
        "经济周期变化",
        "综合经济先行指标",
        "生产与销售情况",
        "企业与居民信心",
        "产业链运行情况",
        "经济结构变化",
        "服务业发展",
        "实体经济活力",
        "区域经济发展差异",
        "内需与外需互动",
        "综合经济景气调查",
        "经济增长动力"
    ],

    "金融市场": [
        "股票市场整体走势",
        "蓝筹股与上市公司业绩",
        "中小盘股票表现",
        "国债市场",
        "企业债券与信用利差",
        "银行融资环境",
        "银行与金融机构经营",
        "汇率与资本流动",
        "黄金与避险需求",
        "能源及大宗商品市场",
        "金融市场波动与风险偏好",
        "金融监管政策",
        "企业融资与证券发行",
        "资产管理与基金市场",
        "金融市场流动性",
        "利率变化与资产估值"
    ],

    "劳动力市场": [
        "失业率变化",
        "招聘岗位数量",
        "制造业就业",
        "服务业就业",
        "青年就业",
        "工资与实际收入",
        "就业稳定性",
        "劳动工时变化",
        "企业招聘计划",
        "企业裁员与再就业",
        "职业技能需求",
        "区域就业市场",
        "劳动参与率",
        "就业岗位匹配",
        "劳动力流动",
        "就业市场景气调查"
    ],

    "房地产市场": [
        "住宅成交情况",
        "新房销售",
        "二手房市场",
        "住宅建设投资",
        "商业地产市场",
        "办公楼租赁市场",
        "房地产开发融资",
        "住房按揭贷款",
        "房地产企业现金流",
        "住房库存与去化",
        "建筑行业订单",
        "住房租赁市场",
        "区域房地产市场",
        "土地开发与投资",
        "房地产政策影响",
        "房地产市场景气调查"
    ],

    "国际贸易": [
        "整体进出口表现",
        "制造业出口订单",
        "机械设备贸易",
        "精密仪器出口",
        "国际服务贸易",
        "主要贸易伙伴需求",
        "关税与贸易壁垒",
        "国际物流运输",
        "汇率对出口的影响",
        "国际供应链运行",
        "进口中间品与生产成本",
        "跨境电子商务",
        "出口市场多元化",
        "国际贸易融资",
        "国际订单交付",
        "外贸企业景气调查"
    ],

    "居民消费": [
        "社会消费品零售",
        "消费者信心",
        "耐用消费品需求",
        "日常消费品需求",
        "餐饮与休闲消费",
        "旅游消费",
        "线上消费",
        "家庭可支配收入",
        "居民实际购买力",
        "居民储蓄与消费倾向",
        "汽车消费",
        "住房相关消费",
        "家庭服务消费",
        "零售库存与促销",
        "区域消费市场",
        "居民消费计划调查"
    ],

    "企业经营": [
        "企业营业收入与利润",
        "企业新增订单",
        "企业资本支出",
        "企业现金流",
        "中小企业经营",
        "大型企业经营",
        "企业生产成本",
        "产能利用率",
        "库存与生产安排",
        "企业设备投资",
        "企业融资环境",
        "企业应收账款",
        "创业与企业退出",
        "企业研发投入",
        "企业未来经营计划",
        "企业经营景气调查"
    ],

    "宏观经济前景": [
        "GDP增长预测",
        "未来季度经济预测",
        "财政政策影响",
        "货币政策传导",
        "通胀与实际经济增长",
        "经济复苏持续性",
        "经济衰退风险",
        "潜在经济增长与生产率",
        "未来投资预测",
        "未来消费预测",
        "国际经济环境预测",
        "经济先行指标预测",
        "研究机构经济预测修正",
        "经济政策不确定性",
        "金融条件与经济增长",
        "宏观经济情景评估"
    ]
}


# =====================================================
# 4. 创建生成任务
# =====================================================

def create_tasks():
    """
    为128对正负样本分配固定序号。

    相同序号的正负新闻具有相同的经济领域和细分情景。
    """

    tasks = []
    article_id = 1

    for topic, scenarios in TOPICS.items():

        assert len(scenarios) == PAIRS_PER_TOPIC

        for scenario in scenarios:

            tasks.append({
                "id": article_id,
                "topic": topic,
                "scenario": scenario
            })

            article_id += 1

    assert len(tasks) == 128

    return tasks


# =====================================================
# 5. 构造合成新闻生成Prompt
# =====================================================

def build_prompt(batch):

    topic = batch[0]["topic"]

    scenario_text = "\n".join(
        f"序号 {item['id']}：{item['scenario']}"
        for item in batch
    )

    example = {
        "pairs": [
            {
                "id": batch[0]["id"],
                "positive": {
                    "title": "正面新闻标题",
                    "content": "正面新闻完整正文"
                },
                "negative": {
                    "title": "负面新闻标题",
                    "content": "负面新闻完整正文"
                }
            }
        ]
    }

    prompt = f"""
你是一名专业财经新闻撰稿人。

我正在进行一项基于大语言模型和文本嵌入技术的经济前景研究，
需要生成带有明确经济情绪标签的合成中文财经新闻，
用于训练经济前景分类模型。

研究对象：中国经济。
当前经济领域：{topic}。

请根据以下指定序号和经济情景生成合成新闻：

{scenario_text}

每个序号分别生成：

1. 一篇具有明确乐观经济前景的正面新闻。
2. 一篇具有明确悲观经济前景的负面新闻。

本次共生成 {len(batch)} 篇正面新闻，
以及 {len(batch)} 篇负面新闻。

具体写作要求：

一、文章长度
每篇新闻必须包含标题和完整正文，
正文长度约为300—400个汉字。

二、新闻写作风格
采用真实、客观、专业的中文财经新闻写作风格。
文章应包含经济事件背景、经济数据、原因分析，
以及对当前或未来经济发展的判断。
不要采用简单的情绪描述或评论式写作。

三、经济情绪倾向
正面新闻应体现经济活动改善、需求增长、
企业经营好转或未来经济增长前景增强。

负面新闻应体现经济活动减弱、需求下降、
企业经营恶化或未来经济增长面临压力。

经济前景的正负倾向必须明确，但不能过分夸张。

四、内容多样性
每篇新闻采用不同的虚构经济事件、数字、句式和表达方式，
避免重复使用相同的新闻模板。

同一个序号的正负样本应具有相同的经济主题和细分情景，
但必须是两篇独立完整的新闻，
而不是简单替换“增长”和“下降”等词汇。

五、经济专业性
使用适当的经济学术语，结合定量数据与定性分析。
例如增长率、失业率、订单数量、投资规模、价格变化等。
注意经济变量升降的具体含义及其上下文。
所有新闻事件和统计数据均为研究用途的虚构内容，
不得将它们作为真实新闻或真实统计数据引用。
不得虚构真实人物的实际引语。

六、避免标签泄露
不要在新闻标题和正文中出现“正面样本”“负面样本”
“合成训练数据”“AI生成”等与分类任务有关的说明。
这些信息将由外部程序单独保存。

七、输出格式
必须严格返回合法JSON对象。
不要返回Markdown代码块，不要返回任何额外解释。
pairs数组必须包含 {len(batch)} 个对象。
每个指定序号必须恰好出现一次。

输出结构示例：

{json.dumps(example, ensure_ascii=False, indent=2)}
"""

    return prompt


# =====================================================
# 6. 使用DeepSeek官方SDK调用API
# =====================================================

def call_deepseek(prompt):
    """
    按照DeepSeek官方API文档，
    使用OpenAI SDK生成结构化JSON新闻数据。
    """

    response = client.chat.completions.create(

        model=MODEL,

        messages=[
            {
                "role": "system",
                "content": (
                    "你是一名专业财经新闻编辑，"
                    "擅长经济分析和中文财经新闻写作。"
                    "严格按照用户要求生成虚构新闻，"
                    "只返回合法的JSON对象。"
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],

        # 关闭思考模式，降低生成耗时
        extra_body={
            "thinking": {
                "type": "disabled"
            }
        },

        # 启用DeepSeek JSON Output
        response_format={
            "type": "json_object"
        },

        max_tokens=MAX_TOKENS,

        stream=False
    )

    # 检查API是否返回有效结果
    if not response.choices:

        raise ValueError(
            "DeepSeek未返回有效choices"
        )

    choice = response.choices[0]

    # 检查模型是否完整生成
    if choice.finish_reason != "stop":

        raise ValueError(
            f"模型输出未完整结束：{choice.finish_reason}"
        )

    # 获取模型生成的文本
    content = choice.message.content

    if not content or not content.strip():

        raise ValueError(
            "DeepSeek返回了空内容"
        )

    # 输出Token使用情况
    if response.usage is not None:

        print(
            f"Token消耗："
            f"输入 {response.usage.prompt_tokens:,}，"
            f"输出 {response.usage.completion_tokens:,}，"
            f"合计 {response.usage.total_tokens:,}"
        )

    # 将JSON字符串转换为Python字典
    return json.loads(content)


# =====================================================
# 7. SSL证书错误识别
# =====================================================

def is_ssl_error(error):
    """
    检查API异常及其底层异常链，
    判断是否存在SSL证书校验问题。
    """

    visited = set()

    current_error = error

    while current_error is not None:

        if id(current_error) in visited:
            break

        visited.add(id(current_error))

        if isinstance(
            current_error,
            ssl.SSLCertVerificationError
        ):
            return True

        message = str(current_error).lower()

        if (
            "certificate_verify_failed" in message
            or "certificate verify failed" in message
            or "self-signed certificate" in message
        ):
            return True

        current_error = (
            current_error.__cause__
            or current_error.__context__
        )

    return False


# =====================================================
# 8. 合成新闻质量与格式检查
# =====================================================

def normalize_text(text):

    text = unicodedata.normalize(
        "NFKC",
        text
    ).casefold()

    return re.sub(r"[^\w]", "", text)


def validate_article(article):

    if not isinstance(article, dict):

        raise ValueError(
            "新闻记录必须为JSON对象"
        )

    title = article.get("title", "")
    content = article.get("content", "")

    if not isinstance(title, str) or not isinstance(content, str):

        raise ValueError(
            "标题和正文必须为字符串"
        )

    title = title.strip()
    content = content.strip()

    if not title or not content:

        raise ValueError(
            "新闻缺少标题或正文"
        )

    chinese_chars = re.findall(
        r"[\u3400-\u4dbf\u4e00-\u9fff]",
        content
    )

    # 目标篇幅为300—400字，允许一定的生成误差
    if not 200 <= len(chinese_chars) <= 600:

        raise ValueError(
            f"正文篇幅不符合要求："
            f"{len(chinese_chars)}个汉字"
        )

    return {
        "title": title,
        "content": content
    }


def validate_batch(result, batch, existing_data):

    if not isinstance(result, dict):

        raise ValueError(
            "API响应必须为JSON对象"
        )

    pairs = result.get("pairs")

    if not isinstance(pairs, list):

        raise ValueError(
            "API响应中缺少pairs字段"
        )

    if len(pairs) != len(batch):

        raise ValueError(
            f"需要{len(batch)}对新闻，"
            f"实际生成{len(pairs)}对"
        )

    expected_tasks = {
        item["id"]: item
        for item in batch
    }

    seen_ids = set()

    seen_titles = {
        normalize_text(item["title"])
        for item in existing_data
    }

    seen_contents = {
        normalize_text(item["content"])
        for item in existing_data
    }

    positive_data = []
    negative_data = []

    for pair in pairs:

        if not isinstance(pair, dict):

            raise ValueError(
                "新闻配对记录必须为JSON对象"
            )

        article_id = pair.get("id")

        if type(article_id) is not int:

            raise ValueError(
                "新闻序号必须为整数"
            )

        if article_id not in expected_tasks:

            raise ValueError(
                f"出现错误序号：{article_id}"
            )

        if article_id in seen_ids:

            raise ValueError(
                f"出现重复序号：{article_id}"
            )

        seen_ids.add(article_id)

        task = expected_tasks[article_id]

        positive_article = validate_article(
            pair.get("positive")
        )

        negative_article = validate_article(
            pair.get("negative")
        )

        for article in [
            positive_article,
            negative_article
        ]:

            title = normalize_text(
                article["title"]
            )

            content = normalize_text(
                article["content"]
            )

            if title in seen_titles:

                raise ValueError(
                    "检测到重复新闻标题"
                )

            if content in seen_contents:

                raise ValueError(
                    "检测到重复新闻正文"
                )

            seen_titles.add(title)
            seen_contents.add(content)

        # 正面样本标签为1，由程序统一赋值
        positive_data.append({
            "id": article_id,
            "topic": task["topic"],
            "scenario": task["scenario"],
            "title": positive_article["title"],
            "content": positive_article["content"],
            "label": 1,
            "is_synthetic": True
        })

        # 负面样本标签为0，由程序统一赋值
        negative_data.append({
            "id": article_id,
            "topic": task["topic"],
            "scenario": task["scenario"],
            "title": negative_article["title"],
            "content": negative_article["content"],
            "label": 0,
            "is_synthetic": True
        })

    if seen_ids != set(expected_tasks):

        raise ValueError(
            "部分指定序号未生成"
        )

    return positive_data, negative_data


# =====================================================
# 9. 批量生成，失败时自动重试
# =====================================================

def generate_batch(batch, existing_data):

    prompt = build_prompt(batch)

    last_error = ""

    # 仅记录生成质量问题，用于下一次Prompt反馈
    validation_feedback = ""

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            current_prompt = prompt

            if validation_feedback:

                current_prompt += (
                    f"\n上一次生成结果存在以下问题："
                    f"{validation_feedback}。"
                    "\n请严格按照要求修正后重新生成。"
                )

            request_start_time = time.time()

            # 调用DeepSeek官方API
            result = call_deepseek(current_prompt)

            # 检查生成结果
            positive_batch, negative_batch = validate_batch(
                result,
                batch,
                existing_data
            )

            request_elapsed_time = (
                time.time() - request_start_time
            )

            print(
                f"本批次生成成功，"
                f"耗时 {request_elapsed_time:.2f} 秒"
            )

            return positive_batch, negative_batch

        # -------------------------------------------------
        # HTTP状态错误
        # -------------------------------------------------

        except APIStatusError as e:

            status_code = e.status_code

            if status_code == 400:

                raise RuntimeError(
                    f"API请求参数错误：{e}"
                ) from e

            if status_code == 401:

                raise RuntimeError(
                    "API身份验证失败，"
                    "请检查DeepSeek API Key是否正确。"
                ) from e

            if status_code == 402:

                raise RuntimeError(
                    "DeepSeek API账户余额不足，"
                    "请充值后重新运行。"
                ) from e

            if status_code == 403:

                raise RuntimeError(
                    "API访问权限不足。"
                ) from e

            if status_code == 404:

                raise RuntimeError(
                    "API接口或模型不存在，"
                    "请检查BASE_URL和MODEL。"
                ) from e

            if status_code == 422:

                raise RuntimeError(
                    f"API请求格式或参数无效：{e}"
                ) from e

            # 仅对临时错误进行重试
            if (
                status_code not in (408, 409, 429)
                and not 500 <= status_code <= 599
            ):

                raise RuntimeError(
                    f"API请求失败，"
                    f"HTTP状态码：{status_code}\n{e}"
                ) from e

            last_error = (
                f"API HTTP {status_code}：{e}"
            )

        # -------------------------------------------------
        # API请求超时
        # -------------------------------------------------

        except APITimeoutError as e:

            last_error = (
                f"API请求超时：{e}"
            )

        # -------------------------------------------------
        # 网络连接异常及SSL证书错误
        # -------------------------------------------------

        except APIConnectionError as e:

            if is_ssl_error(e):

                raise RuntimeError(
                    "SSL证书验证失败。\n"
                    "请检查系统根证书、VPN或HTTPS代理配置。\n"
                    "程序不会自动关闭SSL证书校验，"
                    "也不会重复尝试相同的证书错误。"
                ) from e

            last_error = (
                f"API网络连接失败：{e}"
            )

        # -------------------------------------------------
        # JSON解析及新闻质量检查错误
        # -------------------------------------------------

        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError
        ) as e:

            last_error = str(e)

            validation_feedback = last_error

        # -------------------------------------------------
        # 失败日志
        # -------------------------------------------------

        print(
            f"第 {attempt}/{MAX_RETRIES} 次生成失败："
            f"{last_error}"
        )

        # -------------------------------------------------
        # 指数退避重试
        # -------------------------------------------------

        if attempt < MAX_RETRIES:

            wait_time = min(
                60,
                2 ** attempt
            )

            print(
                f"等待 {wait_time} 秒后重试……"
            )

            time.sleep(wait_time)

    raise RuntimeError(
        f"达到最大重试次数，程序终止。\n"
        f"最后一次错误：{last_error}"
    )


# =====================================================
# 10. 最终数据检查
# =====================================================

def final_check(positive_data, negative_data):

    # 按序号排序
    positive_data.sort(
        key=lambda item: item["id"]
    )

    negative_data.sort(
        key=lambda item: item["id"]
    )

    # 检查样本数量
    assert len(positive_data) == 128, "正例数量错误"
    assert len(negative_data) == 128, "反例数量错误"

    # 检查序号是否连续且严格对应
    expected_ids = list(range(1, 129))

    assert [
        item["id"] for item in positive_data
    ] == expected_ids, "正例序号错误"

    assert [
        item["id"] for item in negative_data
    ] == expected_ids, "反例序号错误"

    # 检查每一对新闻的主题、情景和标签
    for pos, neg in zip(
        positive_data,
        negative_data
    ):

        assert pos["id"] == neg["id"]
        assert pos["topic"] == neg["topic"]
        assert pos["scenario"] == neg["scenario"]

        assert pos["label"] == 1
        assert neg["label"] == 0

    # 检查每个经济领域的正负样本数量
    for topic in TOPICS:

        pos_count = sum(
            item["topic"] == topic
            for item in positive_data
        )

        neg_count = sum(
            item["topic"] == topic
            for item in negative_data
        )

        assert pos_count == 16
        assert neg_count == 16

    print("\n全部数据检查通过！")


# =====================================================
# 11. 保存正负样本至两个CSV文件
# =====================================================

def save_data(positive_data, negative_data):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "id",
        "topic",
        "scenario",
        "title",
        "content",
        "label",
        "is_synthetic"
    ]

    positive_path = (
        OUTPUT_DIR / "positive_news.csv"
    )

    negative_path = (
        OUTPUT_DIR / "negative_news.csv"
    )

    # 保存正面新闻
    with open(
        positive_path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(
            positive_data
        )

    # 保存负面新闻
    with open(
        negative_path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(
            negative_data
        )

    print(
        f"正面新闻已保存：{positive_path}"
    )

    print(
        f"负面新闻已保存：{negative_path}"
    )


# =====================================================
# 12. 主程序
# =====================================================

def main():

    if not API_KEY.strip():

        raise ValueError(
            "请配置DeepSeek API Key"
        )

    # 防止覆盖此前生成的训练数据
    for filename in [
        "positive_news.csv",
        "negative_news.csv"
    ]:

        if (OUTPUT_DIR / filename).exists():

            raise FileExistsError(
                f"{OUTPUT_DIR / filename} 已存在，"
                "请修改输出目录或移走原文件后重新运行。"
            )

    tasks = create_tasks()

    positive_data = []
    negative_data = []

    start_time = time.time()

    print("=" * 60)
    print("开始生成中文合成财经新闻")
    print(f"API接口：{BASE_URL}")
    print(f"使用模型：{MODEL}")
    print("经济领域：8")
    print("正面样本：128")
    print("负面样本：128")
    print("总样本量：256")
    print(f"每批新闻数量：{BATCH_SIZE * 2}")
    print(f"最大尝试次数：{MAX_RETRIES}")
    print("=" * 60)

    # 按经济领域生成
    for topic in TOPICS:

        topic_tasks = [
            item for item in tasks
            if item["topic"] == topic
        ]

        print(
            f"\n正在处理经济领域：{topic}"
        )

        # 每次请求生成4对新闻
        for start in range(
            0,
            len(topic_tasks),
            BATCH_SIZE
        ):

            batch = topic_tasks[
                start:start + BATCH_SIZE
            ]

            print(
                f"正在生成序号 "
                f"{batch[0]['id']:03d}—"
                f"{batch[-1]['id']:03d}"
            )

            positive_batch, negative_batch = generate_batch(
                batch=batch,
                existing_data=positive_data + negative_data
            )

            positive_data.extend(
                positive_batch
            )

            negative_data.extend(
                negative_batch
            )

            total = (
                len(positive_data)
                + len(negative_data)
            )

            progress = total / 256 * 100

            print(
                f"生成进度：{total}/256，"
                f"正例：{len(positive_data)}/128，"
                f"反例：{len(negative_data)}/128，"
                f"完成率：{progress:.2f}%"
            )

    # 全部生成成功后统一检查
    final_check(
        positive_data,
        negative_data
    )

    # 一次性保存，不创建断点文件或中间数据文件
    save_data(
        positive_data,
        negative_data
    )

    elapsed_time = (
        time.time() - start_time
    )

    print("\n" + "=" * 60)
    print("全部合成新闻生成完成！")
    print(f"使用模型：{MODEL}")
    print(f"正面新闻数量：{len(positive_data)}")
    print(f"负面新闻数量：{len(negative_data)}")
    print(f"总新闻数量：{len(positive_data) + len(negative_data)}")
    print(f"总耗时：{elapsed_time / 60:.2f} 分钟")
    print(f"输出目录：{OUTPUT_DIR.resolve()}")
    print("=" * 60)


# =====================================================
# 13. 执行程序
# =====================================================

if __name__ == "__main__":

    main()