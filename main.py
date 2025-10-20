from typing import Dict, List, Any
import logging
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field

from transformers import AutoTokenizer

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

# 导入本地模型配置
from llm_config import get_llm

# 模型路径（请确保此路径正确）
MODEL_PATH = r"D:\LLM\models\Qwen3-0.6B"

# 加载tokenizer用于格式验证
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    logger.info("Tokenizer加载成功")
except Exception as e:
    logger.error(f"Tokenizer加载失败：{str(e)}", exc_info=True)
    tokenizer = None


# 1. 对话状态类
class ChatState(BaseModel):
    """存储对话状态的模型类"""
    messages: List[Dict[str, str]] = Field(default_factory=list)  # 对话历史
    ai_reply: str = Field(default="")  # AI最新回复


# 2. 核心节点函数
def llm_node(state: ChatState) -> Dict[str, Any]:
    """调用本地模型生成回复的节点函数"""
    # 确保即使出错也有默认回复
    error_default = "抱歉，处理请求时发生错误"

    try:
        # 检查状态合法性
        if not isinstance(state.messages, list):
            raise ValueError(f"对话历史格式错误，预期列表，实际为{type(state.messages)}")

        logger.info("开始加载本地模型...")
        llm = get_llm(
            model_path=MODEL_PATH,
            device="cpu"  # 如需使用GPU，改为"cuda"
        )
        logger.info("模型加载成功")

        # 验证并格式化消息
        if tokenizer:
            try:
                formatted_prompt = tokenizer.apply_chat_template(
                    state.messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                logger.info(f"格式化后的提示（前100字符）：{formatted_prompt[:100]}...")
            except Exception as e:
                logger.warning(f"消息格式化警告：{str(e)}，继续尝试生成")

        # 流式生成回复
        full_reply = ""
        logger.info("开始生成回复...")
        for i, chunk in enumerate(llm.generate_stream(
                messages=state.messages,
                max_new_tokens=300,
                temperature=0.1,  # 控制随机性，0.7为适中值
        )):
            full_reply += chunk
            # 每生成5个片段更新一次日志
            if i % 5 == 0 and i > 0:
                logger.info(f"回复生成中，当前长度：{len(full_reply)}字符")

        if not full_reply:
            logger.warning("模型未生成任何回复")
            full_reply = "抱歉，未能生成有效回复"

        # 返回更新后的状态
        return {
            "messages": state.messages + [{"role": "ai", "content": full_reply}],
            "ai_reply": full_reply
        }

    except Exception as e:
        error_msg = f"{error_default}：{str(e)}"
        logger.error(f"节点处理失败：{error_msg}", exc_info=True)
        # 确保错误情况下也返回有效状态
        return {"ai_reply": error_msg}


# 3. 构建对话图
def build_chat_graph():
    """构建单节点对话图"""
    try:
        logger.info("开始构建对话图...")
        builder = StateGraph(ChatState)
        builder.add_node("llm_generator", llm_node)  # 添加节点
        builder.set_entry_point("llm_generator")  # 设置入口
        builder.add_edge("llm_generator", END)  # 设置出口
        graph = builder.compile()
        logger.info("对话图构建完成")
        return graph
    except Exception as e:
        logger.error(f"对话图构建失败：{str(e)}", exc_info=True)
        raise  # 抛出错误，让主程序捕获


# 主程序
if __name__ == '__main__':
    try:
        # 构建对话图
        chat_graph = build_chat_graph()

        # 初始对话状态（仅含 system 设定）
        state: Dict[str, Any] = {
            "messages": [
                {
                    "role": "system",
                    "content": "你是一个友好的智能助手，仅用中文回答问题，语气自然简洁。/no_think"
                }
            ],
            "ai_reply": ""
        }

        print("已启动终端对话。")
        print("输入你的问题后回车。命令：/exit 退出，/reset 清空上下文，/history 查看对话历史。")
        while True:
            try:
                user_input = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n收到退出信号，已结束。")
                break

            if not user_input:
                continue

            # 命令处理
            if user_input.lower() in ("/exit", ":q", "exit", "quit"):
                print("已退出。")
                break
            if user_input.lower() in ("/reset", "reset"):
                state["messages"] = [m for m in state["messages"] if m.get("role") == "system"]
                state["ai_reply"] = ""
                print("上下文已清空。")
                continue
            if user_input.lower() in ("/history", "history"):
                print("\n===== 对话历史 =====")
                for msg in state["messages"]:
                    print(f"{msg['role']}: {msg['content']}")
                continue

            # 加入用户消息
            state["messages"].append({"role": "user", "content": user_input})

            logger.info("开始调用对话图以生成回复...")
            final_state = chat_graph.invoke(state)

            # 兼容字典或模型对象
            if isinstance(final_state, dict):
                ai_reply = final_state.get("ai_reply", "无法获取回复")
                messages = final_state.get("messages", state["messages"])
            else:
                ai_reply = getattr(final_state, "ai_reply", "无法获取回复")
                messages = getattr(final_state, "messages", state["messages"])

            # 打印回复
            print("\nAI:", ai_reply)

            # 持久化更新当前状态
            state["ai_reply"] = ai_reply
            state["messages"] = messages

    except Exception as e:
        logger.critical(f"程序运行失败：{str(e)}", exc_info=True)
        print(f"\n程序出错：{str(e)}")