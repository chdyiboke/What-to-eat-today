"""
全局线程池管理模块

提供进程级共享的 ThreadPoolExecutor 单例，用于：
1. 替代「每请求新建线程池」的开销（Web 层缓存检查 / 查询预处理）。
2. 统一检索模块内部的并行检索线程池。
3. 在 FastAPI async 路由中，通过 run_in_executor 把阻塞的同步 I/O
   （LLM 调用、Embedding、Neo4j、Milvus）从事件循环中卸载，避免阻塞事件循环。

worker 数量可通过环境变量 RAG_WORKER_THREADS 配置（默认 16）。
"""

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

logger = logging.getLogger(__name__)

_global_executor: Optional[ThreadPoolExecutor] = None


def get_global_executor(max_workers: Optional[int] = None) -> ThreadPoolExecutor:
    """获取（或懒初始化）进程级共享线程池。

    Args:
        max_workers: 线程池大小；为 None 时读环境变量 RAG_WORKER_THREADS（默认 16）。

    Returns:
        全局 ThreadPoolExecutor 实例。
    """
    global _global_executor
    if _global_executor is None:
        if max_workers is None:
            max_workers = int(os.getenv("RAG_WORKER_THREADS", "16"))
        logger.info("初始化全局线程池，max_workers=%s", max_workers)
        _global_executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="rag-worker",
        )
    return _global_executor


def shutdown_global_executor() -> None:
    """关闭全局线程池（进程退出 / 清理资源时调用）。"""
    global _global_executor
    if _global_executor is not None:
        logger.info("关闭全局线程池...")
        _global_executor.shutdown(wait=True)
        _global_executor = None
