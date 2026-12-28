"""
Web 服务处理模块（FastAPI + asyncio 版本）

将阻塞的同步 RAG 链路（LLM 调用、Embedding、Neo4j、Milvus）通过全局线程池
run_in_executor 卸载，避免阻塞 asyncio 事件循环；SSE 流式用「后台线程 + asyncio.Queue」
桥接同步生成器，实现异步流式输出。
"""

import asyncio
import json
import logging
from datetime import datetime
from functools import partial
from typing import Any, Dict

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from .concurrency import get_global_executor

logger = logging.getLogger(__name__)

# SSE 流结束哨兵
_STREAM_END = object()


class _StreamError:
    """流式过程中的异常封装，用于在事件循环与工作线程间传递错误。"""

    def __init__(self, message: str):
        self.message = message


class WebServiceHandler:
    """Web 服务处理器（FastAPI 版）"""

    def __init__(self, rag_system):
        self.rag_system = rag_system

    # ---------- 应用构建 ----------

    def setup_app(self):
        """构建并返回 FastAPI 应用。"""
        app = FastAPI(
            title="今天吃什么 - AI 美食推荐助手",
            version="2.0.0",
            description="基于图 RAG + 向量检索的智能烹饪问答服务（FastAPI + asyncio）",
        )

        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        self._setup_routes(app)
        return app

    def _setup_routes(self, app):
        """注册所有 API 路由。"""

        @app.get("/")
        async def root():
            return {
                "service": "今天吃什么 - AI 美食推荐助手",
                "docs": "/docs",
                "health": "/health",
            }

        @app.get("/health")
        async def health():
            return {
                "status": "healthy",
                "timestamp": str(datetime.now()),
                "service": "RAG System",
            }

        @app.get("/api/health")
        async def api_health():
            return {
                "status": "healthy",
                "timestamp": str(datetime.now()),
                "service": "RAG System",
            }

        @app.post("/api/chat")
        async def chat(request: Request):
            return await self._handle_chat_request(request)

        @app.post("/api/chat/stream")
        async def chat_stream(request: Request):
            return await self._handle_stream_request(request)

        @app.post("/api/recipes/recommendations")
        async def get_recommendations(request: Request):
            return await self._handle_recommendations_request(request)

        @app.get("/api/recipes/{recipe_id}")
        async def get_recipe_detail(recipe_id: str):
            return await self._handle_recipe_detail_request(recipe_id)

        @app.get("/api/stats")
        async def get_stats():
            return await self._handle_stats_request()

    # ---------- 工具方法 ----------

    async def _run_in_executor(self, func, *args, **kwargs):
        """把阻塞的同步调用卸载到全局线程池执行，不阻塞事件循环。"""
        loop = asyncio.get_running_loop()
        executor = get_global_executor()
        call = partial(func, *args, **kwargs)
        return await loop.run_in_executor(executor, call)

    @staticmethod
    def _sse(obj: Any) -> str:
        """把对象封装为 SSE data 帧。"""
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

    @staticmethod
    async def _parse_json(request: Request) -> Dict[str, Any]:
        """安全解析请求 JSON。"""
        try:
            return await request.json()
        except Exception:
            return {}

    # ---------- 同步业务方法（在线程池中执行） ----------

    def _run_full_rag(self, enhanced_query: str, original_query: str, session_id: str) -> str:
        """完整 RAG 流程：路由 -> 检索 -> 生成 -> 写缓存。"""
        cache_manager = self.rag_system.cache_manager
        documents, _ = self.rag_system.query_router.route_query(
            query=enhanced_query,
            top_k=self.rag_system.config.top_k,
        )
        response = self.rag_system.generation_module.generate_adaptive_answer(
            enhanced_query, documents
        )
        cache_manager.add_to_semantic_cache(original_query, response, session_id)
        cache_manager.add_to_context(session_id, original_query, response)
        return response

    # ---------- 请求处理 ----------

    async def _handle_chat_request(self, request):
        """普通聊天接口（非流式）。"""
        data = await self._parse_json(request)
        query = data.get("message", "")
        session_id = data.get("session_id", "")

        if not query:
            return JSONResponse({"error": "消息不能为空"}, status_code=400)

        cache_manager = self.rag_system.cache_manager

        # 1. 缓存检查（阻塞：Embedding 计算，卸载到线程池）
        cached_response = await self._run_in_executor(
            cache_manager.check_semantic_cache, query, session_id
        )
        if cached_response:
            cache_manager.add_to_context(session_id, query, cached_response)
            return {
                "response": cached_response,
                "query": query,
                "session_id": session_id,
                "timestamp": str(datetime.now()),
                "from_cache": True,
            }

        # 2. 上下文增强（纯字符串拼接，快速，同步执行）
        enhanced_query = cache_manager.get_context_for_query(session_id, query)

        # 3. 完整 RAG 流程（阻塞，卸载到线程池）
        response = await self._run_in_executor(
            self._run_full_rag, enhanced_query, query, session_id
        )

        return {
            "response": response,
            "query": query,
            "timestamp": str(datetime.now()),
        }

    async def _handle_stream_request(self, request):
        """流式聊天接口（SSE）。"""
        data = await self._parse_json(request)
        query = data.get("message", "")
        session_id = data.get("session_id", "")

        if not query:
            return JSONResponse({"error": "消息不能为空"}, status_code=400)

        return StreamingResponse(
            self._stream_chunks(query, session_id),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    async def _stream_chunks(self, query: str, session_id: str):
        """异步生成器：把同步 RAG + 流式生成桥接为 SSE 流。"""
        cache_manager = self.rag_system.cache_manager

        # 1. 缓存检查
        cached_response = await self._run_in_executor(
            cache_manager.check_semantic_cache, query, session_id
        )
        if cached_response:
            cache_manager.add_to_context(session_id, query, cached_response)
            chunk_size = 3
            for i in range(0, len(cached_response), chunk_size):
                chunk = cached_response[i:i + chunk_size]
                yield self._sse({"chunk": chunk, "from_cache": True})
                await asyncio.sleep(0.02)
            yield "data: [DONE]\n\n"
            return

        # 2. 缓存未命中：后台线程跑完整 RAG + 流式生成，通过队列回传
        enhanced_query = cache_manager.get_context_for_query(session_id, query)
        loop = asyncio.get_running_loop()
        executor = get_global_executor()
        queue: asyncio.Queue = asyncio.Queue()

        def producer():
            full_parts = []
            try:
                documents, _ = self.rag_system.query_router.route_query(
                    query=enhanced_query,
                    top_k=self.rag_system.config.top_k,
                )
                for chunk in self.rag_system.generation_module.generate_adaptive_answer_stream(
                    enhanced_query, documents
                ):
                    full_parts.append(chunk)
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
                full_response = "".join(full_parts)
                cache_manager.add_to_semantic_cache(query, full_response, session_id)
                cache_manager.add_to_context(session_id, query, full_response)
            except Exception as e:
                logger.error("Stream API错误: %s", e)
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    _StreamError(f"抱歉，处理您的问题时出现错误：{e}"),
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, _STREAM_END)

        executor.submit(producer)

        while True:
            item = await queue.get()
            if item is _STREAM_END:
                break
            if isinstance(item, _StreamError):
                yield self._sse({"chunk": item.message})
                continue
            yield self._sse({"chunk": item})

        yield "data: [DONE]\n\n"

    async def _handle_recommendations_request(self, request):
        """菜谱推荐接口。"""
        await self._parse_json(request)  # 解析但不依赖请求体
        recipes = await self._run_in_executor(
            self.rag_system.recipe_manager.get_random_recipes_with_images, 3
        )
        return {"success": True, "data": recipes, "message": "推荐获取成功"}

    async def _handle_recipe_detail_request(self, recipe_id: str):
        """菜谱详情接口。"""
        recipe = await self._run_in_executor(
            self.rag_system.recipe_manager.get_recipe_by_id, recipe_id
        )
        if recipe:
            return {"success": True, "data": recipe}
        return JSONResponse({"error": "菜谱不存在"}, status_code=404)

    async def _handle_stats_request(self):
        """系统统计接口。"""
        return {
            "cache_stats": self.rag_system.cache_manager.get_session_stats(),
            "route_stats": self.rag_system.query_router.get_route_statistics(),
            "system_info": {
                "timestamp": str(datetime.now()),
                "status": "running",
            },
        }
