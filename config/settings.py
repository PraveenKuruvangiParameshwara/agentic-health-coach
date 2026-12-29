"""
MyOura - Application Configuration
Centralized settings using Pydantic BaseSettings
"""
from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache
from typing import Optional


class Settings(BaseSettings):
    # App
    app_name: str = "MyOura"
    app_env: str = "development"
    app_version: str = "1.0.0"
    app_port: int = 8000
    secret_key: str = "change-me-in-production"
    debug: bool = True

    # LLM
    openai_api_key: str = Field(default="", env="OPENAI_API_KEY")
    anthropic_api_key: str = Field(default="", env="ANTHROPIC_API_KEY")
    langsmith_api_key: str = Field(default="", env="LANGSMITH_API_KEY")
    langsmith_project: str = "myoura-health-platform"
    langchain_tracing_v2: bool = True

    # Primary LLM model
    primary_model: str = "gpt-4o"
    fast_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    # Databricks
    databricks_host: str = Field(default="", env="DATABRICKS_HOST")
    databricks_token: str = Field(default="", env="DATABRICKS_TOKEN")
    databricks_catalog: str = "myoura"
    databricks_schema: str = "health_data"
    databricks_http_path: str = Field(default="", env="DATABRICKS_HTTP_PATH")

    # AWS
    aws_access_key_id: str = Field(default="", env="AWS_ACCESS_KEY_ID")
    aws_secret_access_key: str = Field(default="", env="AWS_SECRET_ACCESS_KEY")
    aws_region: str = "us-east-1"
    aws_bedrock_model_id: str = "anthropic.claude-3-sonnet-20240229-v1:0"

    # Vector Store
    chroma_host: str = "localhost"
    chroma_port: int = 8001
    faiss_index_path: str = "./data/faiss_index"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # Monitoring
    posthog_api_key: str = Field(default="", env="POSTHOG_API_KEY")
    prometheus_port: int = 9090

    # Personalization Engine
    max_candidates: int = 500
    max_tool_iterations: int = 10
    retrieval_top_k: int = 20
    rerank_top_k: int = 5

    class Config:
        env_file = ".env"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
