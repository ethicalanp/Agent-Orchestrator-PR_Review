from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "agent-orchestrator"
    github_webhook_secret: str = ""
    github_token: str = ""
    database_url: str = ""
    groq_api_key: str = ""
    llm_model: str = ""


settings = Settings()