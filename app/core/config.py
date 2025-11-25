import os

class Settings:
    PROJECT_NAME: str = "Forte Anti-Fraud System"
    DATABASE_URL: str = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/fraud_db")

settings = Settings()