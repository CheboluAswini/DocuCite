# FastAPI Developer Guide

## Overview
FastAPI is a modern, high-performance web framework for building APIs with Python 3.8+ based on standard Python type hints. It is built on top of Starlette for the web parts and Pydantic for data validation.

## Dependency Injection
FastAPI provides a simple yet powerful Dependency Injection system using `Depends`. Dependencies can be functions, classes, or async generators.
- Use `Depends(get_db)` in path operation parameters to inject database sessions.
- Dependencies can be nested: a dependency function can itself declare `Depends(...)` parameters.
- FastAPI caches dependency results within a single request by default unless `use_cache=False` is specified.

## Request Validation with Pydantic
All request bodies are validated automatically using Pydantic `BaseModel` subclasses. If incoming JSON fails validation, FastAPI returns an HTTP `422 Unprocessable Entity` response detailing the exact field errors.

## Running with Uvicorn
To run a FastAPI application in development mode with auto-reload:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
For production, run multiple worker processes behind a reverse proxy or use `--workers 4`.
