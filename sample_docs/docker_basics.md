# Docker Containerization Basics

## Images vs. Containers
A Docker **image** is an immutable, read-only template containing application code, runtime, libraries, and environment variables. A Docker **container** is a runnable instance of an image.

## Dockerfile Best Practices
- **Use multi-stage builds** to keep final image sizes small by separating build dependencies from runtime artifacts.
- **Order instructions from least to most frequently changing** (e.g., copy `requirements.txt` and run `pip install` before copying application source code) to maximize layer caching.
- **Run as a non-root user** using the `USER` instruction for better container security.

## Common Commands
- Build an image: `docker build -t myapp:latest .`
- Run a container in detached mode with port mapping: `docker run -d -p 8000:8000 --name myapp_c myapp:latest`
- View container logs: `docker logs -f myapp_c`
- Stop and remove a container: `docker stop myapp_c && docker rm myapp_c`

## Docker Compose
Docker Compose uses a `compose.yaml` (or `docker-compose.yml`) file to define and run multi-container applications. Use `docker compose up -d` to start all services and `docker compose down` to stop and remove them.
