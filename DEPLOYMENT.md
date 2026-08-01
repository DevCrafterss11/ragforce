# RAGForge 部署说明

## 本地一体化运行

项目根目录执行 `docker compose up --build`，浏览器打开 `http://localhost:3000`。数据、上传原件和模型缓存都保存在宿主机 `data/` 下。

## 前端 Sites + 独立后端

Cloudflare Sites 只托管前端，Python、SQLite、OCR、Whisper 和本地模型必须运行在独立服务器或容器平台：

1. 使用根目录 `Dockerfile` 部署后端，并持久挂载 `/app/data`。
2. 在后端前配置 HTTPS 域名，例如 `https://rag-api.example.com`。
3. 将 `RAGFORGE_CORS_ORIGINS` 设置为实际前端域名。
4. 将前端 `NEXT_PUBLIC_RAGFORGE_API` 设置为该 HTTPS 后端地址后重新构建；也可以在页面右上角保存后端地址。

不要将 `.env` 或 API Key 打入镜像。生产环境应通过部署平台的密钥管理功能注入配置。
