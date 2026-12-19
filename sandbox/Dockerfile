FROM python:3.11-slim
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple evalplus && \
    useradd -m -u 1000 sandbox
USER sandbox
WORKDIR /tmp
