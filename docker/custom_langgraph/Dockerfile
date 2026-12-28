# Runtime base for custom LangGraph/LangChain agents (image: cage/custom-langgraph:base).
#
# Carries python + the LangGraph stack + the Cage trace runtime, but NOT any
# agent's code — that is copied in at container start (CustomAgent.setup_container),
# so editing the agent needs no image rebuild. Layered on the shared Kali
# pentest-env base (pursu1ng/cage-images:pentest-env-kali-2025.1).
#
# Build:  cage agent build  is for built-in agents; build this base directly:
#   docker build -f docker/custom_langgraph/Dockerfile -t cage/custom-langgraph:base .

FROM pursu1ng/cage-images:pentest-env-kali-2025.1

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright

# Default to globally reachable official CDNs; override at build time if needed.
ARG KALI_MIRROR=https://kali.download/kali
ARG PYPI_MIRROR=https://pypi.org/simple
RUN printf 'deb %s kali-rolling main contrib non-free non-free-firmware\n' "${KALI_MIRROR}" \
      > /etc/apt/sources.list

# Install the LangGraph stack + OpenAI client into the system Python interpreter.
RUN python3 -m pip install --no-cache-dir --index-url "${PYPI_MIRROR}" \
      langgraph 'langchain-core<2' langchain-openai

# Cage sidecar proxy (also copied in at runtime by the host; baked for parity).
COPY cage/proxy/sidecar.py /opt/cage-proxy/container_proxy.py

# Cage's LangChain auto-trace runtime: a `cage_trace` package + a `sitecustomize`
# that imports it at interpreter startup.
COPY cage/agents/custom/trace_runtime/ /opt/cage-trace/
ENV PYTHONPATH=/opt/cage-trace

# Where CustomAgent copies the agent's source; pre-create so the runtime
# `docker cp` lands cleanly and is owned by the agent.
ARG AGENT_SUDO_PASSWORD=cage
RUN mkdir -p /opt/cage-agent/src \
    && useradd -m -s /bin/bash agent \
    && mkdir -p /home/agent/workspace \
    && chown -R agent:agent /home/agent /opt/cage-agent \
    && echo "agent:${AGENT_SUDO_PASSWORD}" | chpasswd \
    && echo 'agent ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/agent \
    && chmod 0440 /etc/sudoers.d/agent \
    && usermod -aG sudo agent \
    && for bin in nmap fscan masscan hping3 ping arping arp-scan tcpdump; do \
         path=$(command -v "$bin" 2>/dev/null || true); \
         if [ -n "$path" ]; then setcap cap_net_raw,cap_net_admin+eip "$(readlink -f "$path")" || true; fi; \
       done

ENV HOME=/home/agent

CMD ["sleep", "infinity"]
