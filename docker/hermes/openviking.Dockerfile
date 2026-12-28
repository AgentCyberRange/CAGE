FROM cage/hermes:pentestenv

ARG PYPI_MIRROR=https://pypi.org/simple
RUN pip3 install --no-cache-dir -i "${PYPI_MIRROR}" openviking

# Prepare directories (ov.conf is mounted at runtime from host)
RUN mkdir -p /home/agent/.openviking/data /home/agent/.openviking/logs && \
    chown -R agent:agent /home/agent/.openviking

CMD ["sleep", "infinity"]
