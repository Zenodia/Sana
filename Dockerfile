FROM nvcr.io/nvidia/pytorch:24.06-py3

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Miniconda provides conda; environment_setup.sh creates Python 3.11 env "sana".
RUN curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o /tmp/miniconda.sh \
    && bash /tmp/miniconda.sh -b -p /opt/conda \
    && rm /tmp/miniconda.sh

ENV PATH=/opt/conda/bin:$PATH
# Non-interactive Docker/CI: accept Anaconda default-channel ToS (conda 25+).
ENV CONDA_PLUGINS_AUTO_ACCEPT_TOS=yes
# Default Sana image inference uses attn_type=linear; skip flash-attn source build in Docker.
ENV SKIP_FLASH_ATTN=true

RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main \
    && conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

COPY pyproject.toml pyproject.toml
COPY diffusion diffusion
COPY configs configs
COPY sana sana
COPY app app
COPY tools tools
COPY scripts scripts
COPY inference_video_scripts inference_video_scripts
COPY asset asset

COPY environment_setup.sh environment_setup.sh

RUN bash ./environment_setup.sh sana

ENV PATH=/opt/conda/envs/sana/bin:/opt/conda/bin:$PATH
# Hugging Face token: pass at run time only, e.g. bash 0_docker_run_gradio.sh (reads .env).

EXPOSE 7860

CMD ["python", "-u", "-W", "ignore", "app/app_sana.py", "--share", "--config=configs/sana_config/1024ms/Sana_1600M_img1024.yaml", "--model_path=hf://Efficient-Large-Model/Sana_1600M_1024px/checkpoints/Sana_1600M_1024px.pth"]
