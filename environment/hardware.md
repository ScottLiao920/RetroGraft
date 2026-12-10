# Reference computing environment

The reported experiments were run on a shared Linux server.  The machine-level
configuration was:

- Ubuntu 22.04.5 LTS, Linux kernel 5.15, x86-64;
- two Intel Xeon Platinum 8368 processors at 2.40 GHz, 76 physical cores and
  152 hardware threads in total;
- 503 GiB system memory;
- eight NVIDIA A800-SXM4 GPUs with 40,960 MiB memory each;
- NVIDIA driver 595.71.05; and
- Python 3.10.

RetroGraft generation uses remote chat-completions APIs and therefore does not
require a local GPU.  The local GPUs were used for the single-step reaction
models and search baselines.  The core package versions were RDKit 2023.9.6,
RDChiral 1.1.0, NumPy 1.26.4, SciPy 1.13.1, Requests 2.33.1,
Syntheseus 0.7.2, langchain-community 0.4.1, langchain-core 1.3.3, and
FAISS-CPU 1.13.2.
