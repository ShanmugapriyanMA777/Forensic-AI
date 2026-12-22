# Deploying AIML-FIS on Hugging Face Spaces

1. Create a new Space on Hugging Face using the **Docker** SDK.
2. Push this repository (include trained `checkpoints/*.pt` via Git LFS or load from HF Model Hub).
3. Copy `Dockerfile.hf` to `Dockerfile` at repository root and set `app_port: 7860` in the Space YAML header.
4. Set secret environment variables in Space Settings:
   - `JWT_SECRET_KEY`: 64-character random string
   - `DATABASE_URL`: Optional managed PostgreSQL / Supabase connection URI
5. Note on GPU Spaces: attach T4/A10G hardware to unlock automatic CUDA + AMP mixed-precision inference.
