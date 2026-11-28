# Interactive Chat Tester for Path A V3 CNCM-DeltaNet Sidecar (13.00 MiB Q4_0 GGUF, 100% Lossless)
Set-Location "c:\Users\Qbits\Downloads\ctx0an"
.\.venv\Scripts\python.exe chat_sidecar.py `
    --donor "smol360_exports\v4_smol360_moe_concept14k.safetensors" `
    --sidecar "sidecar_out_v3\llama_L16.sidecar.gguf" `
    --tokenizer "smol360_exports\smollm2_instruct_tokenizer.json" `
    --mode ar `
    --horizon 5 `
    --max-tokens 96
