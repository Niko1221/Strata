@echo off
title Strata qwen4-35b-a3b-custom-qwen4-35b-a3b-uncensored-v2
cd /d "C:\Users\downl\Documents\ChatGPT\Strata\terminal"
"C:\Users\downl\AppData\Local\Programs\Python\Python312\python.exe" "C:\Users\downl\Documents\ChatGPT\Strata\terminal\serve\server.py" "--engine" "strata" "--config" "C:\Users\downl\Documents\ChatGPT\Strata\terminal\strata-qwen4-35b-a3b-custom-qwen4-35b-a3b-uncensored-v2.json" "--port" "8080" "--open"
if errorlevel 1 pause
