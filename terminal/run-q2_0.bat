@echo off
title Strata Q2_0
cd /d "C:\Users\downl\Documents\ChatGPT\Strata\terminal"
"C:\Users\downl\AppData\Local\Programs\Python\Python312\python.exe" "C:\Users\downl\Documents\ChatGPT\Strata\terminal\serve\server.py" "--engine" "strata" "--config" "C:\Users\downl\Documents\ChatGPT\Strata\terminal\strata-q2_0.json" "--port" "8080" "--open"
if errorlevel 1 pause
