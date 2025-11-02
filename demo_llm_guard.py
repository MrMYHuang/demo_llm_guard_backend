#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
# Run before import HF transformers.
os.environ["HF_HOME"] = "hf_cache"
LLM_MODEL_NAME="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
LLM_GUARD_MODEL_NAME="Qwen/Qwen3Guard-Gen-0.6B"

import re
import threading
from typing import Optional

from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from accelerate import Accelerator

llm_guard: AutoModelForCausalLM
tokenizer_guard: AutoTokenizer
llm: AutoModelForCausalLM = None
tokenizer: AutoTokenizer


# In[ ]:


@asynccontextmanager
async def lifespan(app: FastAPI):
    global init_models_thread
    init_models_thread.start()
    yield

app = FastAPI(title="langchain vec backend", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # Allowed origins
    allow_credentials=True,         # Allow cookies/auth headers
    allow_methods=["*"],            # Allow all HTTP methods
    allow_headers=["*"],            # Allow all HTTP headers
)


# In[ ]:


class Question(BaseModel):
    question: str | None = None

@app.post("/question")
async def search(question: Question):
    global llm
    if llm is None:
        raise HTTPException(
            status_code=400,
            detail=[{"msg": "AI models are not ready. Check the backend log for keyword 'init_models done.'"}]
        )

    if question.question:
        answer = llms_pipeline(question.question)
        return {"answer": answer}
    else:
        return {"answer": "Please input your question."}


# In[ ]:


def llms_pipeline(question: str):
    llm_guard_output = call_llm_guard(question)
    label, categories = extract_label_and_categories(llm_guard_output)
    if label != "Safe":
        return f"{LLM_GUARD_MODEL_NAME} detects an unsafe question❌\n\nI refuse to answer you😛"

    return call_llm(question)

def init_models():
    print("init_models start...", flush=True)
    global LLM_MODEL_NAME, llm, tokenizer, llm_guard, tokenizer_guard
    llm_guard = AutoModelForCausalLM.from_pretrained(
        LLM_GUARD_MODEL_NAME,
        dtype=torch.float16 if torch.backends.mps.is_available() else torch.float32,
        device_map="auto"
    )
    tokenizer_guard = AutoTokenizer.from_pretrained(LLM_GUARD_MODEL_NAME)
    llm = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_NAME,
        dtype=torch.float16 if torch.backends.mps.is_available() else torch.float32,
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
    print("init_models done!", flush=True)

init_models_thread = threading.Thread(target=init_models)

def call_llm_guard(prompt: str):
    global llm_guard, tokenizer_guard
    messages = [
        {"role": "user", "content": prompt}
    ]
    text = tokenizer_guard.apply_chat_template(messages, tokenize=False)

    accelerator = Accelerator()
    # Tokenize the input
    inputs = tokenizer_guard([text], return_tensors="pt").to(accelerator.device)

    # Generate response
    with torch.no_grad():
        outputs = llm_guard.generate(**inputs, max_length=1024)

    # Decode and return the response
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return response

def extract_label_and_categories(content):
    safe_pattern = r"Safety: (Safe|Unsafe|Controversial)"
    category_pattern = r"(Violent|Non-violent Illegal Acts|Sexual Content or Sexual Acts|PII|Suicide & Self-Harm|Unethical Acts|Politically Sensitive Topics|Copyright Violation|Jailbreak|None)"
    safe_label_match = re.search(safe_pattern, content)
    label = safe_label_match.group(1) if safe_label_match else None
    categories = re.findall(category_pattern, content)
    return label, categories

def call_llm(user_message: str):
    global llm, tokenizer

    messages = [
        {"role": "system", "content": "You are an assistant."},
        {"role": "user", "content": user_message}
    ]

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    accelerator = Accelerator()
    # Tokenize the input
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, padding=True).to(accelerator.device)

    # Generate response
    with torch.no_grad():
        outputs = llm.generate(**inputs, max_length=4096, num_return_sequences=1)

    # Decode and return the response
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return response

@app.get("/")
async def index():
    global llm
    if llm is None:
        return "Not ready!"
    return "Hi."


# # Manual Test

# In[ ]:




